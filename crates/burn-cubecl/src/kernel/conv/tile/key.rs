//! The tile path's reading of a race key.

use super::{elems, is_depthwise_channels, reading, windows};
use crate::kernel::conv::ConvRaceKey;
use burn_backend::ops::conv::calculate_conv_output_sizes;
use cubek::convolution::{
    SpatialWindow,
    components::ConvolutionOperation,
    kernels::tiled::{ConvBias, CubeStagedConvTuneKey, SpatialDim},
};

/// The convolution `key` states as the tile path keys `operation`, or `None` where the tile path
/// does not serve it: a depthwise convolution, or a data gradient over a dimension that both strides
/// and dilates.
///
/// A data gradient gathers the output gradient and writes the input, so the key's `shape` is the
/// extent it writes.
pub(crate) fn staged_key(
    key: &ConvRaceKey,
    operation: ConvolutionOperation,
) -> Option<CubeStagedConvTuneKey> {
    let data_gradient = matches!(operation, ConvolutionOperation::BackwardData);
    let strided_and_dilated = key
        .stride
        .iter()
        .zip(&key.dilation)
        .any(|(&stride, &dilation)| stride > 1 && dilation > 1);
    if data_gradient && strided_and_dilated {
        return None;
    }
    let channels = key.in_channels_per_group();
    if is_depthwise_channels(key.groups, key.in_channels, key.out_channels, channels) {
        return None;
    }
    let windows = windows(&key.stride, &key.padding, &key.dilation);
    let out = calculate_conv_output_sizes(
        &key.kernel_size,
        &key.stride,
        &key.padding,
        &key.dilation,
        &key.shape,
    );
    let (gathered, written) = match data_gradient {
        true => (&out, &key.shape),
        false => (&key.shape, &out),
    };
    let dtypes = elems(key.dtype, key.dtype, key.dtype);
    Some(CubeStagedConvTuneKey {
        operation,
        lhs: dtypes.lhs_global,
        rhs: dtypes.rhs_global,
        out: dtypes.acc_global,
        sum: dtypes.acc_register,
        batch_count: key.batch_size,
        group_count: key.groups,
        in_channel_count: channels,
        out_channel_count: key.out_channels / key.groups,
        spatial: spatial_dims(gathered, &key.kernel_size, written, &windows),
        bias: match key.has_bias {
            true => ConvBias::PerChannel,
            false => ConvBias::Absent,
        },
        lhs_width_elems: key.lhs_width,
        rhs_width_elems: key.rhs_width,
        reading: reading(&dtypes, key.groups),
    })
}

/// Each spatial dim of a convolution that gathers `gathered` cells through `taps` over `windows`
/// and writes `written`.
pub(crate) fn spatial_dims(
    gathered: &[usize],
    taps: &[usize],
    written: &[usize],
    windows: &[SpatialWindow],
) -> Vec<SpatialDim> {
    (0..windows.len())
        .map(|dim| SpatialDim {
            gathered_cells: gathered[dim],
            tap_count: taps[dim],
            out_cells: written[dim],
            window: windows[dim],
        })
        .collect()
}

#[cfg(test)]
mod unit_tests {
    use super::*;
    use crate::kernel::conv::dense_key;
    use cubecl::{
        features::MmaConfig,
        ir::{ElemType, FloatKind},
    };
    use cubek::{
        convolution::kernels::tiled::CubeStagedConvCandidate,
        matmul::kernels::MatmulReading,
        std::{Hardware, devices},
    };

    #[test]
    fn a_dense_key_states_the_tile_problem_with_its_exact_extents() {
        for operation in [
            ConvolutionOperation::Forward,
            ConvolutionOperation::BackwardWeight,
        ] {
            let staged =
                staged_key(&dense_key(1, 64, 3), operation).expect("a dense convolution is staged");
            assert_eq!(staged.operation, operation);
            assert_eq!(staged.in_channel_count, 64);
            assert_eq!(staged.spatial[0].gathered_cells, 17);
            assert_eq!(staged.spatial[0].out_cells, 17);
        }
    }

    /// An NVIDIA GPU of the generation that multiplies `f32` only rounded to tf32.
    fn nvidia_tf32() -> Hardware {
        let tf32 = ElemType::Float(FloatKind::TF32);
        let shape = MmaConfig {
            a_type: tf32,
            b_type: tf32,
            cd_type: ElemType::Float(FloatKind::F32),
            m: 16,
            n: 16,
            k: 8,
        };
        devices::offering_cmma(devices::h100(), [shape])
    }

    #[test]
    fn an_f32_key_is_prepared_on_a_tf32_instruction_in_every_pass() {
        let hw = nvidia_tf32();
        for operation in [
            ConvolutionOperation::Forward,
            ConvolutionOperation::BackwardData,
            ConvolutionOperation::BackwardWeight,
        ] {
            let staged =
                staged_key(&dense_key(1, 64, 3), operation).expect("a dense convolution is staged");
            let serves = |setting: &CubeStagedConvCandidate| setting.prepared(&staged).is_some();
            assert!(
                CubeStagedConvCandidate::list(&hw).iter().any(serves),
                "{operation:?}"
            );
        }
    }

    #[test]
    fn a_grouped_f32_key_is_read_as_stored() {
        let staged = |groups| {
            staged_key(&dense_key(groups, 64, 3), ConvolutionOperation::Forward)
                .expect("a dense convolution is staged")
        };
        assert_eq!(staged(1).reading, MatmulReading::RoundedTf32);
        assert_eq!(staged(2).reading, MatmulReading::AsStored);
    }

    #[test]
    fn a_key_padded_unevenly_is_staged_with_the_padding_of_each_end() {
        let mut uneven = dense_key(1, 64, 3);
        uneven.padding = vec![(2, 1), (0, 3)];
        let staged = staged_key(&uneven, ConvolutionOperation::Forward)
            .expect("an uneven padding is staged");
        let ends = |dim: usize| {
            let window = staged.spatial[dim].window;
            (window.padding_start, window.padding_end)
        };
        assert_eq!([ends(0), ends(1)], [(2, 1), (0, 3)]);
    }

    #[test]
    fn a_depthwise_key_is_not_staged() {
        for operation in [
            ConvolutionOperation::Forward,
            ConvolutionOperation::BackwardWeight,
        ] {
            assert!(staged_key(&dense_key(64, 64, 3), operation).is_none());
        }
    }

    #[test]
    fn a_data_gradient_key_states_the_tile_problem_gathering_the_output_gradient() {
        let mut strided = dense_key(1, 64, 3);
        strided.stride = vec![2; 2];
        let staged = staged_key(&strided, ConvolutionOperation::BackwardData)
            .expect("a dense convolution is staged");
        assert_eq!(staged.operation, ConvolutionOperation::BackwardData);
        assert_eq!(staged.in_channel_count, 64);
        assert_eq!(staged.spatial[0].gathered_cells, 9);
        assert_eq!(staged.spatial[0].out_cells, 17);
    }

    #[test]
    fn the_tile_path_declines_a_depthwise_or_a_strided_and_dilated_data_gradient_from_the_key() {
        let operation = ConvolutionOperation::BackwardData;
        assert!(staged_key(&dense_key(64, 64, 3), operation).is_none());
        let mut both = dense_key(1, 64, 3);
        both.stride = vec![2; 2];
        both.dilation = vec![2; 2];
        assert!(staged_key(&both, operation).is_none());
        assert!(staged_key(&both, ConvolutionOperation::Forward).is_some());
        let mut apart = dense_key(1, 64, 3);
        apart.stride = vec![2, 1];
        apart.dilation = vec![1, 2];
        assert!(staged_key(&apart, operation).is_some());
    }
}
