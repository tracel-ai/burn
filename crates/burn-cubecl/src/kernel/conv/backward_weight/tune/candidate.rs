//! The candidates of the weight gradient race: the tile routine at each of its settings, and the
//! other weight gradient kernels, each by name.

use super::base::ConvWeightCall;
use crate::{
    kernel::conv::{
        ConvCandidates, ConvKernel, ConvRaceKey, KernelCandidate, TileCandidate,
        backward_weight::{
            depthwise::wgrad_depthwise, split_tile::wgrad_split_tile, wgrad_depthwise_folded,
        },
        cause, conv_group, elems, features_support_elements,
        im2col::{wgrad_im2col, wgrad_im2col_1x1, wgrad_im2col_1x1_split},
        reading, register,
        unit::{units_name, wgrad_units},
        wgrad_tile,
    },
    tune::{CheckedOutput, HasDestination, Predictor},
};
use burn_backend::DType;
use cubek::convolution::{components::ConvolutionOperation, kernels::tiled::CubeUnitsConvSettings};
use cubek::std::Hardware;
use std::sync::Arc;

/// How a kernel other than the tile routine launches.
#[derive(Clone, Copy)]
pub enum Kernel {
    Depthwise,
    DepthwiseFolded,
    Im2col,
    Im2col1x1,
    Im2col1x1Split,
    SplitTile,
    Units(CubeUnitsConvSettings),
}

type WeightKernel = KernelCandidate<Kernel>;

/// Adds the tile settings and the other kernels to `autotune` as one group.
pub fn register_candidates<const N: usize>(
    mut autotune: ConvCandidates<ConvWeightCall<N>>,
    predictor: &Predictor,
) -> ConvCandidates<ConvWeightCall<N>> {
    let group = conv_group(&mut autotune);
    register(
        autotune,
        &group,
        predictor,
        ConvolutionOperation::BackwardWeight,
        kernels(&Arc::new(predictor.hardware().clone())),
        launch_tile::<N>,
        launch_kernel::<N>,
    )
}

fn kernels(hw: &Arc<Hardware>) -> Vec<WeightKernel> {
    let named = |name, kernel| KernelCandidate::new(name, kernel, hw);
    let units = (CubeUnitsConvSettings::list(hw).into_iter()).map(|settings| {
        KernelCandidate::new(units_name("wgrad", &settings), Kernel::Units(settings), hw)
    });
    let mut kernels = vec![
        named("wgrad_depthwise_tiled", Kernel::Depthwise),
        named("wgrad_depthwise_folded", Kernel::DepthwiseFolded),
        named("wgrad_im2col_gather", Kernel::Im2col),
        named("wgrad_im2col_1x1_split", Kernel::Im2col1x1Split),
        named("wgrad_im2col_1x1", Kernel::Im2col1x1),
        named("wgrad_split_tile", Kernel::SplitTile),
    ];
    kernels.extend(units);
    kernels
}

impl ConvKernel for Kernel {
    fn serves(&self, key: &ConvRaceKey, hw: &Hardware) -> bool {
        match self {
            Kernel::Depthwise => {
                key.kernel_size.len() == 2 && key.dtype == DType::F32 && key.is_depthwise()
            }
            Kernel::DepthwiseFolded => key.groups > 1 && key.groups == key.in_channels,
            Kernel::Im2col => key.is_ungrouped() && !key.is_unit_stride_pointwise(),
            Kernel::Im2col1x1 | Kernel::Im2col1x1Split => {
                key.is_ungrouped() && key.is_unit_stride_pointwise()
            }
            Kernel::SplitTile => {
                let dtypes = elems(key.dtype, key.dtype, key.dtype);
                key.is_ungrouped()
                    && key.is_half_or_f32()
                    && features_support_elements(
                        &hw.properties.features,
                        &dtypes,
                        reading(&dtypes, key.groups),
                    )
            }
            Kernel::Units(_) => key.served_by_units(hw),
        }
    }
}

fn launch_tile<const N: usize>(
    tile: &TileCandidate,
    call: ConvWeightCall<N>,
) -> Result<CheckedOutput, String> {
    call.produce(|call| {
        wgrad_tile::<N>(
            tile.routine(),
            &call.input,
            &call.out_grad,
            &call.weight_grad,
            &call.options,
        )
        .map_err(|why| tile.refusal(why))
    })
}

fn launch_kernel<const N: usize>(
    candidate: &WeightKernel,
    call: ConvWeightCall<N>,
) -> Result<CheckedOutput, String> {
    call.produce(|call| {
        let ConvWeightCall {
            input,
            out_grad,
            weight_grad,
            options,
        } = call;
        match candidate.kernel() {
            Kernel::Depthwise => {
                wgrad_depthwise::<N>(input, out_grad, weight_grad, options).map_err(cause)
            }
            Kernel::DepthwiseFolded => {
                wgrad_depthwise_folded::<N>(input, out_grad, weight_grad, options).map_err(cause)
            }
            Kernel::Im2col => wgrad_im2col::<N>(input, out_grad, weight_grad, options),
            Kernel::Im2col1x1 => wgrad_im2col_1x1::<N>(input, out_grad, weight_grad, options),
            Kernel::Im2col1x1Split => {
                wgrad_im2col_1x1_split::<N>(input, out_grad, weight_grad, options)
            }
            Kernel::SplitTile => wgrad_split_tile::<N>(
                candidate.hardware(),
                &input,
                &out_grad,
                &weight_grad,
                &options,
            )
            .map_err(cause),
            Kernel::Units(settings) => wgrad_units::<N>(
                candidate.hardware(),
                settings,
                &input,
                &out_grad,
                &weight_grad,
                &options,
            )
            .map_err(cause),
        }
        .map_err(|why| candidate.refusal(why))
    })
}
