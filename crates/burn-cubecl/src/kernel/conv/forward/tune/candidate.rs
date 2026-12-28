//! The candidates of the forward race: the tile routine at each of its settings, and the other
//! forward kernels, each by name.

use super::base::ConvForwardCall;
use crate::{
    kernel::conv::{
        ConvCandidates, ConvKernel, ConvRaceKey, GEMM_KERNELS, GemmKind, KernelCandidate,
        TileCandidate, cause, conv_group, conv_im2col, conv_im2col_1x1, conv_tile,
        forward::depthwise::{conv_depthwise, skips_filter},
        forward::implicit_gemm::*,
        register,
        unit::conv_unit,
    },
    tune::{CheckedOutput, HasDestination, Predictor},
};
use burn_backend::cubecl::dtype_to_storage_type;
use cubek::convolution::{
    AcceleratedTileKind, DepthwiseStrategy, DepthwiseTiling, UnitStrategy, UnitTiling,
    components::{ConvSetupError, ConvolutionOperation},
};
use cubek::std::Hardware;
use std::sync::Arc;

// The tilings the depthwise routine is offered under, beside the one it picks for itself.
const DEPTHWISE_8X4_LINED: DepthwiseStrategy = DepthwiseStrategy::Fixed(DepthwiseTiling {
    rows: 8,
    cols: 4,
    chans: 1,
    lines: 2,
});
const DEPTHWISE_2X4_SCALAR: DepthwiseStrategy = DepthwiseStrategy::Fixed(DepthwiseTiling {
    rows: 2,
    cols: 4,
    chans: 1,
    lines: 1,
});
const DEPTHWISE_8X2_LINED: DepthwiseStrategy = DepthwiseStrategy::Fixed(DepthwiseTiling {
    rows: 8,
    cols: 2,
    chans: 1,
    lines: 2,
});
const DEPTHWISE_4X2_SCALAR: DepthwiseStrategy = DepthwiseStrategy::Fixed(DepthwiseTiling {
    rows: 4,
    cols: 2,
    chans: 1,
    lines: 1,
});

fn launch_tile<const N: usize>(
    tile: &TileCandidate,
    call: ConvForwardCall<N>,
) -> Result<CheckedOutput, String> {
    call.produce(|call| {
        conv_tile::<N>(
            tile.routine(),
            &call.input,
            &call.weight,
            call.bias.as_ref(),
            &call.options,
            &call.out,
        )
        .map_err(|why| tile.refusal(why))
    })
}

/// How a kernel other than the tile routine launches.
#[derive(Clone, Copy)]
pub enum Kernel {
    Depthwise(DepthwiseStrategy),
    Im2col1x1,
    Im2col,
    Unit(UnitStrategy),
    Gemm(GemmKind, AcceleratedTileKind),
}

/// Adds the tile settings and the other kernels to `autotune` as one group.
pub fn register_candidates<const N: usize>(
    mut autotune: ConvCandidates<ConvForwardCall<N>>,
    predictor: &Predictor,
) -> ConvCandidates<ConvForwardCall<N>> {
    let group = conv_group(&mut autotune);
    register(
        autotune,
        &group,
        predictor,
        ConvolutionOperation::Forward,
        kernels(&Arc::new(predictor.hardware().clone())),
        launch_tile::<N>,
        launch_kernel::<N>,
    )
}

fn kernels(hw: &Arc<Hardware>) -> Vec<ForwardKernel> {
    let named = |name, kernel| KernelCandidate::new(name, kernel, hw);
    let mut kernels = vec![
        // Several depthwise tilings, because which one wins swings with the window's depth and
        // the block's width in a way the shape does not predict.
        named(
            "conv_depthwise",
            Kernel::Depthwise(DepthwiseStrategy::Routine),
        ),
        named(
            "conv_depthwise_8x4_lined",
            Kernel::Depthwise(DEPTHWISE_8X4_LINED),
        ),
        named(
            "conv_depthwise_2x4_scalar",
            Kernel::Depthwise(DEPTHWISE_2X4_SCALAR),
        ),
        named(
            "conv_depthwise_8x2_lined",
            Kernel::Depthwise(DEPTHWISE_8X2_LINED),
        ),
        named(
            "conv_depthwise_4x2_scalar",
            Kernel::Depthwise(DEPTHWISE_4X2_SCALAR),
        ),
        named("conv_im2col_1x1", Kernel::Im2col1x1),
        named("conv_im2col_gather", Kernel::Im2col),
        // One forced register tiling per matmul regime a dense forward lands in: few output
        // channels (narrow N), a moderate or wide output (balanced/wide N), a long `C_in * taps`
        // reduction on a short map (deep K), and many output rows from a large spatial map (tall
        // M).
        named(
            "conv_unit_narrow",
            Kernel::Unit(UnitStrategy::Fixed(UnitTiling::NARROW)),
        ),
        named(
            "conv_unit_balanced",
            Kernel::Unit(UnitStrategy::Fixed(UnitTiling::BALANCED)),
        ),
        named(
            "conv_unit_wide",
            Kernel::Unit(UnitStrategy::Fixed(UnitTiling::WIDE)),
        ),
        named(
            "conv_unit_deep",
            Kernel::Unit(UnitStrategy::Fixed(UnitTiling::DEEP)),
        ),
        named(
            "conv_unit_tall",
            Kernel::Unit(UnitStrategy::Fixed(UnitTiling::TALL)),
        ),
    ];
    kernels.extend(GEMM_KERNELS.map(|(name, kind, tile)| named(name, Kernel::Gemm(kind, tile))));
    kernels
}

impl ConvKernel for Kernel {
    fn serves(&self, key: &ConvRaceKey, hw: &Hardware) -> bool {
        match self {
            Kernel::Depthwise(_) => {
                key.kernel_size.len() == 2
                    && !key.has_bias
                    && key.is_depthwise()
                    && !skips_filter(&key.kernel_size)
                    && hw
                        .properties
                        .supports_type(dtype_to_storage_type(key.dtype))
            }
            Kernel::Im2col1x1 => key.is_ungrouped() && key.is_pointwise(),
            Kernel::Im2col => key.is_ungrouped() && key.lowers_f32() && key.taps() > 1,
            Kernel::Unit(_) => key.served_by_unit(hw),
            Kernel::Gemm(kind, tile) => key.served_by_gemm(hw, *kind, *tile),
        }
    }
}

type ForwardKernel = KernelCandidate<Kernel>;

fn launch_kernel<const N: usize>(
    candidate: &ForwardKernel,
    call: ConvForwardCall<N>,
) -> Result<CheckedOutput, String> {
    call.produce(|call| {
        let ConvForwardCall {
            input,
            weight,
            bias,
            options,
            out,
        } = call;
        match candidate.kernel() {
            Kernel::Depthwise(strategy) => {
                conv_depthwise::<N>(input, weight, bias, options, out, strategy)
            }
            Kernel::Im2col1x1 => conv_im2col_1x1::<N>(input, weight, bias, options, out),
            Kernel::Im2col => conv_im2col::<N>(input, weight, bias, options, out),
            Kernel::Unit(strategy) => conv_unit::<N>(input, weight, bias, options, out, strategy),
            Kernel::Gemm(GemmKind::Sync, tile) => {
                conv_gemm_simple_sync::<N>(input, weight, bias, options, out, tile)
            }
            Kernel::Gemm(GemmKind::Async, tile) => {
                conv_gemm_simple_async::<N>(input, weight, bias, options, out, tile)
            }
            Kernel::Gemm(GemmKind::Tma, tile) => {
                conv_gemm_simple_tma::<N>(input, weight, bias, options, out, tile)
            }
        }
        .map_err(|why: ConvSetupError| candidate.refusal(cause(why)))
    })
}

#[cfg(test)]
mod probe {
    use super::*;
    use crate::kernel::conv::probe::{STEM, STRIDED, UNIT_STRIDE, blank, time_all};
    use burn_backend::DType;

    #[test]
    #[ignore]
    fn old_against_tiled() {
        println!("device {:?}", crate::CubeDevice::default());
        for dtype in [DType::F16, DType::F32] {
            for case in UNIT_STRIDE.iter().chain([&STEM]) {
                let operands = case.operands(dtype);
                let call = ConvForwardCall::<2> {
                    out: blank(&operands.out),
                    input: operands.input,
                    weight: operands.weight,
                    bias: None,
                    options: operands.options,
                };
                let key = super::super::key::create_key(&call);
                time_all(
                    ConvolutionOperation::Forward,
                    case,
                    dtype,
                    key,
                    kernels,
                    &[("tiled", &launch_tile::<2>)],
                    launch_kernel::<2>,
                    call,
                );
            }
        }
        let _ = (&STEM, &STRIDED);
    }
}
