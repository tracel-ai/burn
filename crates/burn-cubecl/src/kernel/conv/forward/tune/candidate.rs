//! The candidates of the forward race: the tile routine at each of its settings, and the other
//! forward kernels, each by name.

use super::base::{ConvCandidates, ConvForwardCall};
use crate::{
    kernel::conv::{
        ConvIdentity, ConvKernel, ConvProduct, ConvRaceKey, GemmKind, KernelCandidate, conv_im2col,
        conv_im2col_1x1,
        forward::depthwise::{conv_depthwise, skips_filter},
        forward::implicit_gemm::*,
        gemm_serves,
        tile::{TileCandidate, conv_tile},
        unit::conv_unit,
        unit_serves,
    },
    tune::{CandidatePriority, GroupPriority, Predictor, TuneCandidate},
};
use burn_backend::cubecl::dtype_to_storage_type;
use cubek::convolution::{
    AcceleratedTileKind, DepthwiseStrategy, DepthwiseTiling, UnitStrategy, UnitTiling,
    components::{ConvSetupError, ConvolutionOperation},
};
use cubek::std::Hardware;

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
) -> Result<ConvProduct, String> {
    call.produce(|call| {
        conv_tile::<N>(
            tile.routine(),
            &call.input,
            &call.weight,
            call.bias.as_ref(),
            &call.options,
            &call.out,
        )
        .map_err(|why| format!("the tile setting does not serve this problem: {why:?}"))
    })
}

/// How a kernel other than the tile routine launches.
#[derive(Clone, Copy)]
pub(super) enum Kernel {
    Depthwise(DepthwiseStrategy),
    Im2col1x1,
    Im2col,
    Unit(UnitStrategy),
    Gemm(GemmKind, AcceleratedTileKind),
}

/// Adds the tile settings and the other kernels to `autotune` as one group.
pub(super) fn register<const N: usize>(
    mut autotune: ConvCandidates<N>,
    predictor: &Predictor,
) -> ConvCandidates<N> {
    let hw = predictor.hardware().clone();
    let tiles = TileCandidate::list(predictor, ConvolutionOperation::Forward);
    let group = autotune.group("conv", GroupPriority::DEFAULT);
    autotune
        .identified(&group, tiles, ConvIdentity::new, launch_tile::<N>)
        .prioritized(&group, kernels(&hw), launch_kernel::<N>)
}

fn kernels(hw: &Hardware) -> Vec<ForwardKernel> {
    let named = |name, kernel| KernelCandidate::new(name, kernel, hw);
    vec![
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
        named(
            "simple_sync_cmma",
            Kernel::Gemm(GemmKind::Sync, AcceleratedTileKind::Cmma),
        ),
        named(
            "simple_sync_mma",
            Kernel::Gemm(GemmKind::Sync, AcceleratedTileKind::Mma),
        ),
        named(
            "simple_async_cmma",
            Kernel::Gemm(GemmKind::Async, AcceleratedTileKind::Cmma),
        ),
        named(
            "simple_async_mma",
            Kernel::Gemm(GemmKind::Async, AcceleratedTileKind::Mma),
        ),
        named(
            "simple_tma_cmma",
            Kernel::Gemm(GemmKind::Tma, AcceleratedTileKind::Cmma),
        ),
        named(
            "simple_tma_mma",
            Kernel::Gemm(GemmKind::Tma, AcceleratedTileKind::Mma),
        ),
    ]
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
            Kernel::Unit(_) => unit_serves(key, hw),
            Kernel::Gemm(kind, tile) => gemm_serves(key, hw, *kind, *tile),
        }
    }
}

type ForwardKernel = KernelCandidate<Kernel>;

fn launch_kernel<const N: usize>(
    candidate: &ForwardKernel,
    call: ConvForwardCall<N>,
) -> Result<ConvProduct, String> {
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
        .map_err(|why: ConvSetupError| {
            format!("{} does not serve this problem: {why:?}", candidate.name())
        })
    })
}
