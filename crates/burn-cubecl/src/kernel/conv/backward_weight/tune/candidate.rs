//! The candidates of the weight gradient race: the tile routine at each of its settings, and the
//! other weight gradient kernels, each by name.

use super::base::{ConvCandidates, ConvWeightCall};
use crate::{
    kernel::conv::{
        ConvKernel, ConvProduct, ConvRaceKey, GemmKind, KernelCandidate, TileCandidate,
        backward_weight::{
            depthwise::wgrad_depthwise,
            implicit_gemm::*,
            split_implicit::{split_supports, wgrad_split_implicit},
            wgrad_depthwise_folded,
        },
        cause,
        im2col::{wgrad_im2col, wgrad_im2col_1x1, wgrad_im2col_1x1_split},
        register, tile_refusal,
        unit::wgrad_unit,
        wgrad_tile,
    },
    tune::Predictor,
};
use burn_backend::DType;
use cubek::convolution::{
    AcceleratedTileKind, UnitStrategy, UnitTiling,
    backward_weight::split::PartialColumnOrder,
    components::{ConvSetupError, ConvolutionOperation},
};
use cubek::matmul::multi_level::routines::TileSizeSelection;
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
    Split(PartialColumnOrder),
    Unit(UnitStrategy),
    Gemm(GemmKind, AcceleratedTileKind),
}

type WeightKernel = KernelCandidate<Kernel>;

/// Adds the tile settings and the other kernels to `autotune` as one group.
pub fn register_candidates<const N: usize>(
    autotune: ConvCandidates<ConvWeightCall<N>>,
    predictor: &Predictor,
) -> ConvCandidates<ConvWeightCall<N>> {
    register(
        autotune,
        predictor,
        ConvolutionOperation::BackwardWeight,
        kernels(&Arc::new(predictor.hardware().clone())),
        launch_tile::<N>,
        launch_kernel::<N>,
    )
}

fn kernels(hw: &Arc<Hardware>) -> Vec<WeightKernel> {
    let named = |name, kernel| KernelCandidate::new(name, kernel, hw);
    let unit = |name, tiling| named(name, Kernel::Unit(UnitStrategy::Fixed(tiling)));
    let gemm = |name, kind, tile| named(name, Kernel::Gemm(kind, tile));
    vec![
        named("wgrad_depthwise_tiled", Kernel::Depthwise),
        named("wgrad_depthwise_folded", Kernel::DepthwiseFolded),
        named("wgrad_im2col_gather", Kernel::Im2col),
        named("wgrad_im2col_1x1_split", Kernel::Im2col1x1Split),
        named("wgrad_im2col_1x1", Kernel::Im2col1x1),
        named(
            "wgrad_split_implicit",
            Kernel::Split(PartialColumnOrder::ChannelsLast),
        ),
        named(
            "wgrad_split_implicit_spatial_last",
            Kernel::Split(PartialColumnOrder::SpatialLast),
        ),
        unit("wgrad_unit_narrow", UnitTiling::NARROW),
        unit("wgrad_unit_balanced", UnitTiling::BALANCED),
        unit("wgrad_unit_wide", UnitTiling::WIDE),
        unit("wgrad_unit_deep", UnitTiling::DEEP),
        named(
            "wgrad_unit_small",
            Kernel::Unit(UnitStrategy::Inferred(TileSizeSelection::MinTileSize)),
        ),
        gemm(
            "simple_sync_cmma",
            GemmKind::Sync,
            AcceleratedTileKind::Cmma,
        ),
        gemm("simple_sync_mma", GemmKind::Sync, AcceleratedTileKind::Mma),
        gemm(
            "simple_async_cmma",
            GemmKind::Async,
            AcceleratedTileKind::Cmma,
        ),
        gemm(
            "simple_async_mma",
            GemmKind::Async,
            AcceleratedTileKind::Mma,
        ),
        gemm("simple_tma_cmma", GemmKind::Tma, AcceleratedTileKind::Cmma),
        gemm("simple_tma_mma", GemmKind::Tma, AcceleratedTileKind::Mma),
    ]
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
            Kernel::Split(_) => {
                key.is_ungrouped()
                    && key.is_half_or_f32()
                    && GemmKind::offers_tile(hw, AcceleratedTileKind::Mma)
                    && split_supports(&hw.properties.features, key.dtype)
            }
            Kernel::Unit(_) => key.served_by_unit(hw),
            Kernel::Gemm(kind, tile) => key.served_by_gemm(hw, *kind, *tile),
        }
    }
}

fn launch_tile<const N: usize>(
    tile: &TileCandidate,
    call: ConvWeightCall<N>,
) -> Result<ConvProduct, String> {
    call.produce(|call| {
        wgrad_tile::<N>(
            tile.routine(),
            &call.input,
            &call.out_grad,
            &call.weight_grad,
            &call.options,
        )
        .map_err(tile_refusal)
    })
}

fn launch_kernel<const N: usize>(
    candidate: &WeightKernel,
    call: ConvWeightCall<N>,
) -> Result<ConvProduct, String> {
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
            Kernel::Split(order) => {
                wgrad_split_implicit::<N>(input, out_grad, weight_grad, options, order)
                    .map_err(cause)
            }
            Kernel::Unit(strategy) => {
                wgrad_unit::<N>(input, out_grad, weight_grad, options, strategy).map_err(cause)
            }
            Kernel::Gemm(GemmKind::Sync, tile) => {
                wgrad_gemm_simple_sync::<N>(input, out_grad, weight_grad, options, tile)
                    .map_err(cause)
            }
            Kernel::Gemm(GemmKind::Async, tile) => {
                wgrad_gemm_simple_async::<N>(input, out_grad, weight_grad, options, tile)
                    .map_err(cause)
            }
            Kernel::Gemm(GemmKind::Tma, tile) => {
                wgrad_gemm_simple_tma::<N>(input, out_grad, weight_grad, options, tile)
                    .map_err(cause)
            }
        }
        .map_err(|why| candidate.refusal(why))
    })
}
