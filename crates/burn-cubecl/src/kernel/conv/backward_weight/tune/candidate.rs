//! The candidates of the weight gradient race: the tile routine at each of its settings, and the
//! other weight gradient kernels, each by name.

use super::base::{ConvCandidates, ConvWeightCall};
use crate::{
    kernel::conv::{
        ConvIdentity, ConvKernel, ConvProduct, ConvRaceKey, GemmKind, KernelCandidate,
        backward_weight::{
            depthwise::wgrad_depthwise, implicit_gemm::*, split_implicit::wgrad_split_implicit,
            wgrad_depthwise_folded,
        },
        elems, features_support_elements, gemm_serves,
        im2col::{wgrad_im2col, wgrad_im2col_1x1, wgrad_im2col_1x1_split},
        offers_tile,
        tile::{TileCandidate, wgrad_tile},
        unit::wgrad_unit,
        unit_serves,
    },
    tune::{GroupPriority, Predictor},
};
use burn_backend::DType;
use cubek::convolution::{
    AcceleratedTileKind, UnitStrategy, UnitTiling,
    backward_weight::split::PartialColumnOrder,
    components::{ConvSetupError, ConvolutionOperation},
};
use cubek::matmul::multi_level::routines::TileSizeSelection;
use cubek::std::Hardware;

/// How a kernel other than the tile routine launches.
#[derive(Clone, Copy)]
pub(super) enum Kernel {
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
pub(super) fn register<const N: usize>(
    mut autotune: ConvCandidates<N>,
    predictor: &Predictor,
) -> ConvCandidates<N> {
    let tiles = TileCandidate::list(predictor, ConvolutionOperation::BackwardWeight);
    let group = autotune.group("conv", GroupPriority::DEFAULT);
    autotune
        .identified(&group, tiles, ConvIdentity::new, launch_tile::<N>)
        .prioritized(&group, kernels(predictor.hardware()), launch_kernel::<N>)
}

fn kernels(hw: &Hardware) -> Vec<WeightKernel> {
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
        let pointwise = key.is_pointwise() && key.stride.iter().all(|&stride| stride == 1);
        match self {
            Kernel::Depthwise => {
                key.kernel_size.len() == 2
                    && key.dtype == DType::F32
                    && key.groups == key.in_channels
            }
            Kernel::DepthwiseFolded => {
                key.dtype == DType::F32 && key.groups > 1 && key.groups == key.in_channels
            }
            Kernel::Im2col => key.is_ungrouped() && !pointwise,
            Kernel::Im2col1x1 | Kernel::Im2col1x1Split => key.is_ungrouped() && pointwise,
            Kernel::Split(_) => {
                let dtypes = elems(key.dtype, key.dtype, key.dtype);
                key.is_ungrouped()
                    && key.is_half_or_f32()
                    && offers_tile(hw, AcceleratedTileKind::Mma)
                    && features_support_elements(&hw.properties.features, &dtypes)
            }
            Kernel::Unit(_) => unit_serves(key, hw),
            Kernel::Gemm(kind, tile) => gemm_serves(key, hw, *kind, *tile),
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
        .map_err(|why| format!("the tile setting does not serve this problem: {why:?}"))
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
                described(wgrad_depthwise::<N>(input, out_grad, weight_grad, options))
            }
            Kernel::DepthwiseFolded => described(wgrad_depthwise_folded::<N>(
                input,
                out_grad,
                weight_grad,
                options,
            )),
            Kernel::Im2col => wgrad_im2col::<N>(input, out_grad, weight_grad, options),
            Kernel::Im2col1x1 => wgrad_im2col_1x1::<N>(input, out_grad, weight_grad, options),
            Kernel::Im2col1x1Split => {
                wgrad_im2col_1x1_split::<N>(input, out_grad, weight_grad, options)
            }
            Kernel::Split(order) => described(wgrad_split_implicit::<N>(
                input,
                out_grad,
                weight_grad,
                options,
                order,
            )),
            Kernel::Unit(strategy) => described(wgrad_unit::<N>(
                input,
                out_grad,
                weight_grad,
                options,
                strategy,
            )),
            Kernel::Gemm(GemmKind::Sync, tile) => described(wgrad_gemm_simple_sync::<N>(
                input,
                out_grad,
                weight_grad,
                options,
                tile,
            )),
            Kernel::Gemm(GemmKind::Async, tile) => described(wgrad_gemm_simple_async::<N>(
                input,
                out_grad,
                weight_grad,
                options,
                tile,
            )),
            Kernel::Gemm(GemmKind::Tma, tile) => described(wgrad_gemm_simple_tma::<N>(
                input,
                out_grad,
                weight_grad,
                options,
                tile,
            )),
        }
        .map_err(|why| format!("{} does not serve this problem: {why}", candidate.name()))
    })
}

fn described(result: Result<(), ConvSetupError>) -> Result<(), String> {
    result.map_err(|why| format!("{why:?}"))
}
