//! The weight gradient race's kernels other than the tile routine.
//!
//! A kernel refuses from the key where it can and is then placed last. Every kernel ranks below
//! the tile settings' predicted times, since only those carry an estimate, and a refusal that needs
//! the real shapes comes back as an error before the kernel allocates a workspace.

use super::base::{ConvProduct, ConvWeightCall};
use crate::{
    kernel::conv::{
        ConvKey,
        backward_weight::{
            depthwise::{wgrad_depthwise, wgrad_depthwise_folded},
            implicit_gemm::*,
            split_implicit::wgrad_split_implicit,
        },
        forward::{GemmKind, offers_tile},
        im2col::{wgrad_im2col, wgrad_im2col_1x1, wgrad_im2col_1x1_split},
        tile::{TileCandidate, wgrad_tile},
        unit::wgrad_unit,
    },
    tune::{CandidatePriority, TuneCandidate},
};
use burn_backend::DType;
use cubecl::features::Tma;
use cubek::convolution::{
    AcceleratedTileKind, UnitStrategy, UnitTiling, backward_weight::split::PartialColumnOrder,
    components::ConvSetupError,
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

/// A kernel other than the tile routine, named as its cached winner is.
#[derive(Clone)]
pub(super) struct KernelCandidate {
    name: &'static str,
    kernel: Kernel,
    hardware: Hardware,
}

pub(super) fn kernels(hw: &Hardware) -> Vec<KernelCandidate> {
    let named = |name, kernel| KernelCandidate {
        name,
        kernel,
        hardware: hw.clone(),
    };
    let unit = |name, strategy| named(name, Kernel::Unit(strategy));
    let tiling = |tiling| UnitStrategy::Fixed(tiling);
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
        unit("wgrad_unit_narrow", tiling(UnitTiling::NARROW)),
        unit("wgrad_unit_balanced", tiling(UnitTiling::BALANCED)),
        unit("wgrad_unit_wide", tiling(UnitTiling::WIDE)),
        unit("wgrad_unit_deep", tiling(UnitTiling::DEEP)),
        unit(
            "wgrad_unit_small",
            UnitStrategy::Inferred(TileSizeSelection::MinTileSize),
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

impl Kernel {
    /// Whether the kernel can serve the weight gradient `key` states on `hw`; the real shapes can
    /// still refuse it at launch.
    pub(super) fn serves(&self, key: &ConvKey, hw: &Hardware) -> bool {
        let rank = key.kernel_size.len();
        let ungrouped = key.groups == 1;
        let pointwise = key.is_pointwise() && key.stride.iter().all(|&stride| stride == 1);
        let half_or_f32 = matches!(key.dtype, DType::F16 | DType::BF16 | DType::F32);
        match self {
            Kernel::Depthwise => {
                rank == 2 && key.dtype == DType::F32 && key.groups == key.in_channels
            }
            Kernel::DepthwiseFolded => key.groups > 1 && key.groups == key.in_channels,
            Kernel::Im2col => ungrouped && !pointwise,
            Kernel::Im2col1x1 | Kernel::Im2col1x1Split => ungrouped && pointwise,
            Kernel::Split(_) => {
                ungrouped && half_or_f32 && offers_tile(hw, AcceleratedTileKind::Mma)
            }
            Kernel::Unit(_) => {
                ungrouped
                    && key.lowers_f32()
                    && (1..=3).contains(&rank)
                    && hw.properties.hardware.num_cpu_cores.is_none()
            }
            Kernel::Gemm(kind, tile) => {
                let reads = match kind {
                    GemmKind::Tma => hw.properties.features.tma.contains(Tma::Base),
                    GemmKind::Sync | GemmKind::Async => true,
                };
                ungrouped && half_or_f32 && reads && offers_tile(hw, *tile)
            }
        }
    }
}

impl KernelCandidate {
    pub(super) fn launch<const N: usize>(
        &self,
        call: ConvWeightCall<N>,
    ) -> Result<ConvProduct, String> {
        let product = ConvProduct::of(&call);
        let ConvWeightCall {
            input,
            out_grad,
            weight_grad,
            options,
        } = call;
        match self.kernel {
            Kernel::Depthwise => wgrad_depthwise::<N>(input, out_grad, weight_grad, options),
            Kernel::DepthwiseFolded => {
                wgrad_depthwise_folded::<N>(input, out_grad, weight_grad, options)
            }
            Kernel::Im2col => wgrad_im2col::<N>(input, out_grad, weight_grad, options),
            Kernel::Im2col1x1 => wgrad_im2col_1x1::<N>(input, out_grad, weight_grad, options),
            Kernel::Im2col1x1Split => {
                wgrad_im2col_1x1_split::<N>(input, out_grad, weight_grad, options)
            }
            Kernel::Split(order) => {
                wgrad_split_implicit::<N>(input, out_grad, weight_grad, options, order)
            }
            Kernel::Unit(strategy) => {
                wgrad_unit::<N>(input, out_grad, weight_grad, options, strategy)
            }
            Kernel::Gemm(GemmKind::Sync, tile) => {
                wgrad_gemm_simple_sync::<N>(input, out_grad, weight_grad, options, tile)
            }
            Kernel::Gemm(GemmKind::Async, tile) => {
                wgrad_gemm_simple_async::<N>(input, out_grad, weight_grad, options, tile)
            }
            Kernel::Gemm(GemmKind::Tma, tile) => {
                wgrad_gemm_simple_tma::<N>(input, out_grad, weight_grad, options, tile)
            }
        }
        .map_err(|why: ConvSetupError| {
            format!("{} does not serve this problem: {why:?}", self.name)
        })?;
        Ok(product)
    }
}

impl TuneCandidate for KernelCandidate {
    type Strategy = &'static str;
    type Key = ConvKey;
    type Blueprint = ();

    fn strategy(&self) -> &&'static str {
        &self.name
    }

    fn priority(&self, key: &ConvKey) -> CandidatePriority {
        match self.kernel.serves(key, &self.hardware) {
            true => CandidatePriority::UNPREDICTED,
            false => CandidatePriority::LAST,
        }
    }
}

pub(super) fn launch_tile<const N: usize>(
    tile: &TileCandidate,
    call: ConvWeightCall<N>,
) -> Result<ConvProduct, String> {
    let product = ConvProduct::of(&call);
    let ConvWeightCall {
        input,
        out_grad,
        weight_grad,
        options,
    } = call;
    wgrad_tile::<N>(tile.routine(), &input, &out_grad, &weight_grad, &options)
        .map_err(|why| format!("the tile setting does not serve this problem: {why:?}"))?;
    Ok(product)
}
