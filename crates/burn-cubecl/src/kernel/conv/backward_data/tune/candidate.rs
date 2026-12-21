//! The candidates of the data gradient race: the tile routine at each of its settings, and the
//! other data gradient kernels, each by name.

use super::base::{ConvCandidates, ConvDataCall};
use crate::{
    kernel::conv::{
        ConvIdentity, ConvKernel, ConvProduct, ConvRaceKey, GemmKind, KernelCandidate,
        backward_data::{implicit_gemm::*, stride_phases::dgrad_stride_phases},
        gemm_serves,
        im2col::{dgrad_im2col, dgrad_im2col_1x1},
        tile::{TileCandidate, dgrad_tile},
        unit::dgrad_unit,
        unit_serves,
    },
    tune::{GroupPriority, Predictor},
};
use cubek::convolution::{
    AcceleratedTileKind, UnitStrategy, UnitTiling,
    components::{ConvSetupError, ConvolutionOperation},
};
use cubek::std::Hardware;

/// How a kernel other than the tile routine launches.
#[derive(Clone, Copy)]
pub(super) enum Kernel {
    Im2col,
    Im2col1x1,
    StridePhases,
    Unit(UnitStrategy),
    Gemm(GemmKind, AcceleratedTileKind),
}

type DataKernel = KernelCandidate<Kernel>;

/// Adds the tile settings and the other kernels to `autotune` as one group.
pub(super) fn register<const N: usize>(
    mut autotune: ConvCandidates<N>,
    predictor: &Predictor,
) -> ConvCandidates<N> {
    let tiles = TileCandidate::list(predictor, ConvolutionOperation::BackwardData);
    let group = autotune.group("conv", GroupPriority::DEFAULT);
    autotune
        .identified(&group, tiles, ConvIdentity::new, launch_tile::<N>)
        .prioritized(&group, kernels(predictor.hardware()), launch_kernel::<N>)
}

fn kernels(hw: &Hardware) -> Vec<DataKernel> {
    let named = |name, kernel| KernelCandidate::new(name, kernel, hw);
    let unit = |name, tiling| named(name, Kernel::Unit(UnitStrategy::Fixed(tiling)));
    let gemm = |name, kind, tile| named(name, Kernel::Gemm(kind, tile));
    vec![
        named("dgrad_stride_phases", Kernel::StridePhases),
        named("dgrad_im2col_1x1", Kernel::Im2col1x1),
        named("dgrad_im2col", Kernel::Im2col),
        unit("dgrad_unit_narrow", UnitTiling::NARROW),
        unit("dgrad_unit_balanced", UnitTiling::BALANCED),
        unit("dgrad_unit_wide", UnitTiling::WIDE),
        unit("dgrad_unit_deep", UnitTiling::DEEP),
        unit("dgrad_unit_tall", UnitTiling::TALL),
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
        // The kernel declines until cubek's data gradient reads through TMA; it is listed so it
        // is raced once it does.
        gemm("simple_tma_mma", GemmKind::Tma, AcceleratedTileKind::Mma),
    ]
}

impl ConvKernel for Kernel {
    fn serves(&self, key: &ConvRaceKey, hw: &Hardware) -> bool {
        let unit_stride = key.stride.iter().all(|&stride| stride == 1);
        let unit_dilation = key.dilation.iter().all(|&dilation| dilation == 1);
        let phases = key.stride.iter().product::<usize>();
        match self {
            Kernel::StridePhases => {
                key.is_ungrouped()
                    && unit_dilation
                    && (2..=16).contains(&phases)
                    && key.dtype.is_float()
            }
            Kernel::Im2col1x1 => key.is_pointwise() && unit_stride && key.is_ungrouped(),
            Kernel::Im2col => key.is_ungrouped() && !(key.is_pointwise() && unit_stride),
            Kernel::Unit(_) => unit_serves(key, hw),
            Kernel::Gemm(kind, tile) => unit_stride && gemm_serves(key, hw, *kind, *tile),
        }
    }
}

fn launch_tile<const N: usize>(
    tile: &TileCandidate,
    call: ConvDataCall<N>,
) -> Result<ConvProduct, String> {
    call.produce(|call| {
        dgrad_tile::<N>(
            tile.routine(),
            &call.out_grad,
            &call.weights,
            &call.in_grad,
            &call.options,
        )
        .map_err(|why| format!("the tile setting does not serve this problem: {why:?}"))
    })
}

fn launch_kernel<const N: usize>(
    candidate: &DataKernel,
    call: ConvDataCall<N>,
) -> Result<ConvProduct, String> {
    call.produce(|call| {
        let ConvDataCall {
            out_grad,
            weights,
            in_grad,
            options,
        } = call;
        let result: Result<(), ConvSetupError> = match candidate.kernel() {
            Kernel::StridePhases => dgrad_stride_phases::<N>(out_grad, weights, in_grad, options),
            Kernel::Im2col1x1 => dgrad_im2col_1x1::<N>(out_grad, weights, in_grad, options),
            Kernel::Im2col => dgrad_im2col::<N>(out_grad, weights, in_grad, options),
            Kernel::Unit(strategy) => {
                dgrad_unit::<N>(out_grad, weights, in_grad, options, strategy)
            }
            Kernel::Gemm(GemmKind::Sync, tile) => {
                dgrad_gemm_simple_sync::<N>(out_grad, weights, in_grad, options, tile)
            }
            Kernel::Gemm(GemmKind::Async, tile) => {
                dgrad_gemm_simple_async::<N>(out_grad, weights, in_grad, options, tile)
            }
            Kernel::Gemm(GemmKind::Tma, tile) => {
                dgrad_gemm_simple_tma::<N>(out_grad, weights, in_grad, options, tile)
            }
        };
        result.map_err(|why| format!("{} does not serve this problem: {why:?}", candidate.name()))
    })
}
