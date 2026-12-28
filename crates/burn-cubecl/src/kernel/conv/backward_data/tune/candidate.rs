//! The candidates of the data gradient race: the tile routine at each of its settings, whole and
//! once a stride phase, and the other data gradient kernels, each by name.

use super::base::ConvDataCall;
use crate::{
    kernel::conv::{
        ConvCandidates, ConvKernel, ConvRaceKey, GemmKind, KernelCandidate, TileCandidate,
        backward_data::{
            dgrad_direct,
            implicit_gemm::*,
            stride_phases::{
                MOST_PHASE_COUNT, PhasedTileCandidate, dgrad_stride_phases, dgrad_tile_phases,
            },
        },
        cause, conv_group, dgrad_tile,
        im2col::{dgrad_im2col, dgrad_im2col_1x1},
        register,
        unit::dgrad_unit,
        windows,
    },
    tune::{CheckedOutput, HasDestination, Predictor},
};
use cubek::convolution::{
    AcceleratedTileKind, UnitStrategy, UnitTiling, components::ConvolutionOperation,
};
use cubek::std::Hardware;
use std::sync::Arc;

/// How a kernel other than the tile routine launches.
#[derive(Clone, Copy)]
pub(super) enum Kernel {
    Im2col,
    Im2col1x1,
    StridePhases,
    Direct,
    Unit(UnitStrategy),
    GemmSync(AcceleratedTileKind),
    GemmAsync(AcceleratedTileKind),
}

type DataKernel = KernelCandidate<Kernel>;

/// Adds the tile settings, whole and split by stride, and the other kernels to `autotune` as one
/// group.
pub(super) fn register_candidates<const N: usize>(
    mut autotune: ConvCandidates<ConvDataCall<N>>,
    predictor: &Predictor,
) -> ConvCandidates<ConvDataCall<N>> {
    let group = conv_group(&mut autotune);
    register(
        autotune,
        &group,
        predictor,
        ConvolutionOperation::BackwardData,
        kernels(&Arc::new(predictor.hardware().clone())),
        launch_tile::<N>,
        launch_kernel::<N>,
    )
    .prioritized(
        &group,
        PhasedTileCandidate::list(predictor),
        launch_phased_tile::<N>,
    )
}

fn kernels(hw: &Arc<Hardware>) -> Vec<DataKernel> {
    let named = |name, kernel| KernelCandidate::new(name, kernel, hw);
    let unit = |name, tiling| named(name, Kernel::Unit(UnitStrategy::Fixed(tiling)));
    vec![
        named("dgrad_stride_phases", Kernel::StridePhases),
        named("dgrad_im2col_1x1", Kernel::Im2col1x1),
        named("dgrad_im2col", Kernel::Im2col),
        unit("dgrad_unit_narrow", UnitTiling::NARROW),
        unit("dgrad_unit_balanced", UnitTiling::BALANCED),
        unit("dgrad_unit_wide", UnitTiling::WIDE),
        unit("dgrad_unit_deep", UnitTiling::DEEP),
        unit("dgrad_unit_tall", UnitTiling::TALL),
        named("dgrad_direct", Kernel::Direct),
        named(
            "simple_sync_cmma",
            Kernel::GemmSync(AcceleratedTileKind::Cmma),
        ),
        named(
            "simple_sync_mma",
            Kernel::GemmSync(AcceleratedTileKind::Mma),
        ),
        named(
            "simple_async_cmma",
            Kernel::GemmAsync(AcceleratedTileKind::Cmma),
        ),
        named(
            "simple_async_mma",
            Kernel::GemmAsync(AcceleratedTileKind::Mma),
        ),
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
                    && (2..=MOST_PHASE_COUNT).contains(&phases)
                    && key.dtype.is_float()
            }
            Kernel::Direct => key.kernel_size.len() <= 2,
            Kernel::Im2col1x1 => key.is_pointwise() && unit_stride && key.is_ungrouped(),
            Kernel::Im2col => key.is_ungrouped() && !(key.is_pointwise() && unit_stride),
            Kernel::Unit(_) => key.served_by_unit(hw),
            Kernel::GemmSync(tile) => unit_stride && key.served_by_gemm(hw, GemmKind::Sync, *tile),
            Kernel::GemmAsync(tile) => {
                unit_stride && key.served_by_gemm(hw, GemmKind::Async, *tile)
            }
        }
    }
}

fn launch_tile<const N: usize>(
    tile: &TileCandidate,
    call: ConvDataCall<N>,
) -> Result<CheckedOutput, String> {
    call.produce(|call| {
        dgrad_tile(
            tile.routine(),
            &call.out_grad,
            &call.weights,
            &call.in_grad,
            &windows(
                &call.options.stride,
                &call.options.padding,
                &call.options.dilation,
            ),
            call.options.groups,
        )
        .map_err(|why| tile.refusal(why))
    })
}

fn launch_phased_tile<const N: usize>(
    phased: &PhasedTileCandidate,
    call: ConvDataCall<N>,
) -> Result<CheckedOutput, String> {
    call.produce(|call| {
        dgrad_tile_phases::<N>(
            phased.tile().routine(),
            &call.out_grad,
            &call.weights,
            &call.in_grad,
            &call.options,
        )
        .map_err(|why| phased.tile().refusal(why))
    })
}

fn launch_kernel<const N: usize>(
    candidate: &DataKernel,
    call: ConvDataCall<N>,
) -> Result<CheckedOutput, String> {
    call.produce(|call| {
        let ConvDataCall {
            out_grad,
            weights,
            in_grad,
            options,
        } = call;
        match candidate.kernel() {
            Kernel::StridePhases => dgrad_stride_phases::<N>(out_grad, weights, in_grad, options),
            Kernel::Direct => dgrad_direct::<N>(out_grad, weights, in_grad, options),
            Kernel::Im2col1x1 => dgrad_im2col_1x1::<N>(out_grad, weights, in_grad, options),
            Kernel::Im2col => dgrad_im2col::<N>(out_grad, weights, in_grad, options),
            Kernel::Unit(strategy) => {
                dgrad_unit::<N>(out_grad, weights, in_grad, options, strategy)
            }
            Kernel::GemmSync(tile) => {
                dgrad_gemm_simple_sync::<N>(out_grad, weights, in_grad, options, tile)
            }
            Kernel::GemmAsync(tile) => {
                dgrad_gemm_simple_async::<N>(out_grad, weights, in_grad, options, tile)
            }
        }
        .map_err(|why| candidate.refusal(cause(why)))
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
            for case in UNIT_STRIDE.iter().chain([&STRIDED]) {
                let operands = case.operands(dtype);
                let call = ConvDataCall::<2> {
                    in_grad: blank(&operands.input),
                    weights: operands.weight,
                    out_grad: operands.out,
                    options: operands.options,
                };
                let key = super::super::key::create_key(&call);
                time_all(
                    ConvolutionOperation::BackwardData,
                    case,
                    dtype,
                    key,
                    kernels,
                    &[
                        ("tiled", &launch_tile::<2>),
                        (
                            "tiled split",
                            &|tile: &TileCandidate, call: ConvDataCall<2>| {
                                call.produce(|call| {
                                    dgrad_tile_phases::<2>(
                                        tile.routine(),
                                        &call.out_grad,
                                        &call.weights,
                                        &call.in_grad,
                                        &call.options,
                                    )
                                    .map_err(|why| format!("{why:?}"))
                                })
                            },
                        ),
                    ],
                    launch_kernel::<2>,
                    call,
                );
            }
        }
        let _ = (&STEM, &STRIDED);
    }
}
