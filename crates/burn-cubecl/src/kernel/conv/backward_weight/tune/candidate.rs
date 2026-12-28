//! The candidates of the weight gradient race: the tile routine at each of its settings, and the
//! other weight gradient kernels, each by name.

use super::base::ConvWeightCall;
use crate::{
    kernel::conv::{
        ConvCandidates, ConvKernel, ConvRaceKey, GEMM_KERNELS, GemmKind, KernelCandidate,
        TileCandidate,
        backward_weight::{
            depthwise::wgrad_depthwise,
            implicit_gemm::*,
            split_implicit::{split_supports, wgrad_split_implicit},
            wgrad_depthwise_folded,
        },
        cause, conv_group,
        im2col::{wgrad_im2col, wgrad_im2col_1x1, wgrad_im2col_1x1_split},
        register,
        unit::wgrad_unit,
        wgrad_tile,
    },
    tune::{CheckedOutput, HasDestination, Predictor},
};
use burn_backend::DType;
use cubek::convolution::{
    AcceleratedTileKind, UnitStrategy, UnitTiling, backward_weight::split::PartialColumnOrder,
    components::ConvolutionOperation,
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
    let unit = |name, tiling| named(name, Kernel::Unit(UnitStrategy::Fixed(tiling)));
    let mut kernels = vec![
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
    ];
    kernels.extend(GEMM_KERNELS.map(|(name, kind, tile)| named(name, Kernel::Gemm(kind, tile))));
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
                let call = ConvWeightCall::<2> {
                    weight_grad: blank(&operands.weight),
                    input: operands.input,
                    out_grad: operands.out,
                    options: operands.options,
                };
                let key = super::super::key::create_key(&call);
                time_all(
                    ConvolutionOperation::BackwardWeight,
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
