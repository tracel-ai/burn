use burn_backend::cubecl::autotune::{RACED_PRIORITY, raced_group};
use burn_backend::cubecl::dtype_to_storage_type;
use burn_backend::ops::ConvOptions;
use burn_std::Shape;
use cubecl::{
    ir::ElemType,
    tune::{Anchor, LocalTuner, Tunable, TunableSet, local_tuner},
};
use cubek::convolution::{AcceleratedTileKind, UnitStrategy, UnitTiling};

use crate::{
    CubeAutotuneKey, CubeTuneId,
    kernel::conv::{
        ConvAutotuneKey,
        backward_data::{
            fallback::conv_data_backward_fallback, implicit_gemm::*,
            stride_phases::dgrad_stride_phases,
        },
        im2col::{dgrad_im2col, dgrad_im2col_1x1},
        unit::dgrad_unit,
    },
    tensor::CubeTensor,
};

/// Executes autotune on the data gradient of conv operations.
pub fn dgrad_autotune<const N: usize>(
    out_grad: CubeTensor,
    weights: CubeTensor,
    input_shape: Shape,
    options: ConvOptions<N>,
) -> CubeTensor {
    let client = out_grad.client.clone();

    static TUNER: LocalTuner<CubeAutotuneKey, CubeTuneId> = local_tuner!();

    // Note: TMA isn't currently implemented properly, and will always error.
    // It's kept here so it gets automatically enabled as soon as cubek updates.
    // No CMMA for TMA because swizzling will be mandatory for good performance on dgrad.
    let tune_id = CubeTuneId::new(&out_grad.client, &out_grad.device);
    let tunables = TUNER.init(&tune_id, || {
        let raced = raced_group("kernels");
        TunableSet::new(create_key::<N>, create_dgrad_input::<N>)
            .with(
                Tunable::new(
                    "dgrad_fallback",
                    |(out_grad, weights, input_shape, options)| {
                        conv_data_backward_fallback::<N>(out_grad, weights, input_shape, options)
                    },
                )
                .group(&raced, |_| RACED_PRIORITY),
            )
            .with(
                Tunable::new(
                    "dgrad_stride_phases",
                    |(out_grad, weights, input_shape, options)| {
                        dgrad_stride_phases::<N>(out_grad, weights, input_shape, options)
                    },
                )
                .group(&raced, |_| RACED_PRIORITY),
            )
            // Pointwise unit stride only; `dgrad_im2col` declines this shape so
            // the unmaterialised matmul is the dense candidate.
            .with(
                Tunable::new(
                    "dgrad_im2col_1x1",
                    |(out_grad, weights, input_shape, options)| {
                        dgrad_im2col_1x1::<N>(out_grad, weights, input_shape, options)
                    },
                )
                .group(&raced, |_| RACED_PRIORITY),
            )
            // Every other `groups == 1` dense shape, including stride other
            // than 1, which the implicit-GEMM candidates below decline in
            // setup. Materialises `[M, taps * C_in]` and scatter-adds; autotune
            // drops it when that loses.
            .with(
                Tunable::new(
                    "dgrad_im2col",
                    |(out_grad, weights, input_shape, options)| {
                        dgrad_im2col::<N>(out_grad, weights, input_shape, options)
                    },
                )
                .group(&raced, |_| RACED_PRIORITY),
            )
            // The data gradient's matmul has `N = C_in`, `M = batch * input
            // spatial` and `K = taps * C_out`; the same regime span as the
            // forward applies, so it carries the same forced tilings. A cached
            // key that does not fit any of them still falls back in `dgrad_unit`.
            .with(
                Tunable::new("dgrad_unit_narrow", |(grad, weights, shape, options)| {
                    dgrad_unit(
                        grad,
                        weights,
                        shape,
                        options,
                        UnitStrategy::Fixed(UnitTiling::NARROW),
                    )
                })
                .group(&raced, |_| RACED_PRIORITY),
            )
            .with(
                Tunable::new("dgrad_unit_balanced", |(grad, weights, shape, options)| {
                    dgrad_unit(
                        grad,
                        weights,
                        shape,
                        options,
                        UnitStrategy::Fixed(UnitTiling::BALANCED),
                    )
                })
                .group(&raced, |_| RACED_PRIORITY),
            )
            .with(
                Tunable::new("dgrad_unit_wide", |(grad, weights, shape, options)| {
                    dgrad_unit(
                        grad,
                        weights,
                        shape,
                        options,
                        UnitStrategy::Fixed(UnitTiling::WIDE),
                    )
                })
                .group(&raced, |_| RACED_PRIORITY),
            )
            .with(
                Tunable::new("dgrad_unit_deep", |(grad, weights, shape, options)| {
                    dgrad_unit(
                        grad,
                        weights,
                        shape,
                        options,
                        UnitStrategy::Fixed(UnitTiling::DEEP),
                    )
                })
                .group(&raced, |_| RACED_PRIORITY),
            )
            .with(
                Tunable::new("dgrad_unit_tall", |(grad, weights, shape, options)| {
                    dgrad_unit(
                        grad,
                        weights,
                        shape,
                        options,
                        UnitStrategy::Fixed(UnitTiling::TALL),
                    )
                })
                .group(&raced, |_| RACED_PRIORITY),
            )
            .with(
                Tunable::new(
                    "simple_sync_cmma",
                    |(out_grad, weights, input_shape, options)| {
                        dgrad_gemm_simple_sync(
                            out_grad,
                            weights,
                            input_shape,
                            options,
                            AcceleratedTileKind::Cmma,
                        )
                    },
                )
                .group(&raced, |_| RACED_PRIORITY),
            )
            .with(
                Tunable::new(
                    "simple_sync_mma",
                    |(out_grad, weights, input_shape, options)| {
                        dgrad_gemm_simple_sync(
                            out_grad,
                            weights,
                            input_shape,
                            options,
                            AcceleratedTileKind::Mma,
                        )
                    },
                )
                .group(&raced, |_| RACED_PRIORITY),
            )
            .with(
                Tunable::new(
                    "simple_async_cmma",
                    |(out_grad, weights, input_shape, options)| {
                        dgrad_gemm_simple_async(
                            out_grad,
                            weights,
                            input_shape,
                            options,
                            AcceleratedTileKind::Cmma,
                        )
                    },
                )
                .group(&raced, |_| RACED_PRIORITY),
            )
            .with(
                Tunable::new(
                    "simple_async_mma",
                    |(out_grad, weights, input_shape, options)| {
                        dgrad_gemm_simple_async(
                            out_grad,
                            weights,
                            input_shape,
                            options,
                            AcceleratedTileKind::Mma,
                        )
                    },
                )
                .group(&raced, |_| RACED_PRIORITY),
            )
            .with(
                Tunable::new(
                    "simple_tma_mma",
                    |(out_grad, weights, input_shape, options)| {
                        dgrad_gemm_simple_tma(
                            out_grad,
                            weights,
                            input_shape,
                            options,
                            AcceleratedTileKind::Mma,
                        )
                    },
                )
                .group(&raced, |_| RACED_PRIORITY),
            )
    });

    TUNER.execute(
        &tune_id,
        &client,
        tunables,
        (out_grad, weights, input_shape, options),
    )
}

pub fn create_dgrad_input<const N: usize>(
    _key: &CubeAutotuneKey,
    (out_grad, weights, input_shape, options): &(CubeTensor, CubeTensor, Shape, ConvOptions<N>),
) -> (CubeTensor, CubeTensor, Shape, ConvOptions<N>) {
    (
        out_grad.clone(),
        weights.clone(),
        input_shape.clone(),
        options.clone(),
    )
}

fn create_key<const N: usize>(
    (out_grad, weights, input_shape, options): &(CubeTensor, CubeTensor, Shape, ConvOptions<N>),
) -> CubeAutotuneKey {
    let dtype = out_grad.dtype;
    let rank = out_grad.meta.num_dims();
    let dim_c = rank - 1;

    let batch_size = out_grad.meta.shape()[0];
    let in_channels = input_shape[dim_c];
    let out_channels = out_grad.meta.shape()[dim_c];

    let kernel_size = weights.meta.shape()[1..dim_c].to_vec();
    let in_shape = input_shape[1..dim_c]
        .iter()
        .map(|shape| Anchor::default().round(*shape))
        .collect();

    let ConvOptions {
        stride,
        padding,
        dilation,
        groups,
    } = options.clone();

    let lhs_stride_align = if out_grad.meta.strides()[dim_c] == 1 {
        stride_align(
            out_grad.meta.strides(),
            dtype_to_storage_type(out_grad.dtype),
        )
    } else {
        0
    };
    let lhs_shape_align = pow2_factor(out_channels).min(lhs_stride_align);
    let rhs_stride_align = if weights.meta.strides()[dim_c] == 1 {
        stride_align(weights.meta.strides(), dtype_to_storage_type(weights.dtype))
    } else {
        0
    };
    let rhs_shape_align = pow2_factor(in_channels).min(rhs_stride_align);

    CubeAutotuneKey::Conv(ConvAutotuneKey::new(
        kernel_size,
        stride.to_vec(),
        padding.to_vec(),
        dilation.to_vec(),
        groups,
        in_channels,
        out_channels,
        in_shape,
        batch_size,
        false,
        false,
        dtype,
        lhs_shape_align,
        lhs_stride_align,
        rhs_shape_align,
        rhs_stride_align,
    ))
}

/// Maximum factor relevant for strides. Currently set to 2^10 because that's 128-byte swizzle's
/// repeat number, so it's the largest align that can have performance impacts.
const MAX_STRIDE_FACTOR: u32 = 10;

/// Defines the non-contiguous stride alignment in terms of powers of two
fn stride_align(strides: &[usize], elem: ElemType) -> u8 {
    let max = MAX_STRIDE_FACTOR;
    let dim_c = strides.len() - 1;
    let factor = strides[..dim_c]
        .iter()
        .map(|it| (*it * elem.size_bits()) / 8)
        .map(|it| it.trailing_zeros())
        .min()
        .unwrap_or(max);
    factor.min(max) as u8
}

/// Defines the potential vectorization.
fn pow2_factor(axis: usize) -> u8 {
    axis.trailing_zeros().min(4) as u8
}
