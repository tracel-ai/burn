use burn_backend::ops::ModuleOps;
use burn_dispatch::Dispatch;
use burn_std::{MatmulTransformAction, MatmulTransformAnalysis, MatmulTransformPolicy};

pub use crate::ops::{
    CoordinateTransformMode, Interpolate3dOptions, InterpolateMode, InterpolateOptions,
};
use crate::{
    Bool, DType, Int, Shape, Tensor, check,
    check::TensorCheck,
    kind::Basic,
    ops::{
        AttentionModuleOptions, AvgPoolOptions, BridgeTensor, ConvOptions, ConvTransposeOptions,
        DeformConvOptions, MaxPoolOptions, PadMode, UnfoldOptions,
    },
};

/// Applies batch normalization using explicitly supplied channel statistics.
///
/// `input` has shape `[batch, channels, ...]`; `gamma`, `beta`, `mean`, and
/// `variance` each have shape `[channels]`.
///
/// This function doesn't calculate or update statistics. Callers may supply
/// running statistics for inference or batch statistics calculated by a
/// training path.
pub fn batch_norm<const D: usize>(
    input: Tensor<D>,
    gamma: Tensor<1>,
    beta: Tensor<1>,
    mean: Tensor<1>,
    variance: Tensor<1>,
    epsilon: f64,
) -> Tensor<D> {
    check!(TensorCheck::batch_norm(
        "batch_norm",
        &input,
        &gamma,
        &beta,
        Some(&mean),
        Some(&variance),
    ));
    Tensor::new(BridgeTensor::float(Dispatch::batch_norm(
        input.primitive.into_float(),
        gamma.primitive.into_float(),
        beta.primitive.into_float(),
        mean.primitive.into_float(),
        variance.primitive.into_float(),
        epsilon,
    )))
}

/// Output and batch statistics from [`batch_norm_train`].
pub struct BatchNormTrainOutput<const D: usize> {
    /// The normalized input, with the same shape as the input.
    pub output: Tensor<D>,

    /// The batch mean with shape `[channels]`, detached on autodiff devices.
    pub mean: Tensor<1>,

    /// The biased (population) batch variance with shape `[channels]`, excluding
    /// epsilon and detached on autodiff devices.
    pub variance: Tensor<1>,
}

/// Applies batch normalization using statistics computed from the input batch.
///
/// `input` has shape `[batch, channels, ...]`; `gamma` and `beta` have shape
/// `[channels]`.
///
/// Returns the normalized input with its original shape, along with the batch
/// mean and biased (population) variance, both with shape `[channels]`.
/// Statistics are computed over every dimension except the channel dimension.
/// The returned variance excludes `epsilon`.
///
/// This function does not update running statistics. For normalization using
/// explicitly supplied statistics, use [`batch_norm`].
///
/// # Autodiff
///
/// This function can be used with or without autodiff. It does not enable
/// gradient tracking.
///
/// On an autodiff-enabled device, gradients through the normalized output
/// account for the dependence of the batch statistics on the input. The returned
/// mean and variance remain on the same device but are detached.
pub fn batch_norm_train<const D: usize>(
    input: Tensor<D>,
    gamma: Tensor<1>,
    beta: Tensor<1>,
    epsilon: f64,
) -> BatchNormTrainOutput<D> {
    check!(TensorCheck::batch_norm(
        "batch_norm_train",
        &input,
        &gamma,
        &beta,
        None,
        None,
    ));
    let result = Dispatch::batch_norm_train(
        input.primitive.into_float(),
        gamma.primitive.into_float(),
        beta.primitive.into_float(),
        epsilon,
    );

    BatchNormTrainOutput {
        output: Tensor::new(BridgeTensor::float(result.output)),
        mean: Tensor::new(BridgeTensor::float(result.mean)),
        variance: Tensor::new(BridgeTensor::float(result.variance)),
    }
}

/// Computes the [CTC loss](burn_backend::ops::ModuleOps::ctc_loss).
///
/// CubeCL backends compute f16 and bf16 inputs internally in f32 and return
/// losses and gradients in the input dtype. Their shared-memory target-length
/// limit therefore uses f32 storage even for half-precision inputs.
///
/// # Arguments
///
/// * `log_probs` - Log-probabilities of shape `[T, N, C]`
/// * `targets` - Target label indices of shape `[N, S]`
/// * `input_lengths` - Actual input sequence lengths per batch element `[N]`
/// * `target_lengths` - Actual target lengths per batch element `[N]`
/// * `blank` - Index of the blank label
///
/// # Returns
///
/// Per-sample loss of shape `[N]`
pub fn ctc_loss(
    log_probs: Tensor<3>,
    targets: Tensor<2, Int>,
    input_lengths: Tensor<1, Int>,
    target_lengths: Tensor<1, Int>,
    blank: usize,
) -> Tensor<1> {
    Tensor::new(BridgeTensor::float(Dispatch::ctc_loss(
        log_probs.primitive.into_float(),
        targets.primitive.into(),
        input_lengths.primitive.into(),
        target_lengths.primitive.into(),
        blank,
    )))
}

/// Applies the [embedding module](burn_backend::ops::ModuleOps::embedding).
pub fn embedding(weights: Tensor<2>, indices: Tensor<2, Int>) -> Tensor<3> {
    Tensor::new(BridgeTensor::float(Dispatch::embedding(
        weights.primitive.into_float(),
        indices.primitive.into(),
    )))
}

/// Applies a [1D convolution](burn_backend::ops::ModuleOps::conv1d).
///
/// Supports symmetric and asymmetric padding through [`ConvOptions`].
/// The deprecated [`PaddedConvOptions`](crate::ops::PaddedConvOptions) is also
/// accepted for compatibility.
pub fn conv1d(
    x: Tensor<3>,
    weight: Tensor<3>,
    bias: Option<Tensor<1>>,
    options: impl Into<ConvOptions<1>>,
) -> Tensor<3> {
    let options = options.into();
    check!(TensorCheck::conv(
        "conv1d",
        &x,
        &weight,
        bias.as_ref(),
        options.groups,
    ));

    Tensor::new(BridgeTensor::float(Dispatch::conv1d(
        x.primitive.into_float(),
        weight.primitive.into_float(),
        bias.map(|b| b.primitive.into_float()),
        options,
    )))
}

/// Applies a [2D convolution](burn_backend::ops::ModuleOps::conv2d).
///
/// Supports symmetric and asymmetric padding through [`ConvOptions`].
/// The deprecated [`PaddedConvOptions`](crate::ops::PaddedConvOptions) is also
/// accepted for compatibility.
pub fn conv2d(
    x: Tensor<4>,
    weight: Tensor<4>,
    bias: Option<Tensor<1>>,
    options: impl Into<ConvOptions<2>>,
) -> Tensor<4> {
    let options = options.into();
    check!(TensorCheck::conv(
        "conv2d",
        &x,
        &weight,
        bias.as_ref(),
        options.groups,
    ));

    Tensor::new(BridgeTensor::float(Dispatch::conv2d(
        x.primitive.into_float(),
        weight.primitive.into_float(),
        bias.map(|b| b.primitive.into_float()),
        options,
    )))
}

/// Applies a [3D convolution](burn_backend::ops::ModuleOps::conv3d).
///
/// Supports symmetric and asymmetric padding. Asymmetric padding is applied by
/// zero-padding the input, so the backend always runs a symmetric convolution.
/// The deprecated [`PaddedConvOptions`](crate::ops::PaddedConvOptions) is also
/// accepted for compatibility.
pub fn conv3d(
    x: Tensor<5>,
    weight: Tensor<5>,
    bias: Option<Tensor<1>>,
    options: impl Into<ConvOptions<3>>,
) -> Tensor<5> {
    let options = options.into();
    check!(TensorCheck::conv(
        "conv3d",
        &x,
        &weight,
        bias.as_ref(),
        options.groups,
    ));

    let (x, options) = if options.is_asymmetric() {
        let padding = options.padding;
        let options = ConvOptions::new(options.stride, [0; 3], options.dilation, options.groups);
        (x.pad(padding, PadMode::Constant(0.0)), options)
    } else {
        (x, options)
    };

    Tensor::new(BridgeTensor::float(Dispatch::conv3d(
        x.primitive.into_float(),
        weight.primitive.into_float(),
        bias.map(|b| b.primitive.into_float()),
        options,
    )))
}

/// Applies a [Deformable 2D convolution](burn_backend::ops::ModuleOps::deform_conv2d).
pub fn deform_conv2d(
    x: Tensor<4>,
    offset: Tensor<4>,
    weight: Tensor<4>,
    mask: Option<Tensor<4>>,
    bias: Option<Tensor<1>>,
    options: DeformConvOptions<2>,
) -> Tensor<4> {
    let mut check = TensorCheck::conv(
        "deform_conv2d",
        &x,
        &weight,
        bias.as_ref(),
        options.weight_groups,
    )
    .binary_ops_device("deform_conv2d", &x.device(), &offset.device());

    check = check.binary_ops_float_dtype("deform_conv2d", &x, &offset);

    if let Some(mask) = &mask {
        check = check.binary_ops_device("deform_conv2d", &x.device(), &mask.device());
        check = check.binary_ops_float_dtype("deform_conv2d", &x, mask);
    }
    check!(check);

    Tensor::new(BridgeTensor::float(Dispatch::deform_conv2d(
        x.primitive.into_float(),
        offset.primitive.into_float(),
        weight.primitive.into_float(),
        mask.map(|m| m.primitive.into_float()),
        bias.map(|b| b.primitive.into_float()),
        options,
    )))
}

/// Applies a [1D transposed convolution](burn_backend::ops::ModuleOps::conv_transpose1d).
pub fn conv_transpose1d(
    x: Tensor<3>,
    weight: Tensor<3>,
    bias: Option<Tensor<1>>,
    options: ConvTransposeOptions<1>,
) -> Tensor<3> {
    check!(TensorCheck::conv_transpose(
        "conv_transpose1d",
        &x,
        &weight,
        bias.as_ref(),
    ));
    Tensor::new(BridgeTensor::float(Dispatch::conv_transpose1d(
        x.primitive.into_float(),
        weight.primitive.into_float(),
        bias.map(|b| b.primitive.into_float()),
        options,
    )))
}

/// Applies a [2D transposed convolution](burn_backend::ops::ModuleOps::conv_transpose2d).
pub fn conv_transpose2d(
    x: Tensor<4>,
    weight: Tensor<4>,
    bias: Option<Tensor<1>>,
    options: ConvTransposeOptions<2>,
) -> Tensor<4> {
    check!(TensorCheck::conv_transpose(
        "conv_transpose2d",
        &x,
        &weight,
        bias.as_ref(),
    ));
    Tensor::new(BridgeTensor::float(Dispatch::conv_transpose2d(
        x.primitive.into_float(),
        weight.primitive.into_float(),
        bias.map(|b| b.primitive.into_float()),
        options,
    )))
}

/// Applies a 3D transposed convolution](burn_backend::ops::ModuleOps::conv_transpose3d).
pub fn conv_transpose3d(
    x: Tensor<5>,
    weight: Tensor<5>,
    bias: Option<Tensor<1>>,
    options: ConvTransposeOptions<3>,
) -> Tensor<5> {
    check!(TensorCheck::conv_transpose(
        "conv_transpose3d",
        &x,
        &weight,
        bias.as_ref(),
    ));
    Tensor::new(BridgeTensor::float(Dispatch::conv_transpose3d(
        x.primitive.into_float(),
        weight.primitive.into_float(),
        bias.map(|b| b.primitive.into_float()),
        options,
    )))
}

/// Applies a [4D to 3D unfold](burn_backend::ops::ModuleOps::unfold4d).
pub fn unfold4d(x: Tensor<4>, kernel_size: [usize; 2], options: UnfoldOptions) -> Tensor<3> {
    Tensor::new(BridgeTensor::float(Dispatch::unfold4d(
        x.primitive.into_float(),
        kernel_size,
        options,
    )))
}

/// Applies a 3D to 4D fold, the inverse of [unfold4d].
///
/// Combines an array of sliding local blocks into a large containing tensor, summing the
/// values of blocks that overlap. This is the operation performed by
/// [`torch.nn.Fold`](https://pytorch.org/docs/stable/generated/torch.nn.Fold.html), and is the
/// adjoint of [unfold4d]: it reuses the same one-hot kernel through a [conv_transpose2d].
///
/// # Arguments
///
/// * `x` - Input columns of shape
///   `[batch_size, channels * kernel_size_0 * kernel_size_1, number_of_blocks]`.
/// * `output_size` - The spatial size `[height, width]` of the folded output tensor.
/// * `kernel_size` - The size of the sliding blocks.
/// * `options` - The stride, padding and dilation of the matching unfold.
///
/// # Returns
///
/// A tensor of shape `[batch_size, channels, output_size_0, output_size_1]`.
pub fn fold4d(
    x: Tensor<3>,
    output_size: [usize; 2],
    kernel_size: [usize; 2],
    options: UnfoldOptions,
) -> Tensor<4> {
    Tensor::new(BridgeTensor::float(Dispatch::fold4d(
        x.primitive.into_float(),
        output_size,
        kernel_size,
        options,
    )))
}

/// Applies a [1D max pooling](burn_backend::ops::ModuleOps::max_pool1d).
///
/// Supports symmetric and asymmetric padding through [`MaxPoolOptions`].
pub fn max_pool1d(x: Tensor<3>, options: MaxPoolOptions<1>) -> Tensor<3> {
    let dims = x.dims();
    let (x, padding) = pad_max_pool_input(x, &options);
    let output = Tensor::new(BridgeTensor::float(Dispatch::max_pool1d(
        x.primitive.into_float(),
        options.kernel_size[0],
        options.stride[0],
        padding[0],
        options.dilation[0],
        options.ceil_mode,
    )));

    drop_end_padding_windows(
        output,
        dims,
        options.stride,
        options.padding,
        options.ceil_mode,
    )
}

/// Applies a [2D max pooling](burn_backend::ops::ModuleOps::max_pool2d).
///
/// Supports symmetric and asymmetric padding through [`MaxPoolOptions`].
pub fn max_pool2d(x: Tensor<4>, options: MaxPoolOptions<2>) -> Tensor<4> {
    let dims = x.dims();
    let (x, padding) = pad_max_pool_input(x, &options);
    let output = Tensor::new(BridgeTensor::float(Dispatch::max_pool2d(
        x.primitive.into_float(),
        options.kernel_size,
        options.stride,
        padding,
        options.dilation,
        options.ceil_mode,
    )));

    drop_end_padding_windows(
        output,
        dims,
        options.stride,
        options.padding,
        options.ceil_mode,
    )
}

/// Applies a [3D max pooling](burn_backend::ops::ModuleOps::max_pool3d).
///
/// Supports symmetric and asymmetric padding through [`MaxPoolOptions`].
///
/// # Panics
///
/// - If any dimension of `kernel_size` is 0.
/// - If any dimension of `stride` is 0.
/// - If any dimension of `dilation` is 0.
/// - If any dimension of `padding` exceeds half the effective kernel size, `(kernel_size - 1) * dilation + 1`.
pub fn max_pool3d(x: Tensor<5>, options: MaxPoolOptions<3>) -> Tensor<5> {
    let kernel_size = options.kernel_size;
    let stride = options.stride;
    let dilation = options.dilation;
    assert!(
        kernel_size.iter().all(|&k| k > 0),
        "max_pool3d: kernel_size must be > 0, got {kernel_size:?}"
    );
    assert!(
        stride.iter().all(|&s| s > 0),
        "max_pool3d: stride must be > 0, got {stride:?}"
    );
    assert!(
        dilation.iter().all(|&d| d > 0),
        "max_pool3d: dilation must be > 0, got {dilation:?}"
    );
    let dims = x.dims();
    let (x, padding) = pad_max_pool_input(x, &options);
    for i in 0..3 {
        let effective_kernel = (kernel_size[i] - 1) * dilation[i] + 1;
        assert!(
            padding[i] <= effective_kernel / 2,
            "max_pool3d: padding must be <= effective kernel size / 2, got padding={:?}, kernel_size={:?}, dilation={:?}",
            padding,
            kernel_size,
            dilation
        );
    }
    let output = Tensor::new(BridgeTensor::float(Dispatch::max_pool3d(
        x.primitive.into_float(),
        kernel_size,
        stride,
        padding,
        dilation,
        options.ceil_mode,
    )));

    drop_end_padding_windows(output, dims, stride, options.padding, options.ceil_mode)
}

/// Applies a [2D avg pooling](burn_backend::ops::ModuleOps::avg_pool2d).
///
/// Supports symmetric and asymmetric padding through [`AvgPoolOptions`].
pub fn avg_pool2d(x: Tensor<4>, options: AvgPoolOptions<2>) -> Tensor<4> {
    avg_pool(x, &options, |x, padding, count_include_pad| {
        Tensor::new(BridgeTensor::float(Dispatch::avg_pool2d(
            x.primitive.into_float(),
            options.kernel_size,
            options.stride,
            padding,
            options.dilation,
            count_include_pad,
            options.ceil_mode,
        )))
    })
}

/// Applies a [3D avg pooling](burn_backend::ops::ModuleOps::avg_pool3d).
///
/// Supports symmetric and asymmetric padding through [`AvgPoolOptions`].
///
/// # Panics
///
/// - If any dimension of `kernel_size` is 0.
/// - If any dimension of `stride` is 0.
/// - If any dimension of `dilation` is 0.
/// - If any dimension of `padding` exceeds half the effective kernel size, `(kernel_size - 1) * dilation + 1`.
pub fn avg_pool3d(x: Tensor<5>, options: AvgPoolOptions<3>) -> Tensor<5> {
    let kernel_size = options.kernel_size;
    let stride = options.stride;
    let dilation = options.dilation;
    assert!(
        kernel_size.iter().all(|&k| k > 0),
        "avg_pool3d: kernel_size must be > 0, got {kernel_size:?}"
    );
    assert!(
        stride.iter().all(|&s| s > 0),
        "avg_pool3d: stride must be > 0, got {stride:?}"
    );
    assert!(
        dilation.iter().all(|&d| d > 0),
        "avg_pool3d: dilation must be > 0, got {dilation:?}"
    );
    avg_pool(x, &options, |x, padding, count_include_pad| {
        for i in 0..3 {
            let effective_kernel = (kernel_size[i] - 1) * dilation[i] + 1;
            assert!(
                padding[i] <= effective_kernel / 2,
                "avg_pool3d: padding must be <= effective kernel size / 2, got padding={:?}, kernel_size={:?}, dilation={:?}",
                padding,
                kernel_size,
                dilation
            );
        }
        Tensor::new(BridgeTensor::float(Dispatch::avg_pool3d(
            x.primitive.into_float(),
            kernel_size,
            stride,
            padding,
            dilation,
            count_include_pad,
            options.ceil_mode,
        )))
    })
}

/// Applies a [1D avg pooling](burn_backend::ops::ModuleOps::avg_pool1d).
///
/// Supports symmetric and asymmetric padding through [`AvgPoolOptions`].
pub fn avg_pool1d(x: Tensor<3>, options: AvgPoolOptions<1>) -> Tensor<3> {
    avg_pool(x, &options, |x, padding, count_include_pad| {
        Tensor::new(BridgeTensor::float(Dispatch::avg_pool1d(
            x.primitive.into_float(),
            options.kernel_size[0],
            options.stride[0],
            padding[0],
            options.dilation[0],
            count_include_pad,
            options.ceil_mode,
        )))
    })
}

/// Applies a [1D max pooling with indices](burn_backend::ops::ModuleOps::max_pool1d_with_indices).
///
/// Supports symmetric and asymmetric padding through [`MaxPoolOptions`].
/// Returned indices always refer to positions in the unpadded input.
pub fn max_pool1d_with_indices(
    x: Tensor<3>,
    options: MaxPoolOptions<1>,
) -> (Tensor<3>, Tensor<3, Int>) {
    let dims = x.dims();
    let [_, _, length] = dims;
    let indices_dtype = x.device().get_or_init_settings().int_dtype;
    let (x, padding) = pad_max_pool_input(x, &options);
    let output = Dispatch::max_pool1d_with_indices(
        x.primitive.into_float(),
        options.kernel_size[0],
        options.stride[0],
        padding[0],
        options.dilation[0],
        options.ceil_mode,
        indices_dtype,
    );
    let mut indices = Tensor::<3, Int>::new(BridgeTensor::int(output.indices));

    if options.is_asymmetric() {
        let (left, _) = options.padding[0];
        indices = unpad_indices(indices, left, length);
    }

    let output = Tensor::new(BridgeTensor::float(output.output));
    let MaxPoolOptions {
        stride,
        padding,
        ceil_mode,
        ..
    } = options;
    (
        drop_end_padding_windows(output, dims, stride, padding, ceil_mode),
        drop_end_padding_windows(indices, dims, stride, padding, ceil_mode),
    )
}

/// Applies a [2D max pooling with indices](burn_backend::ops::ModuleOps::max_pool2d_with_indices).
///
/// Supports symmetric and asymmetric padding through [`MaxPoolOptions`].
/// Returned indices always refer to positions in the unpadded input.
pub fn max_pool2d_with_indices(
    x: Tensor<4>,
    options: MaxPoolOptions<2>,
) -> (Tensor<4>, Tensor<4, Int>) {
    let dims = x.dims();
    let [_, _, height, width] = dims;
    let indices_dtype = x.device().get_or_init_settings().int_dtype;
    let (x, padding) = pad_max_pool_input(x, &options);
    let output = Dispatch::max_pool2d_with_indices(
        x.primitive.into_float(),
        options.kernel_size,
        options.stride,
        padding,
        options.dilation,
        options.ceil_mode,
        indices_dtype,
    );
    let mut indices = Tensor::<4, Int>::new(BridgeTensor::int(output.indices));

    if options.is_asymmetric() {
        let [(top, _), (left, right)] = options.padding;
        let width_padded = width + left + right;
        let rows = unpad_indices(indices.clone().div_scalar(width_padded as i64), top, height);
        let cols = unpad_indices(indices.remainder_scalar(width_padded as i64), left, width);
        indices = rows.mul_scalar(width as i64).add(cols);
    }

    let output = Tensor::new(BridgeTensor::float(output.output));
    let MaxPoolOptions {
        stride,
        padding,
        ceil_mode,
        ..
    } = options;
    (
        drop_end_padding_windows(output, dims, stride, padding, ceil_mode),
        drop_end_padding_windows(indices, dims, stride, padding, ceil_mode),
    )
}

/// When any dimension has asymmetric padding, materializes all padding with `-inf`
/// so the backend pools without padding.
///
/// Returns the input unchanged along with the backend padding when it is symmetric.
fn pad_max_pool_input<const D: usize, const N: usize>(
    x: Tensor<D>,
    options: &MaxPoolOptions<N>,
) -> (Tensor<D>, [usize; N]) {
    if options.is_asymmetric() {
        (
            x.pad(options.padding, PadMode::Constant(f32::NEG_INFINITY)),
            [0; N],
        )
    } else {
        (x, options.padding.map(|(begin, _)| begin))
    }
}

/// Maps positions along one padded dimension back to the unpadded input.
///
/// A window made only of padding and `-inf` inputs may select a padded position,
/// which is clamped to the nearest input position.
fn unpad_indices<const D: usize>(
    indices: Tensor<D, Int>,
    begin: usize,
    size: usize,
) -> Tensor<D, Int> {
    indices.sub_scalar(begin as i64).clamp(0, size as i64 - 1)
}

/// Average pooling with asymmetric padding support.
///
/// `pool` runs the backend operation with the given symmetric padding and
/// `count_include_pad` flag.
fn avg_pool<const D: usize, const N: usize>(
    x: Tensor<D>,
    options: &AvgPoolOptions<N>,
    pool: impl Fn(Tensor<D>, [usize; N], bool) -> Tensor<D>,
) -> Tensor<D> {
    if !options.is_asymmetric() {
        let padding = options.padding.map(|(begin, _)| begin);
        return pool(x, padding, options.count_include_pad);
    }

    let dims = x.dims();
    let valid = (!options.count_include_pad).then(|| {
        // Only the spatial dimensions matter for the validity mask.
        let mut shape = [1; D];
        shape[D - N..].copy_from_slice(&dims[D - N..]);
        Tensor::<D>::ones(shape, (&x.device(), x.dtype()))
            .pad(options.padding, PadMode::Constant(0.0))
    });
    let output = pool(
        x.pad(options.padding, PadMode::Constant(0.0)),
        [0; N],
        options.count_include_pad,
    );

    let output = match valid {
        // Materialized padding is indistinguishable from input to the backend. Pooling a
        // validity mask with the same settings recovers the fraction of real values in
        // each window, including partial windows created by ceil mode.
        Some(valid) => {
            let valid = pool(valid, [0; N], false);
            let empty = valid.clone().equal_elem(0.0);
            output / valid.mask_fill(empty, 1.0)
        }
        None => output,
    };

    drop_end_padding_windows(
        output,
        dims,
        options.stride,
        options.padding,
        options.ceil_mode,
    )
}

/// In ceil mode, drops the last window of each spatial dimension when it starts in the
/// end padding, matching PyTorch and ONNX.
///
/// Backends only drop such windows for padding they apply themselves, so one extra window
/// survives once asymmetric padding has been materialized. For backend-applied padding
/// the condition never holds and the output is returned unchanged.
///
/// One window is all there is to drop when the end padding is smaller than the kernel (the
/// range PyTorch and ONNX Runtime accept): floor mode never starts a window in it, and ceil
/// mode adds at most one. Larger end padding keeps floor-mode windows there, and only the
/// extra ceil window is dropped, as in the PyTorch and ONNX output-size formulas.
fn drop_end_padding_windows<const D: usize, const N: usize, K: Basic>(
    output: Tensor<D, K>,
    input_dims: [usize; D],
    stride: [usize; N],
    padding: [(usize, usize); N],
    ceil_mode: bool,
) -> Tensor<D, K> {
    if !ceil_mode {
        return output;
    }

    (0..N).fold(output, |output, i| {
        let dim = D - N + i;
        let size = output.dims()[dim];
        let (begin, _) = padding[i];
        if last_window_starts_in_end_padding(size, stride[i], input_dims[dim], begin) {
            output.narrow(dim, 0, size - 1)
        } else {
            output
        }
    })
}

/// Whether the last of `size` ceil-mode windows starts in the end padding, past the input and
/// the `begin` padding before it. See [`drop_end_padding_windows`].
fn last_window_starts_in_end_padding(
    size: usize,
    stride: usize,
    size_in: usize,
    begin: usize,
) -> bool {
    size > 1 && (size - 1) * stride >= size_in + begin
}

/// How a pooling function pads a dimension, which decides the size of its output.
#[derive(Clone, Copy)]
enum PoolPadding {
    /// The pooling function pads the input itself, which it does for every dimension once any one
    /// is padded asymmetrically, then drops the ceil-mode window that starts in the end padding
    /// (see [`drop_end_padding_windows`]).
    Materialized,
    /// The backend applies the symmetric padding, and the pooling function drops the ceil-mode
    /// window that starts in the end padding if `drops_end_window`.
    Backend { drops_end_window: bool },
}

/// One spatial dimension of a pool, as its options describe it.
struct PooledDimension {
    size_in: usize,
    kernel_size: usize,
    stride: usize,
    padding: (usize, usize),
    dilation: usize,
    ceil_mode: bool,
}

impl PooledDimension {
    /// The size of this dimension of the output, or `None` where the pool cannot size it: a zero
    /// kernel, stride or dilation, or a padded input shorter than the dilated kernel.
    fn output_size(&self, padding: PoolPadding) -> Option<usize> {
        let (begin, end) = self.padding;
        if self.kernel_size == 0 || self.stride == 0 || self.dilation == 0 {
            return None;
        }
        let (applied, size, drops_end_window) = match padding {
            PoolPadding::Materialized => (0, self.size_in + begin + end, true),
            PoolPadding::Backend { drops_end_window } => (begin, self.size_in, drops_end_window),
        };
        let effective_kernel = self.dilation * (self.kernel_size - 1) + 1;
        let padded = size + 2 * applied;
        let overhangs =
            self.ceil_mode && effective_kernel - padded.min(effective_kernel) < self.stride;
        if padded < effective_kernel && !overhangs {
            return None;
        }
        let size = burn_backend::ops::conv::calculate_pool_output_size(
            self.kernel_size,
            self.stride,
            applied,
            self.dilation,
            size,
            self.ceil_mode,
        );
        let dropped = drops_end_window
            && self.ceil_mode
            && last_window_starts_in_end_padding(size, self.stride, self.size_in, begin);
        match dropped {
            true => Some(size - 1),
            false => Some(size),
        }
    }
}

// The output sizes are functions rather than methods on the options: the options live in burn-std,
// below the sizing formulas the backends use in burn-backend.

/// The spatial size of the output [`max_pool1d`], [`max_pool2d`] or [`max_pool3d`] returns for
/// an input whose spatial size is `input_size`, or `None` where the options cannot size it: a
/// zero kernel, stride or dilation, or a padded input shorter than the dilated kernel.
pub fn max_pool_output_size<const N: usize>(
    input_size: [usize; N],
    options: &MaxPoolOptions<N>,
) -> Option<[usize; N]> {
    let padding = match options.is_asymmetric() {
        true => PoolPadding::Materialized,
        // Max pooling drops the window whether the padding is materialized or not.
        false => PoolPadding::Backend {
            drops_end_window: true,
        },
    };
    every_dimension(|i| {
        PooledDimension {
            size_in: input_size[i],
            kernel_size: options.kernel_size[i],
            stride: options.stride[i],
            padding: options.padding[i],
            dilation: options.dilation[i],
            ceil_mode: options.ceil_mode,
        }
        .output_size(padding)
    })
}

/// The spatial size of the output [`avg_pool1d`], [`avg_pool2d`] or [`avg_pool3d`] returns for
/// an input whose spatial size is `input_size`, or `None` where the options cannot size it: a
/// zero kernel, stride or dilation, or a padded input shorter than the dilated kernel.
pub fn avg_pool_output_size<const N: usize>(
    input_size: [usize; N],
    options: &AvgPoolOptions<N>,
) -> Option<[usize; N]> {
    let padding = match options.is_asymmetric() {
        true => PoolPadding::Materialized,
        // Average pooling drops it only from the padding it materializes.
        false => PoolPadding::Backend {
            drops_end_window: false,
        },
    };
    every_dimension(|i| {
        PooledDimension {
            size_in: input_size[i],
            kernel_size: options.kernel_size[i],
            stride: options.stride[i],
            padding: options.padding[i],
            dilation: options.dilation[i],
            ceil_mode: options.ceil_mode,
        }
        .output_size(padding)
    })
}

/// The spatial size of the output [`conv1d`], [`conv2d`] or [`conv3d`] returns for an input
/// whose spatial size is `input_size`, convolved with a weight of `weight_shape`
/// (`[channels_out, channels_in / groups, kernel_size..]`), or `None` where it cannot be sized: a
/// weight of another rank, a zero kernel, stride or dilation, or a padded input shorter than the
/// dilated kernel.
pub fn conv_output_size<const N: usize>(
    input_size: [usize; N],
    weight_shape: &Shape,
    options: &ConvOptions<N>,
) -> Option<[usize; N]> {
    let kernel_size = kernel_size::<N>(weight_shape)?;
    every_dimension(|i| {
        let (begin, end) = options.padding[i];
        let (stride, dilation) = (options.stride[i], options.dilation[i]);
        if kernel_size[i] == 0 || stride == 0 || dilation == 0 {
            return None;
        }
        let effective_kernel = dilation * (kernel_size[i] - 1) + 1;
        (input_size[i] + begin + end).checked_sub(effective_kernel)?;
        Some(
            burn_backend::ops::conv::calculate_conv_output_size_asymmetric(
                kernel_size[i],
                stride,
                (begin, end),
                dilation,
                input_size[i],
            ),
        )
    })
}

/// The spatial size of the output [`conv_transpose1d`], [`conv_transpose2d`] or
/// [`conv_transpose3d`] returns for an input whose spatial size is `input_size`, convolved with a
/// weight of `weight_shape` (`[channels_in, channels_out / groups, kernel_size..]`), or `None`
/// where it cannot be sized: a weight of another rank, an empty input, a zero kernel, stride or
/// dilation, or padding that crops away the whole output.
pub fn conv_transpose_output_size<const N: usize>(
    input_size: [usize; N],
    weight_shape: &Shape,
    options: &ConvTransposeOptions<N>,
) -> Option<[usize; N]> {
    let kernel_size = kernel_size::<N>(weight_shape)?;
    every_dimension(|i| {
        let (stride, dilation) = (options.stride[i], options.dilation[i]);
        if input_size[i] == 0 || kernel_size[i] == 0 || stride == 0 || dilation == 0 {
            return None;
        }
        let uncropped = (input_size[i] - 1) * stride
            + dilation * (kernel_size[i] - 1)
            + 1
            + options.padding_out[i];
        uncropped
            .checked_sub(2 * options.padding[i])
            .filter(|size| *size > 0)
    })
}

/// The spatial size of a convolution's kernel, the last `N` dimensions of its weight, or `None`
/// for a weight of another rank than `N + 2`.
fn kernel_size<const N: usize>(weight_shape: &Shape) -> Option<[usize; N]> {
    (weight_shape.rank() == N + 2).then(|| core::array::from_fn(|i| weight_shape[2 + i]))
}

/// The size of every one of `N` dimensions, or `None` if any has none.
fn every_dimension<const N: usize>(size: impl Fn(usize) -> Option<usize>) -> Option<[usize; N]> {
    let sizes: [Option<usize>; N] = core::array::from_fn(size);
    if sizes.iter().any(Option::is_none) {
        return None;
    }
    Some(sizes.map(|size| size.unwrap_or_default()))
}

/// Applies a [3D max pooling with indices](burn_backend::ops::ModuleOps::max_pool3d_with_indices).
///
/// Supports symmetric and asymmetric padding through [`MaxPoolOptions`].
/// Returned indices always refer to positions in the unpadded input.
///
/// # Panics
///
/// - If any dimension of `kernel_size` is 0.
/// - If any dimension of `stride` is 0.
/// - If any dimension of `dilation` is 0.
/// - If any dimension of `padding` exceeds half the effective kernel size, `(kernel_size - 1) * dilation + 1`.
pub fn max_pool3d_with_indices(
    x: Tensor<5>,
    options: MaxPoolOptions<3>,
) -> (Tensor<5>, Tensor<5, Int>) {
    let kernel_size = options.kernel_size;
    let stride = options.stride;
    let dilation = options.dilation;
    assert!(
        kernel_size.iter().all(|&k| k > 0),
        "max_pool3d_with_indices: kernel_size must be > 0, got {kernel_size:?}"
    );
    assert!(
        stride.iter().all(|&s| s > 0),
        "max_pool3d_with_indices: stride must be > 0, got {stride:?}"
    );
    assert!(
        dilation.iter().all(|&d| d > 0),
        "max_pool3d_with_indices: dilation must be > 0, got {dilation:?}"
    );
    let dims = x.dims();
    let [_, _, depth, height, width] = dims;
    let indices_dtype = x.device().get_or_init_settings().int_dtype;
    let (x, padding) = pad_max_pool_input(x, &options);
    for i in 0..3 {
        let effective_kernel = (kernel_size[i] - 1) * dilation[i] + 1;
        assert!(
            padding[i] <= effective_kernel / 2,
            "max_pool3d_with_indices: padding must be <= effective kernel size / 2, got padding={:?}, kernel_size={:?}, dilation={:?}",
            padding,
            kernel_size,
            dilation
        );
    }
    let output = Dispatch::max_pool3d_with_indices(
        x.primitive.into_float(),
        kernel_size,
        stride,
        padding,
        dilation,
        options.ceil_mode,
        indices_dtype,
    );
    let mut indices = Tensor::<5, Int>::new(BridgeTensor::int(output.indices));

    if options.is_asymmetric() {
        let [(front, _), (top, bottom), (left, right)] = options.padding;
        let width_padded = width + left + right;
        let height_padded = height + top + bottom;
        let spatial_slice_padded = height_padded * width_padded;
        let depth_indices = unpad_indices(
            indices.clone().div_scalar(spatial_slice_padded as i64),
            front,
            depth,
        );
        let rem = indices.remainder_scalar(spatial_slice_padded as i64);
        let rows = unpad_indices(rem.clone().div_scalar(width_padded as i64), top, height);
        let cols = unpad_indices(rem.remainder_scalar(width_padded as i64), left, width);
        indices = depth_indices
            .mul_scalar((height * width) as i64)
            .add(rows.mul_scalar(width as i64))
            .add(cols);
    }

    let output = Tensor::new(BridgeTensor::float(output.output));
    let MaxPoolOptions {
        stride,
        padding,
        ceil_mode,
        ..
    } = options;
    (
        drop_end_padding_windows(output, dims, stride, padding, ceil_mode),
        drop_end_padding_windows(indices, dims, stride, padding, ceil_mode),
    )
}
/// Applies a [2D adaptive avg pooling](burn_backend::ops::ModuleOps::adaptive_avg_pool2d).
pub fn adaptive_avg_pool2d(x: Tensor<4>, output_size: [usize; 2]) -> Tensor<4> {
    Tensor::new(BridgeTensor::float(Dispatch::adaptive_avg_pool2d(
        x.primitive.into_float(),
        output_size,
    )))
}

/// Applies a [3D adaptive avg pooling](burn_backend::ops::ModuleOps::adaptive_avg_pool3d).
pub fn adaptive_avg_pool3d(x: Tensor<5>, output_size: [usize; 3]) -> Tensor<5> {
    Tensor::new(BridgeTensor::float(Dispatch::adaptive_avg_pool3d(
        x.primitive.into_float(),
        output_size,
    )))
}

/// Applies a [1D adaptive avg pooling](burn_backend::ops::ModuleOps::adaptive_avg_pool1d).
pub fn adaptive_avg_pool1d(x: Tensor<3>, output_size: usize) -> Tensor<3> {
    Tensor::new(BridgeTensor::float(Dispatch::adaptive_avg_pool1d(
        x.primitive.into_float(),
        output_size,
    )))
}

/// Applies a [2D interpolation](burn_backend::ops::ModuleOps::interpolate).
///
/// The output spatial size is taken from `options.output_size`, or computed as
/// `floor(input_size * scale_factor)` from `options.scale_factor`.
/// Explicit scales also drive scale-dependent coordinate transforms. See
/// [`InterpolateOptions`] for backend support and scale restrictions.
///
/// # Panics
///
/// Panics unless exactly one of `output_size` or `scale_factor` is set, or if the
/// scaled size exceeds `usize::MAX`. Scale factors must be strictly positive.
/// Panics if the selected backend does not support the interpolation options.
///
/// # Example
///
/// ```rust,ignore
/// // Resize to a fixed size.
/// interpolate(x, InterpolateOptions::new(mode).with_output_size([224, 224]));
/// // Upsample by 2x.
/// interpolate(x, InterpolateOptions::new(mode).with_scale_factor([2.0, 2.0]));
/// ```
pub fn interpolate(x: Tensor<4>, options: InterpolateOptions) -> Tensor<4> {
    let [_, _, h, w] = x.dims();
    let output_size = interpolate_output_size([h, w], &options);
    Tensor::new(BridgeTensor::float(Dispatch::interpolate(
        x.primitive.into_float(),
        output_size,
        options,
    )))
}

/// The spatial size of the output [`interpolate`] returns for an input whose spatial size is
/// `input_size`.
///
/// # Panics
///
/// Under the same conditions as [`interpolate`].
pub fn interpolate_output_size(input_size: [usize; 2], options: &InterpolateOptions) -> [usize; 2] {
    match (options.output_size, options.scale_factor) {
        (Some(output_size), None) => output_size,
        (None, Some(scale_factor)) => core::array::from_fn(|i| {
            assert!(
                scale_factor[i] > 0.0,
                "Interpolate scale factor {} must be strictly positive (> 0.0)",
                scale_factor[i]
            );
            let size = input_size[i] as f64 * scale_factor[i] as f64;
            assert!(
                size <= usize::MAX as f64,
                "Interpolate scale factor {} is too large for input size {}",
                scale_factor[i],
                input_size[i]
            );
            size as usize
        }),
        (Some(_), Some(_)) => {
            panic!("Interpolate options must set only one of output_size or scale_factor")
        }
        (None, None) => panic!("Interpolate options must set output_size or scale_factor"),
    }
}

/// Resizes the spatial dimensions of a tensor shaped `[batch, channels, depth, height, width]`.
///
/// Supports `Nearest`, `NearestExact` and [`InterpolateMode::Bilinear`], which performs trilinear
/// interpolation in two 2D passes. Both passes preserve the input's floating dtype and support
/// input gradients. Quantized inputs are dequantized before resizing.
///
/// # Panics
///
/// Panics for [`InterpolateMode::Bicubic`] and [`InterpolateMode::Lanczos3`].
/// Panics unless exactly one of `output_size` or `scale_factor` is set. Input and output spatial
/// dimensions must be positive; scale factors must be finite and positive, and their resulting
/// sizes and intermediate/output element counts must fit in `usize`. Backend scale restrictions
/// also apply (see [`Interpolate3dOptions`]).
///
/// # Example
///
/// ```rust,ignore
/// let output = interpolate3d(
///     input,
///     Interpolate3dOptions::new(InterpolateMode::Nearest).with_output_size([16, 32, 32]),
/// );
/// ```
pub fn interpolate3d(x: Tensor<5>, options: Interpolate3dOptions) -> Tensor<5> {
    let [batch, channels, depth, height, width] = x.dims();
    let [depth_out, height_out, width_out] =
        interpolate3d_output_size([depth, height, width], &options);
    let output_shape = [batch, channels, depth_out, height_out, width_out];
    check!(TensorCheck::interpolate3d_shapes(x.dims(), output_shape));
    let x = x.dequantize();
    if batch == 0 || channels == 0 {
        return x.reshape(Shape::new(output_shape));
    }
    let mode = options.mode;
    let (spatial_options, depth_options) = match options.scale_factor {
        Some([depth_scale, height_scale, width_scale]) => (
            InterpolateOptions::new(mode).with_scale_factor([height_scale, width_scale]),
            InterpolateOptions::new(mode).with_scale_factor([1.0, depth_scale]),
        ),
        None => (
            InterpolateOptions::new(mode).with_output_size([height_out, width_out]),
            InterpolateOptions::new(mode).with_output_size([1, depth_out]),
        ),
    };
    let x = interpolate(
        x.reshape(Shape::new([batch, channels * depth, height, width])),
        spatial_options,
    );
    // Keep each depth line separate: an identity axis over flattened height/width would
    // read unrelated neighbours with zero weights, potentially propagating their NaNs.
    let x = x
        .reshape::<5, _>(Shape::new([batch, channels, depth, height_out, width_out]))
        .permute([0, 1, 3, 4, 2])
        .reshape(Shape::new([
            batch,
            channels * height_out * width_out,
            1,
            depth,
        ]));
    interpolate(x, depth_options)
        .reshape(Shape::new([
            batch, channels, height_out, width_out, depth_out,
        ]))
        .permute([0, 1, 4, 2, 3])
}

/// Resolves the output `[depth, height, width]` for [`interpolate3d`].
///
/// # Panics
///
/// Panics for [`InterpolateMode::Bicubic`] and [`InterpolateMode::Lanczos3`], or if the input
/// spatial dimensions or sizing options violate the requirements of [`interpolate3d`].
pub fn interpolate3d_output_size(
    input_size: [usize; 3],
    options: &Interpolate3dOptions,
) -> [usize; 3] {
    check!(TensorCheck::interpolate3d(input_size, options));
    match (options.output_size, options.scale_factor) {
        (Some(size), None) => size,
        (None, Some(scale)) => {
            core::array::from_fn(|i| (input_size[i] as f64 * f64::from(scale[i])) as usize)
        }
        _ => unreachable!(),
    }
}

/// Applies a linear transformation to the input tensor using the given weight and bias.
///
/// ```math
/// y = x @ weight + [bias]
/// ```
///
/// # Arguments:
///
/// - `input` is the input tensor, ``[..., d_input]``.
/// - `weight` is the weight tensor, ``[d_input, d_output]``.
/// - `bias` is the bias tensor (optional), ``[d_output]``.
///
/// # Returns:
///
/// The transformed tensor, ``[..., d_output]``.
///
/// # Compatibility
///
/// This function differs from PyTorch's ``torch.nn.functional.linear`` in that it does not
/// transpose the weight matrix. In PyTorch, the weight matrix is transposed before
/// multiplication:
///
/// ```math
/// y = x @ weight^T + [bias]
/// ```
pub fn linear<const D: usize>(
    input: Tensor<D>,
    weight: Tensor<2>,
    bias: Option<Tensor<1>>,
) -> Tensor<D> {
    check!(TensorCheck::linear(
        "linear",
        &input,
        &weight,
        bias.as_ref()
    ));

    if D == 1 {
        // Insert and remove an extra batch dimension for the batch matmul to work.
        let input = input.unsqueeze::<2>();
        let output = linear(input, weight, bias);
        return output.squeeze_dim(0);
    }

    // A quantized weight must stay quantized: `linear_impl` converts its
    // operands to float, which would dequantize (materialize) the whole weight
    // matrix on every forward. Route through the quantized matmul instead, which
    // streams the packed weight directly — but reuse the same batch-fold policy
    // the float `linear` applies, so a decode-shaped call folds its batches into
    // the rows for one `[rows, d_in] @ [d_in, d_out]` matmul rather than a
    // broadcast batched matmul that re-reads the packed weight per batch.
    if let DType::QFloat(_) = weight.dtype() {
        let dims = input.dims();
        let analysis = MatmulTransformAnalysis::from_shapes(&input.shape(), &weight.shape());

        let output = match MatmulTransformPolicy::default().action(&analysis) {
            MatmulTransformAction::MergeBatches { rows } => {
                let d_in = dims[D - 1];
                let d_out = weight.dims()[1];

                let folded = input.reshape([rows, d_in]).matmul(weight);

                let mut out_dims = dims;
                out_dims[D - 1] = d_out;
                folded.reshape(out_dims)
            }
            MatmulTransformAction::Keep => input.matmul(weight.unsqueeze::<D>()),
        };

        return match bias {
            Some(bias) => output + bias.unsqueeze(),
            None => output,
        };
    }

    Tensor::new(linear_impl(
        input.primitive,
        weight.primitive,
        bias.map(|b| b.primitive),
    ))
}

fn linear_impl(
    input: BridgeTensor,
    weight: BridgeTensor,
    bias: Option<BridgeTensor>,
) -> BridgeTensor {
    BridgeTensor::float(Dispatch::linear(
        input.into_float(),
        weight.into_float(),
        bias.map(|b| b.into_float()),
    ))
}

/// Computes scaled dot-product attention: softmax(QKᵗ * scale) · V,
/// where scale defaults to 1/sqrt(head_dim) (configurable via `options.scale`).
/// Optionally applies masking, additive bias, causal masking, sliding-window
/// masking, and softcap.
///
/// Scores are computed as `softcap(QKᵗ · scale)`, then masked (`mask`, causal and
/// sliding-window) to `-inf`, then `attn_bias` is added, then softmax is taken; see
/// [`ModuleOps::attention`](burn_backend::ops::ModuleOps::attention) for the full contract.
///
/// # Arguments
/// - `query`: Query tensor of shape `[batch_size, num_heads, seq_len_q, head_dim]`
/// - `key`: Key tensor of shape `[batch_size, num_kv_heads, seq_len_k, head_dim]`
/// - `value`: Value tensor of shape `[batch_size, num_kv_heads, seq_len_k, val_dim]`
///
///   `num_heads` must be a multiple of `num_kv_heads` (grouped-query attention). Query
///   head `h` attends with K/V head `h / (num_heads / num_kv_heads)`.
/// - `mask`: Optional boolean mask of shape `[batch_size, num_heads, seq_len_q, seq_len_k]`,
///   where `true` indicates positions to mask (i.e. set to -inf before softmax).
/// - `attn_bias`: Optional float tensor of shape `[batch_size, num_heads, seq_len_q, seq_len_k]`
///   added to the attention scores before softmax (e.g. ALiBi, relative position biases).
/// - `cache`: Optional key/value [cache](AttentionCache) that `key` and `value` hold, for an
///   inference engine that keeps them at a fixed capacity: each sequence then attends only its
///   first `lengths[b]` positions, read on the device, so a call at each step of a decode has the
///   same shapes. With `pages`, `key` and `value` are pools of pages. `seq_len_k` is the cache's
///   capacity, and the queries are its **last** attended positions (bottom-right), so a prompt
///   chunk scored against a partly filled cache sees what the whole prompt would.
/// - `options`: Additional attention options (custom scale, softcap, causal and
///   sliding-window masking). `sliding_window` must be at least one key when set. Over a cache,
///   the causal edge and the window sit at each query's own position, and `causal_alignment`
///   must be [`BottomRight`](crate::ops::CausalAlignment::BottomRight).
///
/// # Returns
/// A tensor of shape `[batch_size, num_heads, seq_len_q, val_dim]`
/// representing the attended context per head.
///
/// # Note
/// This implementation does not support dropout and is intended for inference or
/// use cases where dropout is not needed. No backend differentiates through an attention over a
/// cache natively: autodiff composes it from tensor operations.
pub fn attention(
    query: Tensor<4>,
    key: Tensor<4>,
    value: Tensor<4>,
    mask: Option<Tensor<4, Bool>>,
    attn_bias: Option<Tensor<4>>,
    cache: Option<AttentionCache>,
    options: AttentionModuleOptions,
) -> Tensor<4> {
    if cache.as_ref().is_none_or(|cache| cache.pages.is_none()) {
        burn_backend::ops::attention::AttentionShapes::new(
            &query.shape(),
            &key.shape(),
            &value.shape(),
        );
    }
    check!(TensorCheck::attention(
        "attention",
        &query,
        &key,
        &value,
        mask.as_ref(),
        attn_bias.as_ref(),
        options.sliding_window,
    ));
    if let Some(cache) = &cache {
        check!(TensorCheck::attention_cache(
            &query,
            &key,
            &value,
            cache.pages.as_ref(),
            &cache.lengths,
            &options,
        ));
    }
    Tensor::new(BridgeTensor::float(Dispatch::attention(
        query.primitive.into_float(),
        key.primitive.into_float(),
        value.primitive.into_float(),
        mask.map(|mask| mask.primitive.into()),
        attn_bias.map(|bias| bias.primitive.into_float()),
        cache.map(|cache| burn_backend::ops::AttentionCache {
            lengths: cache.lengths.primitive.into(),
            pages: cache.pages.map(|pages| pages.primitive.into()),
            depth: cache.depth,
        }),
        options,
    )))
}

/// The key/value cache an [attention] reads its keys and values from, held at a fixed capacity
/// so that its shapes stay the same as it fills.
#[derive(Clone, Debug)]
pub struct AttentionCache {
    /// `[batch_size]`, the positions each sequence attends: at most the capacity
    /// (`pages_per_sequence · page_size` when paged) and, for a causal or windowed call, at least
    /// `seq_len_q`. They are not checked, as reading them would wait on the device.
    pub lengths: Tensor<1, Int>,
    /// `[batch_size, pages_per_sequence]`: position `s` of sequence `b` is at position
    /// `s % page_size` of page `pages[b, s / page_size]`. With it, the key and the value are
    /// pools of pages, `[num_pages, num_kv_heads, page_size, head_dim]` and
    /// `[num_pages, num_kv_heads, page_size, val_dim]`; without it, they are
    /// `[batch_size, num_kv_heads, capacity, dim]`.
    pub pages: Option<Tensor<2, Int>>,
    /// How many positions the call attends, at least `lengths[b]` for every sequence, as its
    /// caller buckets it: what `lengths` holds, known on the host without waiting on the device,
    /// which a backend may choose its kernel by. Every call of one depth is the same launch.
    pub depth: usize,
}

impl AttentionCache {
    /// A contiguous cache, each sequence attending its first `lengths[b]` positions, `depth` at
    /// least the longest of them.
    pub fn new(lengths: Tensor<1, Int>, depth: usize) -> Self {
        Self {
            lengths,
            pages: None,
            depth,
        }
    }

    /// A paged cache: the key and the value are pools of pages, and `pages` lists each
    /// sequence's.
    pub fn paged(lengths: Tensor<1, Int>, pages: Tensor<2, Int>, depth: usize) -> Self {
        Self {
            lengths,
            pages: Some(pages),
            depth,
        }
    }
}

/// Exports attention fallback to test backend's attention against.
pub fn attention_fallback(
    query: Tensor<4>,
    key: Tensor<4>,
    value: Tensor<4>,
    mask: Option<Tensor<4, Bool>>,
    attn_bias: Option<Tensor<4>>,
    options: AttentionModuleOptions,
) -> Tensor<4> {
    check!(TensorCheck::attention(
        "attention_fallback",
        &query,
        &key,
        &value,
        mask.as_ref(),
        attn_bias.as_ref(),
        options.sliding_window,
    ));
    Tensor::new(BridgeTensor::float(
        burn_backend::ops::attention::attention_fallback::<Dispatch>(
            query.primitive.into_float(),
            key.primitive.into_float(),
            value.primitive.into_float(),
            mask.map(|mask| mask.primitive.into()),
            attn_bias.map(|bias| bias.primitive.into_float()),
            options,
        ),
    ))
}

/// Calculate the [2D convolution](burn_backend::ops::ModuleOps::conv2d) backward pass, returning the gradient for `weight`.
pub fn conv2d_weight_backward(
    x: Tensor<4>,
    weight: Tensor<4>,
    output_grad: Tensor<4>,
    options: ConvOptions<2>,
) -> Tensor<4> {
    Tensor::new(BridgeTensor::float(Dispatch::conv2d_weight_backward(
        x.primitive.into_float(),
        weight.primitive.into_float(),
        output_grad.primitive.into_float(),
        options,
    )))
}

/// Backward pass for the [avg pooling 2d](ModuleOps::avg_pool2d) operation.
#[allow(clippy::too_many_arguments)]
pub fn avg_pool2d_backward(
    x: Tensor<4>,
    grad: Tensor<4>,
    kernel_size: [usize; 2],
    stride: [usize; 2],
    padding: [usize; 2],
    dilation: [usize; 2],
    count_include_pad: bool,
    ceil_mode: bool,
) -> Tensor<4> {
    Tensor::new(BridgeTensor::float(Dispatch::avg_pool2d_backward(
        x.primitive.into_float(),
        grad.primitive.into_float(),
        kernel_size,
        stride,
        padding,
        dilation,
        count_include_pad,
        ceil_mode,
    )))
}

/// Backward pass for the [max pooling 2d](ModuleOps::max_pool2d_with_indices) operation.
#[allow(clippy::too_many_arguments)]
pub fn max_pool2d_with_indices_backward(
    x: Tensor<4>,
    kernel_size: [usize; 2],
    stride: [usize; 2],
    padding: [usize; 2],
    dilation: [usize; 2],
    ceil_mode: bool,
    output_grad: Tensor<4>,
    indices: Tensor<4, Int>,
) -> Tensor<4> {
    Tensor::new(BridgeTensor::float(
        Dispatch::max_pool2d_with_indices_backward(
            x.primitive.into_float(),
            kernel_size,
            stride,
            padding,
            dilation,
            ceil_mode,
            output_grad.primitive.into_float(),
            indices.primitive.into(),
        )
        .x_grad,
    ))
}

/// Backward pass for the [avg pooling 3d](ModuleOps::avg_pool3d) operation.
///
/// # Panics
///
/// - If any dimension of `kernel_size` is 0.
/// - If any dimension of `stride` is 0.
/// - If any dimension of `dilation` is 0.
/// - If any dimension of `padding` exceeds half the effective kernel size, `(kernel_size - 1) * dilation + 1`.
/// - If `grad` dimensions do not match the expected forward output shape.
#[allow(clippy::too_many_arguments)]
pub fn avg_pool3d_backward(
    x: Tensor<5>,
    grad: Tensor<5>,
    kernel_size: [usize; 3],
    stride: [usize; 3],
    padding: [usize; 3],
    dilation: [usize; 3],
    count_include_pad: bool,
    ceil_mode: bool,
) -> Tensor<5> {
    assert!(
        kernel_size.iter().all(|&k| k > 0),
        "avg_pool3d_backward: kernel_size must be > 0, got {kernel_size:?}"
    );
    assert!(
        stride.iter().all(|&s| s > 0),
        "avg_pool3d_backward: stride must be > 0, got {stride:?}"
    );
    assert!(
        dilation.iter().all(|&d| d > 0),
        "avg_pool3d_backward: dilation must be > 0, got {dilation:?}"
    );
    for i in 0..3 {
        let effective_kernel = (kernel_size[i] - 1) * dilation[i] + 1;
        assert!(
            padding[i] <= effective_kernel / 2,
            "avg_pool3d_backward: padding must be <= effective kernel size / 2, got padding={:?}, kernel_size={:?}, dilation={:?}",
            padding,
            kernel_size,
            dilation
        );
    }
    let [batch_size, channels, d_in, h_in, w_in] = x.dims();
    let expected_output_dims = [
        batch_size,
        channels,
        burn_backend::ops::conv::calculate_pool_output_size(
            kernel_size[0],
            stride[0],
            padding[0],
            dilation[0],
            d_in,
            ceil_mode,
        ),
        burn_backend::ops::conv::calculate_pool_output_size(
            kernel_size[1],
            stride[1],
            padding[1],
            dilation[1],
            h_in,
            ceil_mode,
        ),
        burn_backend::ops::conv::calculate_pool_output_size(
            kernel_size[2],
            stride[2],
            padding[2],
            dilation[2],
            w_in,
            ceil_mode,
        ),
    ];
    assert_eq!(
        grad.dims(),
        expected_output_dims,
        "grad shape {:?} must match expected forward output shape {:?}",
        grad.dims(),
        expected_output_dims
    );
    Tensor::new(BridgeTensor::float(Dispatch::avg_pool3d_backward(
        x.primitive.into_float(),
        grad.primitive.into_float(),
        kernel_size,
        stride,
        padding,
        dilation,
        count_include_pad,
        ceil_mode,
    )))
}

/// Backward pass for the [max pooling 3d](ModuleOps::max_pool3d_with_indices) operation.
///
/// # Panics
///
/// - If any dimension of `kernel_size` is 0.
/// - If any dimension of `stride` is 0.
/// - If any dimension of `dilation` is 0.
/// - If any dimension of `padding` exceeds half the effective kernel size, `(kernel_size - 1) * dilation + 1`.
/// - If `indices` and `output_grad` shapes do not match.
#[allow(clippy::too_many_arguments)]
pub fn max_pool3d_with_indices_backward(
    x: Tensor<5>,
    kernel_size: [usize; 3],
    stride: [usize; 3],
    padding: [usize; 3],
    dilation: [usize; 3],
    ceil_mode: bool,
    output_grad: Tensor<5>,
    indices: Tensor<5, Int>,
) -> Tensor<5> {
    assert!(
        kernel_size.iter().all(|&k| k > 0),
        "max_pool3d_with_indices_backward: kernel_size must be > 0, got {kernel_size:?}"
    );
    assert!(
        stride.iter().all(|&s| s > 0),
        "max_pool3d_with_indices_backward: stride must be > 0, got {stride:?}"
    );
    assert!(
        dilation.iter().all(|&d| d > 0),
        "max_pool3d_with_indices_backward: dilation must be > 0, got {dilation:?}"
    );
    for i in 0..3 {
        let effective_kernel = (kernel_size[i] - 1) * dilation[i] + 1;
        assert!(
            padding[i] <= effective_kernel / 2,
            "max_pool3d_with_indices_backward: padding must be <= effective kernel size / 2, got padding={:?}, kernel_size={:?}, dilation={:?}",
            padding,
            kernel_size,
            dilation
        );
    }
    assert_eq!(
        indices.dims(),
        output_grad.dims(),
        "max_pool3d_with_indices_backward: indices and output_grad must have the same dimensions, got {:?} and {:?}",
        indices.dims(),
        output_grad.dims()
    );
    Tensor::new(BridgeTensor::float(
        Dispatch::max_pool3d_with_indices_backward(
            x.primitive.into_float(),
            kernel_size,
            stride,
            padding,
            dilation,
            ceil_mode,
            output_grad.primitive.into_float(),
            indices.primitive.into(),
        )
        .x_grad,
    ))
}

/// Applies Layer Normalization over the last dimension of the input tensor.
///
/// Computes `(x - mean) / sqrt(var + epsilon) * gamma + beta`, where `mean` and
/// (biased) `var` are reduced over the last axis.
///
/// # Shapes
///
/// - input: `[..., any, d_model]`
/// - output: `[..., any, d_model]`
pub fn layer_norm<const D: usize>(
    input: Tensor<D>,
    gamma: Tensor<1>,
    beta: Option<Tensor<1>>,
    epsilon: f64,
) -> Tensor<D> {
    check!(TensorCheck::layer_norm(
        "layer_norm",
        &input,
        &gamma,
        beta.as_ref()
    ));
    Tensor::new(layer_norm_impl(
        input.primitive,
        gamma.primitive,
        beta.map(|b| b.primitive),
        epsilon,
    ))
}

fn layer_norm_impl(
    input: BridgeTensor,
    gamma: BridgeTensor,
    beta: Option<BridgeTensor>,
    epsilon: f64,
) -> BridgeTensor {
    BridgeTensor::float(Dispatch::layer_norm(
        input.into_float(),
        gamma.into_float(),
        beta.map(|b| b.into_float()),
        epsilon,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Device;
    use crate::ops::InterpolateMode;

    fn options() -> InterpolateOptions {
        InterpolateOptions::new(InterpolateMode::Nearest)
    }

    #[test]
    fn interpolate3d_output_size_and_builders() {
        let options = Interpolate3dOptions::new(InterpolateMode::Nearest)
            .with_output_size([9, 8, 7])
            .with_scale_factor([0.5, 1.5, 2.0]);
        assert_eq!(interpolate3d_output_size([5, 3, 2], &options), [2, 4, 4]);
        let options = options.with_output_size([3, 4, 5]);
        assert_eq!(interpolate3d_output_size([5, 3, 2], &options), [3, 4, 5]);
    }

    #[test]
    #[should_panic(expected = "Unsupported 3D interpolation mode Bicubic")]
    fn interpolate3d_rejects_bicubic() {
        let options = Interpolate3dOptions::new(InterpolateMode::Bicubic {
            coordinate_transform: CoordinateTransformMode::HalfPixel,
            a: -0.75,
        })
        .with_output_size([3, 4, 5]);
        interpolate3d_output_size([2, 3, 4], &options);
    }

    #[test]
    #[should_panic(expected = "Exactly one of output_size or scale_factor")]
    fn interpolate3d_requires_sizing() {
        interpolate3d_output_size(
            [2, 3, 4],
            &Interpolate3dOptions::new(InterpolateMode::Nearest),
        );
    }

    #[test]
    #[should_panic(expected = "Exactly one of output_size or scale_factor")]
    fn interpolate3d_rejects_conflicting_sizing() {
        let mut options =
            Interpolate3dOptions::new(InterpolateMode::Nearest).with_output_size([2, 3, 4]);
        options.scale_factor = Some([1.0; 3]);
        interpolate3d_output_size([2, 3, 4], &options);
    }

    #[test]
    #[should_panic(expected = "Input spatial dimensions must be positive")]
    fn interpolate3d_rejects_empty_spatial_input() {
        let options =
            Interpolate3dOptions::new(InterpolateMode::Nearest).with_output_size([2, 3, 4]);
        interpolate3d_output_size([2, 0, 4], &options);
    }

    #[test]
    #[should_panic(expected = "Output spatial dimensions must be positive")]
    fn interpolate3d_rejects_empty_spatial_output() {
        let options =
            Interpolate3dOptions::new(InterpolateMode::Nearest).with_output_size([2, 3, 0]);
        interpolate3d_output_size([2, 3, 4], &options);
    }

    #[test]
    #[should_panic(expected = "Scale factors must be finite and strictly positive")]
    fn interpolate3d_rejects_nan_scale() {
        let options = Interpolate3dOptions::new(InterpolateMode::Nearest).with_scale_factor([
            1.0,
            f32::NAN,
            1.0,
        ]);
        interpolate3d_output_size([2, 3, 4], &options);
    }

    #[test]
    #[should_panic(expected = "Scale factors must be finite and strictly positive")]
    fn interpolate3d_rejects_nonpositive_scale() {
        let options =
            Interpolate3dOptions::new(InterpolateMode::Nearest).with_scale_factor([0.0, 1.0, 1.0]);
        interpolate3d_output_size([2, 3, 4], &options);
    }

    #[test]
    #[should_panic(expected = "Scaled spatial dimensions must be positive and fit in usize")]
    fn interpolate3d_rejects_scale_rounding_to_zero() {
        let options =
            Interpolate3dOptions::new(InterpolateMode::Nearest).with_scale_factor([1.0, 0.25, 1.0]);
        interpolate3d_output_size([2, 3, 4], &options);
    }

    #[test]
    #[cfg(target_pointer_width = "32")]
    fn interpolate3d_accepts_max_scaled_size() {
        let options = Interpolate3dOptions::new(InterpolateMode::Nearest)
            .with_scale_factor([65_537.0, 1.0, 1.0]);
        assert_eq!(
            interpolate3d_output_size([65_535, 1, 1], &options),
            [usize::MAX, 1, 1]
        );
    }

    #[test]
    #[should_panic(expected = "Scaled spatial dimensions must be positive and fit in usize")]
    fn interpolate3d_rejects_size_overflow() {
        let options =
            Interpolate3dOptions::new(InterpolateMode::Nearest).with_scale_factor([1.0, 2.0, 1.0]);
        interpolate3d_output_size([2, usize::MAX / 2 + 1, 4], &options);
    }

    #[test]
    #[should_panic(expected = "Intermediate and output element counts must fit in usize")]
    fn interpolate3d_rejects_output_element_count_overflow() {
        let input = Tensor::<5>::ones([1, 1, 2, 1, 1], &Default::default());
        interpolate3d(
            input,
            Interpolate3dOptions::new(InterpolateMode::Nearest).with_output_size([
                usize::MAX,
                2,
                1,
            ]),
        );
    }

    #[test]
    #[should_panic(expected = "Intermediate and output element counts must fit in usize")]
    fn interpolate3d_rejects_intermediate_element_count_overflow() {
        let input = Tensor::<5>::ones([1, 1, 2, 1, 1], &Default::default());
        interpolate3d(
            input,
            Interpolate3dOptions::new(InterpolateMode::Nearest).with_output_size([
                1,
                usize::MAX,
                1,
            ]),
        );
    }

    /// The size the pooling functions return, or `None` where they panic.
    #[cfg(feature = "std")]
    fn pooled(pool: impl FnOnce() -> Tensor<3> + std::panic::UnwindSafe) -> Option<usize> {
        std::panic::catch_unwind(pool)
            .ok()
            .map(|output| output.dims()[2])
    }

    /// Wherever a pool runs, symmetric or asymmetric, padded within half its kernel or beyond
    /// it, in both rounding modes, its output is sized as the pooling functions size it,
    /// including the ceil-mode window dropped from the end padding. Sizing never panics.
    #[cfg(feature = "std")]
    #[test]
    fn pool_output_size_is_the_size_pooling_returns() {
        let device = Default::default();
        for size_in in 1..7 {
            let x = Tensor::<3>::ones([1, 1, size_in], &device);
            for (kernel_size, stride, dilation) in [(1, 1, 1), (2, 2, 1), (3, 2, 1), (2, 3, 2)] {
                for (begin, end, ceil_mode) in (0..=kernel_size + 1)
                    .flat_map(|begin| (0..=kernel_size + 1).map(move |end| (begin, end)))
                    .flat_map(|(begin, end)| [(begin, end, false), (begin, end, true)])
                {
                    let max = MaxPoolOptions::new([kernel_size])
                        .with_stride([stride])
                        .with_dilation([dilation])
                        .with_padding_pairs([(begin, end)])
                        .with_ceil_mode(ceil_mode);
                    let sized = max_pool_output_size([size_in], &max);
                    let (input, options) = (x.clone(), max.clone());
                    if let Some(size) = pooled(move || max_pool1d(input, options)) {
                        assert_eq!(sized, Some([size]), "{max:?} over {size_in}");
                    }
                    let avg = AvgPoolOptions::new([kernel_size])
                        .with_stride([stride])
                        .with_dilation([dilation])
                        .with_padding_pairs([(begin, end)])
                        .with_ceil_mode(ceil_mode);
                    let sized = avg_pool_output_size([size_in], &avg);
                    let (input, options) = (x.clone(), avg.clone());
                    if let Some(size) = pooled(move || avg_pool1d(input, options)) {
                        assert_eq!(sized, Some([size]), "{avg:?} over {size_in}");
                    }
                }
            }
        }
    }

    /// Asymmetric padding and dilation size a convolution's output, and its transpose's, as
    /// the convolution functions do; an input they cannot size is `None` rather than a wrapped
    /// size.
    #[test]
    fn conv_output_size_is_the_size_convolution_returns() {
        let device = Default::default();
        let x = Tensor::<4>::ones([1, 2, 7, 6], &device);
        let weight = Tensor::<4>::ones([2, 2, 3, 2], &device);
        let weight_shape = weight.shape();
        let options = ConvOptions::new_with_padding([2, 1], [(1, 0), (0, 2)], [1, 2], 1);
        assert_eq!(
            conv_output_size([7, 6], &weight_shape, &options).map(|size| size.to_vec()),
            Some(conv2d(x.clone(), weight.clone(), None, options.clone()).dims()[2..].to_vec())
        );
        assert_eq!(conv_output_size([1, 6], &weight_shape, &options), None);

        let options = ConvTransposeOptions::new([2, 3], [1, 0], [1, 2], [1, 2], 1);
        assert_eq!(
            conv_transpose_output_size([7, 6], &weight_shape, &options).map(|size| size.to_vec()),
            Some(conv_transpose2d(x, weight, None, options.clone()).dims()[2..].to_vec())
        );
        assert_eq!(
            conv_transpose_output_size([0, 6], &weight_shape, &options),
            None
        );
    }

    #[test]
    fn interpolate_output_size_from_output_size() {
        let size = interpolate_output_size([4, 4], &options().with_output_size([2, 3]));
        assert_eq!(size, [2, 3]);
    }

    #[test]
    fn interpolate_output_size_from_scale_factor_floors() {
        let size = interpolate_output_size([4, 5], &options().with_scale_factor([2.0, 1.5]));
        assert_eq!(size, [8, 7]);
    }

    #[test]
    fn interpolate_options_last_sizing_builder_wins() {
        let size = interpolate_output_size(
            [4, 4],
            &options()
                .with_output_size([2, 2])
                .with_scale_factor([2.0, 2.0]),
        );
        assert_eq!(size, [8, 8]);

        let size = interpolate_output_size(
            [4, 4],
            &options()
                .with_scale_factor([2.0, 2.0])
                .with_output_size([2, 2]),
        );
        assert_eq!(size, [2, 2]);
    }

    #[test]
    #[should_panic(expected = "must set output_size or scale_factor")]
    fn interpolate_output_size_requires_size() {
        interpolate_output_size([4, 4], &options());
    }

    #[test]
    #[should_panic(expected = "only one of output_size or scale_factor")]
    fn interpolate_output_size_rejects_both() {
        let mut options = options().with_output_size([2, 2]);
        options.scale_factor = Some([2.0, 2.0]);
        interpolate_output_size([4, 4], &options);
    }

    #[test]
    #[should_panic(expected = "too large")]
    fn interpolate_output_size_rejects_overflow() {
        interpolate_output_size(
            [4, usize::MAX - 1],
            &options().with_scale_factor([1.0, 2.0]),
        );
    }

    #[test]
    #[should_panic(expected = "strictly positive")]
    fn interpolate_output_size_rejects_non_positive_scale_factor() {
        interpolate_output_size([4, 4], &options().with_scale_factor([0.0, 2.0]));
    }

    #[test]
    #[should_panic(expected = "kernel_size must be > 0")]
    fn test_max_pool3d_kernel_size_zero_panics() {
        let tensor = Tensor::<5>::zeros([1, 1, 4, 4, 4], &Default::default());
        let options = MaxPoolOptions {
            kernel_size: [0, 2, 2],
            stride: [1, 1, 1],
            padding: [(0, 0); 3],
            dilation: [1, 1, 1],
            ceil_mode: false,
        };
        max_pool3d(tensor, options);
    }

    #[test]
    #[should_panic(expected = "stride must be > 0")]
    fn test_max_pool3d_stride_zero_panics() {
        let tensor = Tensor::<5>::zeros([1, 1, 4, 4, 4], &Default::default());
        let options = MaxPoolOptions {
            kernel_size: [2, 2, 2],
            stride: [0, 1, 1],
            padding: [(0, 0); 3],
            dilation: [1, 1, 1],
            ceil_mode: false,
        };
        max_pool3d(tensor, options);
    }

    #[test]
    #[should_panic(expected = "dilation must be > 0")]
    fn test_max_pool3d_dilation_zero_panics() {
        let tensor = Tensor::<5>::zeros([1, 1, 4, 4, 4], &Default::default());
        let options = MaxPoolOptions {
            kernel_size: [2, 2, 2],
            stride: [1, 1, 1],
            padding: [(0, 0); 3],
            dilation: [0, 1, 1],
            ceil_mode: false,
        };
        max_pool3d(tensor, options);
    }

    #[test]
    #[should_panic(expected = "max_pool3d: padding must be <= effective kernel size / 2")]
    fn test_max_pool3d_padding_greater_than_half_effective_kernel_panics() {
        let tensor = Tensor::<5>::zeros([1, 1, 4, 4, 4], &Default::default());
        let options = MaxPoolOptions::new([3, 1, 1])
            .with_dilation([2, 1, 1])
            .with_padding([3, 0, 0]);
        max_pool3d(tensor, options);
    }

    #[test]
    #[should_panic(expected = "avg_pool3d: dilation must be > 0")]
    fn test_avg_pool3d_dilation_zero_panics() {
        let tensor = Tensor::<5>::zeros([1, 1, 4, 4, 4], &Default::default());
        let mut options = AvgPoolOptions::new([2, 2, 2]);
        options.dilation = [0, 1, 1];
        avg_pool3d(tensor, options);
    }

    #[test]
    #[should_panic(expected = "avg_pool3d: padding must be <= effective kernel size / 2")]
    fn test_avg_pool3d_padding_greater_than_half_effective_kernel_panics() {
        let tensor = Tensor::<5>::zeros([1, 1, 4, 4, 4], &Default::default());
        let options = AvgPoolOptions::new([3, 1, 1])
            .with_dilation([2, 1, 1])
            .with_padding([3, 0, 0]);
        avg_pool3d(tensor, options);
    }

    #[test]
    #[should_panic(expected = "grad shape")]
    fn test_avg_pool3d_backward_grad_shape_mismatch_panics() {
        let tensor = Tensor::<5>::zeros([1, 1, 4, 4, 4], &Default::default());
        let grad = Tensor::<5>::zeros([1, 1, 2, 2, 2], &Default::default());
        avg_pool3d_backward(
            tensor,
            grad,
            [2, 2, 2],
            [1, 1, 1],
            [0, 0, 0],
            [1, 1, 1],
            true,
            false,
        );
    }

    #[test]
    #[should_panic(expected = "do not have the same dtype")]
    fn test_conv2d_dtype_mismatch_panics() {
        let device = Default::default();
        let x = Tensor::<4>::ones([1, 2, 7, 6], &device).cast(crate::FloatDType::BF16);
        let weight = Tensor::<4>::ones([2, 2, 3, 2], &device).cast(crate::FloatDType::F32);
        let options = ConvOptions::new([1, 1], [0, 0], [1, 1], 1);
        conv2d(x, weight, None, options);
    }

    #[test]
    #[should_panic(expected = "do not have the same dtype")]
    fn test_conv2d_bias_dtype_mismatch_panics() {
        let device = Default::default();
        let x = Tensor::<4>::ones([1, 2, 7, 6], &device).cast(crate::FloatDType::BF16);
        let weight = Tensor::<4>::ones([2, 2, 3, 2], &device).cast(crate::FloatDType::BF16);
        let bias = Tensor::<1>::ones([2], &device).cast(crate::FloatDType::F32);
        let options = ConvOptions::new([1, 1], [0, 0], [1, 1], 1);
        conv2d(x, weight, Some(bias), options);
    }

    #[test]
    #[should_panic(expected = "do not have the same dtype")]
    fn test_conv_transpose2d_dtype_mismatch_panics() {
        let device = Default::default();
        let x = Tensor::<4>::ones([1, 2, 7, 6], &device).cast(crate::FloatDType::BF16);
        let weight = Tensor::<4>::ones([2, 2, 3, 2], &device).cast(crate::FloatDType::F32);
        let options = ConvTransposeOptions::new([1, 1], [0, 0], [0, 0], [1, 1], 1);
        conv_transpose2d(x, weight, None, options);
    }

    #[test]
    #[should_panic(expected = "do not have the same dtype")]
    fn test_linear_dtype_mismatch_panics() {
        let device = Default::default();
        let input = Tensor::<2>::ones([2, 4], &device).cast(crate::FloatDType::BF16);
        let weight = Tensor::<2>::ones([4, 8], &device).cast(crate::FloatDType::F32);
        linear(input, weight, None);
    }

    #[test]
    #[should_panic(expected = "do not have the same dtype")]
    fn test_linear_bias_dtype_mismatch_panics() {
        let device = Default::default();
        let input = Tensor::<2>::ones([2, 4], &device).cast(crate::FloatDType::BF16);
        let weight = Tensor::<2>::ones([4, 8], &device).cast(crate::FloatDType::BF16);
        let bias = Tensor::<1>::ones([8], &device).cast(crate::FloatDType::F32);
        linear(input, weight, Some(bias));
    }

    #[test]
    #[should_panic(expected = "do not have the same dtype")]
    fn test_layer_norm_dtype_mismatch_panics() {
        let device = Default::default();
        let input = Tensor::<2>::ones([2, 4], &device).cast(crate::FloatDType::BF16);
        let gamma = Tensor::<1>::ones([4], &device).cast(crate::FloatDType::F32);
        layer_norm(input, gamma, None, 1e-5);
    }

    #[test]
    #[should_panic(expected = "do not have the same dtype")]
    fn test_batch_norm_dtype_mismatch_panics() {
        let device = Default::default();
        let input = Tensor::<4>::ones([2, 3, 4, 4], &device).cast(crate::FloatDType::BF16);
        let gamma = Tensor::<1>::ones([3], &device).cast(crate::FloatDType::F32);
        let beta = Tensor::<1>::ones([3], &device).cast(crate::FloatDType::BF16);
        let mean = Tensor::<1>::ones([3], &device).cast(crate::FloatDType::BF16);
        let var = Tensor::<1>::ones([3], &device).cast(crate::FloatDType::BF16);
        batch_norm(input, gamma, beta, mean, var, 1e-5);
    }

    #[test]
    #[should_panic(expected = "do not have the same dtype")]
    fn test_attention_dtype_mismatch_panics() {
        let device = Default::default();
        let query = Tensor::<4>::ones([2, 4, 8, 16], &device).cast(crate::FloatDType::BF16);
        let key = Tensor::<4>::ones([2, 4, 8, 16], &device).cast(crate::FloatDType::F32);
        let value = Tensor::<4>::ones([2, 4, 8, 16], &device).cast(crate::FloatDType::BF16);
        let options = AttentionModuleOptions::default();
        attention(query, key, value, None, None, None, options);
    }

    #[test]
    #[should_panic(expected = "sliding window must span at least one key")]
    fn test_attention_zero_sliding_window_panics() {
        let device = Default::default();
        let query = Tensor::<4>::ones([1, 1, 2, 4], &device);
        let key = Tensor::<4>::ones([1, 1, 2, 4], &device);
        let value = Tensor::<4>::ones([1, 1, 2, 4], &device);
        let options = AttentionModuleOptions {
            sliding_window: Some(0),
            ..Default::default()
        };
        attention(query, key, value, None, None, None, options);
    }

    #[test]
    #[should_panic(expected = "do not have the same dtype")]
    fn test_conv1d_dtype_mismatch_panics() {
        let device = Default::default();
        let x = Tensor::<3>::ones([1, 2, 7], &device).cast(crate::FloatDType::BF16);
        let weight = Tensor::<3>::ones([2, 2, 3], &device).cast(crate::FloatDType::F32);
        let options = ConvOptions::new([1], [0], [1], 1);
        conv1d(x, weight, None, options);
    }

    #[test]
    #[should_panic(expected = "do not have the same dtype")]
    fn test_conv3d_dtype_mismatch_panics() {
        let device = Default::default();
        let x = Tensor::<5>::ones([1, 2, 4, 4, 4], &device).cast(crate::FloatDType::BF16);
        let weight = Tensor::<5>::ones([2, 2, 2, 2, 2], &device).cast(crate::FloatDType::F32);
        let options = ConvOptions::new([1, 1, 1], [0, 0, 0], [1, 1, 1], 1);
        conv3d(x, weight, None, options);
    }

    #[test]
    #[should_panic(expected = "do not have the same dtype")]
    fn test_conv_transpose2d_bias_dtype_mismatch_panics() {
        let device = Default::default();
        let x = Tensor::<4>::ones([1, 2, 7, 6], &device).cast(crate::FloatDType::BF16);
        let weight = Tensor::<4>::ones([2, 2, 3, 2], &device).cast(crate::FloatDType::BF16);
        let bias = Tensor::<1>::ones([2], &device).cast(crate::FloatDType::F32);
        let options = ConvTransposeOptions::new([1, 1], [0, 0], [0, 0], [1, 1], 1);
        conv_transpose2d(x, weight, Some(bias), options);
    }

    #[test]
    #[should_panic(expected = "do not have the same dtype")]
    fn test_layer_norm_beta_dtype_mismatch_panics() {
        let device = Default::default();
        let input = Tensor::<2>::ones([2, 4], &device).cast(crate::FloatDType::BF16);
        let gamma = Tensor::<1>::ones([4], &device).cast(crate::FloatDType::BF16);
        let beta = Tensor::<1>::ones([4], &device).cast(crate::FloatDType::F32);
        layer_norm(input, gamma, Some(beta), 1e-5);
    }

    #[test]
    #[should_panic(expected = "do not have the same dtype")]
    fn test_batch_norm_train_dtype_mismatch_panics() {
        let device = Default::default();
        let input = Tensor::<4>::ones([2, 3, 4, 4], &device).cast(crate::FloatDType::BF16);
        let gamma = Tensor::<1>::ones([3], &device).cast(crate::FloatDType::F32);
        let beta = Tensor::<1>::ones([3], &device).cast(crate::FloatDType::BF16);
        batch_norm_train(input, gamma, beta, 1e-5);
    }

    #[test]
    #[should_panic(expected = "do not have the same dtype")]
    fn test_attention_attn_bias_dtype_mismatch_panics() {
        let device = Default::default();
        let query = Tensor::<4>::ones([2, 4, 8, 16], &device).cast(crate::FloatDType::BF16);
        let key = Tensor::<4>::ones([2, 4, 8, 16], &device).cast(crate::FloatDType::BF16);
        let value = Tensor::<4>::ones([2, 4, 8, 16], &device).cast(crate::FloatDType::BF16);
        let attn_bias = Tensor::<4>::ones([2, 4, 8, 8], &device).cast(crate::FloatDType::F32);
        let options = AttentionModuleOptions::default();
        attention(query, key, value, None, Some(attn_bias), None, options);
    }

    #[test]
    #[should_panic(expected = "do not have the same dtype")]
    fn test_deform_conv2d_offset_dtype_mismatch_panics() {
        let device = Default::default();
        let x = Tensor::<4>::ones([1, 2, 4, 4], &device).cast(crate::FloatDType::BF16);
        let offset = Tensor::<4>::ones([1, 18, 2, 2], &device).cast(crate::FloatDType::F32);
        let weight = Tensor::<4>::ones([2, 2, 3, 3], &device).cast(crate::FloatDType::BF16);
        let options = DeformConvOptions::new([1, 1], [0, 0], [1, 1], 1, 1);
        deform_conv2d(x, offset, weight, None, None, options);
    }

    #[test]
    #[should_panic(expected = "do not have the same dtype")]
    fn test_deform_conv2d_mask_dtype_mismatch_panics() {
        let device = Default::default();
        let x = Tensor::<4>::ones([1, 2, 4, 4], &device).cast(crate::FloatDType::BF16);
        let offset = Tensor::<4>::ones([1, 18, 2, 2], &device).cast(crate::FloatDType::BF16);
        let weight = Tensor::<4>::ones([2, 2, 3, 3], &device).cast(crate::FloatDType::BF16);
        let mask = Tensor::<4>::ones([1, 9, 2, 2], &device).cast(crate::FloatDType::F32);
        let options = DeformConvOptions::new([1, 1], [0, 0], [1, 1], 1, 1);
        deform_conv2d(x, offset, weight, Some(mask), None, options);
    }

    #[test]
    #[should_panic(expected = "do not have the same dtype")]
    fn test_conv2d_quantized_weight_dtype_mismatch_panics() {
        let device = Device::default();
        let input = Tensor::<4>::ones([1, 1, 1, 1], &device).cast(crate::FloatDType::BF16);
        let weight = Tensor::<4>::ones([1, 1, 1, 1], &device)
            .quantize_dynamic(&device.settings().quantization.scheme);
        let options = ConvOptions::new([1, 1], [0, 0], [1, 1], 1);
        conv2d(input, weight, None, options);
    }

    #[test]
    #[should_panic(expected = "do not have the same dtype")]
    fn test_linear_quantized_input_dtype_mismatch_panics() {
        let device = Device::default();
        let input = Tensor::<2>::ones([1, 1], &device)
            .quantize_dynamic(&device.settings().quantization.scheme);
        let weight = Tensor::<2>::ones([1, 1], &device).cast(crate::FloatDType::BF16);
        linear(input, weight, None);
    }

    #[test]
    fn test_conv2d_quantized_weight_matching_dtype() {
        let device = Device::default();
        let input = Tensor::<4>::from_floats([[[[1.0, 3.0]]]], &device);
        let weight = Tensor::<4>::from_floats([[[[2.0]]]], &device)
            .quantize_dynamic(&device.settings().quantization.scheme);
        let options = ConvOptions::new([1, 1], [0, 0], [1, 1], 1);
        let output = conv2d(input, weight, None, options);
        output.into_data().assert_approx_eq::<f32>(
            &crate::TensorData::from([[[[2.0f32, 6.0]]]]),
            crate::Tolerance::relative(0.01),
        );
    }

    #[test]
    fn test_linear_quantized_weight_and_bias_with_bf16_input() {
        let device = Device::default();
        let scheme = device.settings().quantization.scheme;
        let input = Tensor::<2>::from_floats([[1.0, 2.0]], &device).cast(crate::FloatDType::BF16);
        let weight = Tensor::<2>::from_floats([[2.0], [3.0]], &device).quantize_dynamic(&scheme);
        let bias = Tensor::<1>::from_floats([1.0], &device).quantize_dynamic(&scheme);
        let output = linear(input, weight, Some(bias));
        assert_eq!(output.dtype(), DType::BF16);
        output.into_data().assert_approx_eq::<f32>(
            &crate::TensorData::from([[9.0f32]]),
            crate::Tolerance::relative(0.01),
        );
    }
}
