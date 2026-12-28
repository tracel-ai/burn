use crate::tensor::CubeTensor;
use burn_backend::cubecl::dtype_to_storage_type;
use burn_backend::ops::ConvOptions;
use cubek::convolution::{
    ConvolutionArgs, DirectTensors, components::ConvSetupError, launch_direct,
};

/// Perform a convolution using the direct convolution algorithm, writing into `out`.
///
/// * `input` - The input feature map, its channels contiguous
/// * `weight` - The weights (filter) applied to each kernel, its channels contiguous
/// * `bias` - The bias added to each channel
/// * `options` - The options to use for the convolution
/// * `out` - The output of the convolution's shape, or a leading sub-extent of it, written through
///   its strides, so a swapped or strided view of a larger tensor is served; it need not be dense
pub fn conv_direct<const N: usize>(
    input: CubeTensor,
    weight: CubeTensor,
    bias: Option<CubeTensor>,
    options: ConvOptions<N>,
    out: CubeTensor,
) -> Result<(), ConvSetupError> {
    let out_dtype = input.dtype;

    let padding = options.padding_begin();
    let args = ConvolutionArgs::<N> {
        stride: options.stride,
        padding: core::array::from_fn(|i| padding[i]),
        dilation: options.dilation,
    };

    let client = input.client.clone();
    let dtype = dtype_to_storage_type(out_dtype);

    let tensors = DirectTensors {
        input: input.binding(),
        weight: weight.binding(),
        bias: bias.map(|bias| bias.binding()),
        out: out.binding(),
    };

    launch_direct::<N>(&client, tensors, args, options.groups, dtype)?;

    Ok(())
}
