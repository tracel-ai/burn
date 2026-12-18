use crate::{CubeDevice, ops::numeric::empty_device_dtype, tensor::CubeTensor};
use burn_backend::RandomKey;
use burn_backend::cubecl::dtype_to_storage_type;
use burn_backend::{DType, Shape, TensorMetadata};

/// Pseudo-random generator with uniform distribution
pub fn random_uniform(
    shape: Shape,
    device: &CubeDevice,
    lower_bound: f32,
    upper_bound: f32,
    dtype: DType,
    key: RandomKey,
) -> CubeTensor {
    let client = device.client();
    let output = empty_device_dtype(client, device.clone(), shape, dtype);

    fill_uniform(&output, lower_bound, upper_bound, key);
    output
}

pub(crate) fn fill_uniform(
    output: &CubeTensor,
    lower_bound: f32,
    upper_bound: f32,
    key: RandomKey,
) {
    cubek::random::random_uniform(
        &output.client,
        lower_bound,
        upper_bound,
        output.clone().binding(),
        dtype_to_storage_type(output.dtype),
        key.seed(),
    )
    .unwrap_or_else(|why| panic!("no random kernel serves this output: {why}"));
}

/// Pseudo-random generator for uniform distribution, based on
/// another tensor.
pub fn random_like_uniform(
    tensor: &CubeTensor,
    lower_bound: f32,
    upper_bound: f32,
    dtype: DType,
    key: RandomKey,
) -> CubeTensor {
    random_uniform(
        tensor.shape(),
        &tensor.device,
        lower_bound,
        upper_bound,
        dtype,
        key,
    )
}
