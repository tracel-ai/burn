use crate::{CubeDevice, ops::numeric::empty_device_dtype, tensor::CubeTensor};
use burn_backend::RandomKey;
use burn_backend::cubecl::dtype_to_storage_type;
use burn_backend::{DType, Shape};

/// Pseudo-random generator with uniform distribution
pub fn random_normal(
    shape: Shape,
    device: &CubeDevice,
    mean: f32,
    std: f32,
    dtype: DType,
    key: RandomKey,
) -> CubeTensor {
    let client = device.client();
    let output = empty_device_dtype(client, device.clone(), shape, dtype);

    fill_normal(&output, mean, std, key);
    output
}

pub(crate) fn fill_normal(output: &CubeTensor, mean: f32, std: f32, key: RandomKey) {
    cubek::random::random_normal(
        &output.client,
        mean,
        std,
        output.clone().binding(),
        dtype_to_storage_type(output.dtype),
        key.seed(),
    )
    .unwrap_or_else(|why| panic!("no random kernel serves this output: {why}"));
}
