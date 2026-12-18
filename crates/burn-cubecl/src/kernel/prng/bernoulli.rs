use crate::{CubeDevice, ops::numeric::empty_device_dtype, tensor::CubeTensor};
use burn_backend::RandomKey;
use burn_backend::cubecl::dtype_to_storage_type;
use burn_backend::{DType, Shape};

/// Pseudo-random generator with bernoulli distribution
pub fn random_bernoulli(
    shape: Shape,
    device: &CubeDevice,
    probability: f32,
    dtype: DType,
    key: RandomKey,
) -> CubeTensor {
    let client = device.client();
    let output = empty_device_dtype(client, device.clone(), shape, dtype);

    fill_bernoulli(&output, probability, key);
    output
}

pub(crate) fn fill_bernoulli(output: &CubeTensor, probability: f32, key: RandomKey) {
    cubek::random::random_bernoulli(
        &output.client,
        probability,
        output.clone().binding(),
        dtype_to_storage_type(output.dtype),
        key.seed(),
    )
    .unwrap_or_else(|why| panic!("no random kernel serves this output: {why}"));
}
