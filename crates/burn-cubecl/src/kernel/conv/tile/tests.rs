//! The tile convolutions on a device, against the direct kernels.

use super::{
    conv_tile, dgrad_tile, elems, features_support_elements, reading, wgrad_tile, windows,
};
use crate::{
    CubeDevice,
    kernel::conv::{backward_data::dgrad_direct, backward_weight::wgrad_direct, conv_direct},
    ops::{from_data, numeric::empty_device_contiguous_dtype},
    tensor::CubeTensor,
    tune::check_equivalent,
};
use burn_backend::{DType, TensorData, ops::ConvOptions};
use burn_std::Shape;
use cubek::{
    convolution::{components::ConvSetupError, kernels::tiled::CubeStagedConvCandidate},
    std::Hardware,
};

const IMAGE: [usize; 4] = [2, 13, 11, 16];
const WEIGHT: [usize; 4] = [16, 4, 4, 16];

/// Paddings that differ at the two ends and keep a 4x4 kernel's output at its input's extent.
fn options() -> ConvOptions<2> {
    ConvOptions::new_with_padding([1; 2], [(1, 2), (2, 1)], [1; 2], 1)
}

/// Quarters, which every element holds exactly, tf32 included.
fn operand(shape: [usize; 4], dtype: DType) -> CubeTensor {
    let values: Vec<f32> = (0..shape.iter().product())
        .map(|index| (index % 7) as f32 / 4.0)
        .collect();
    from_data(
        TensorData::new(values, shape).convert_dtype(dtype),
        &CubeDevice::default(),
    )
}

/// `tile` writes what `direct` writes, both into a tensor of `shape` and `dtype`, at the first
/// setting of the device's that serves it.
fn assert_matches_direct(
    shape: [usize; 4],
    dtype: DType,
    direct: impl Fn(CubeTensor) -> Result<(), ConvSetupError>,
    tile: impl Fn(&CubeStagedConvCandidate, &CubeTensor) -> Result<(), ConvSetupError>,
) {
    let client = operand([1; 4], dtype).client;
    let dtypes = elems(dtype, dtype, dtype);
    let features = &client.properties().features;
    if !features_support_elements(features, &dtypes, reading(&dtypes, 1)) {
        println!("skipped: the device has no {dtype:?} matrix instruction");
        return;
    }
    let output = || {
        empty_device_contiguous_dtype(
            client.clone(),
            CubeDevice::default(),
            Shape::from(shape),
            dtype,
        )
    };
    let (expected, written) = (output(), output());
    direct(expected.clone()).expect("the direct kernel serves");
    let declines: Vec<_> = CubeStagedConvCandidate::list(&Hardware::from_client(&client))
        .iter()
        .map(|candidate| tile(candidate, &written))
        .take_while(Result::is_err)
        .collect();
    check_equivalent(&client, expected.into(), written.into())
        .unwrap_or_else(|why| panic!("{why}, after the declines {declines:?}"));
}

fn assert_forward(dtype: DType) {
    let (input, weight) = (operand(IMAGE, dtype), operand(WEIGHT, dtype));
    assert_matches_direct(
        IMAGE,
        dtype,
        |out| conv_direct::<2>(input.clone(), weight.clone(), None, options(), out),
        |candidate, out| conv_tile::<2>(candidate, &input, &weight, None, &options(), out),
    );
}

fn assert_weight_gradient(dtype: DType) {
    let (input, out_grad) = (operand(IMAGE, dtype), operand(IMAGE, dtype));
    assert_matches_direct(
        WEIGHT,
        dtype,
        |out| wgrad_direct::<2>(input.clone(), out_grad.clone(), out, options()),
        |candidate, out| wgrad_tile::<2>(candidate, &input, &out_grad, out, &options()),
    );
}

fn assert_data_gradient(dtype: DType) {
    let (out_grad, weights) = (operand(IMAGE, dtype), operand(WEIGHT, dtype));
    assert_matches_direct(
        IMAGE,
        dtype,
        |out| dgrad_direct::<2>(out_grad.clone(), weights.clone(), out, options()),
        |candidate, out| {
            let options = options();
            let windows = windows(&options.stride, &options.padding, &options.dilation);
            dgrad_tile(
                candidate,
                &out_grad,
                &weights,
                out,
                &windows,
                options.groups,
            )
        },
    );
}

#[test]
fn a_forward_padded_unevenly_matches_the_direct_kernel() {
    assert_forward(DType::F16);
}

#[test]
fn a_weight_gradient_padded_unevenly_matches_the_direct_kernel() {
    assert_weight_gradient(DType::F16);
}

#[test]
fn a_data_gradient_padded_unevenly_matches_the_direct_kernel() {
    assert_data_gradient(DType::F16);
}

#[test]
fn an_f32_forward_matches_the_direct_kernel() {
    assert_forward(DType::F32);
}

#[test]
fn an_f32_weight_gradient_matches_the_direct_kernel() {
    assert_weight_gradient(DType::F32);
}

#[test]
fn an_f32_data_gradient_matches_the_direct_kernel() {
    assert_data_gradient(DType::F32);
}
