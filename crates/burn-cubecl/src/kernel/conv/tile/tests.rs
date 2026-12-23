//! The tile convolutions on a device, against the direct kernels.

use super::{conv_tile, dgrad_tile, elems, features_support_elements, wgrad_tile, windows};
use crate::{
    CubeDevice,
    kernel::conv::{backward_data::dgrad_direct, backward_weight::wgrad_direct, conv_direct},
    ops::{from_data, numeric::empty_device_contiguous_dtype},
    tensor::CubeTensor,
    tune::check_equivalent,
};
use burn_backend::{DType, TensorData, ops::ConvOptions};
use burn_std::{Shape, f16};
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

fn operand(shape: [usize; 4]) -> CubeTensor {
    let values = (0..shape.iter().product())
        .map(|index| f16::from_f32((index % 7) as f32 / 4.0))
        .collect();
    from_data(
        TensorData::new::<f16, _>(values, shape),
        &CubeDevice::default(),
    )
}

/// `tile` writes what `direct` writes, both into a tensor of `shape`, at the first setting of the
/// device's that serves it.
fn assert_matches_direct(
    shape: [usize; 4],
    direct: impl Fn(CubeTensor) -> Result<(), ConvSetupError>,
    tile: impl Fn(&CubeStagedConvCandidate, &CubeTensor) -> Result<(), ConvSetupError>,
) {
    let client = operand([1; 4]).client;
    let dtypes = elems(DType::F16, DType::F16, DType::F16);
    if !features_support_elements(&client.properties().features, &dtypes) {
        println!("skipped: the device has no f16 matrix instruction");
        return;
    }
    let output = || {
        empty_device_contiguous_dtype(
            client.clone(),
            CubeDevice::default(),
            Shape::from(shape),
            DType::F16,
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

#[test]
fn a_forward_padded_unevenly_matches_the_direct_kernel() {
    let (input, weight) = (operand(IMAGE), operand(WEIGHT));
    assert_matches_direct(
        IMAGE,
        |out| conv_direct::<2>(input.clone(), weight.clone(), None, options(), out),
        |candidate, out| conv_tile::<2>(candidate, &input, &weight, None, &options(), out),
    );
}

#[test]
fn a_weight_gradient_padded_unevenly_matches_the_direct_kernel() {
    let (input, out_grad) = (operand(IMAGE), operand(IMAGE));
    assert_matches_direct(
        WEIGHT,
        |out| wgrad_direct::<2>(input.clone(), out_grad.clone(), out, options()),
        |candidate, out| wgrad_tile::<2>(candidate, &input, &out_grad, out, &options()),
    );
}

#[test]
fn a_data_gradient_padded_unevenly_matches_the_direct_kernel() {
    let (out_grad, weights) = (operand(IMAGE), operand(WEIGHT));
    assert_matches_direct(
        IMAGE,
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
