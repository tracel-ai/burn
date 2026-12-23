//! What the checks accept and flag between two outputs of an element, on a device.

use super::*;
use crate::CubeDevice;

fn f64_tensor(client: &Client, values: &[f64]) -> TensorHandle {
    TensorHandle::new_contiguous(
        [values.len()],
        client.create_from_slice(bytemuck::cast_slice(values)),
        ElemType::Float(FloatKind::F64),
    )
}

#[test]
fn f64_outputs_within_the_tolerance_are_equivalent() {
    let client = CubeDevice::default().client();
    // Past the range of an `f32`, where both would read as the same infinity.
    let expected = f64_tensor(&client, &[1.0, -2.5, 1e300]);
    let actual = f64_tensor(&client, &[1.001, -2.5, 1.001e300]);

    assert_eq!(check_equivalent(&client, expected, actual), Ok(()));
}

#[test]
fn f64_outputs_past_the_tolerance_are_flagged() {
    let client = CubeDevice::default().client();
    let expected = f64_tensor(&client, &[1.0, -2.5, 1e300]);
    let actual = f64_tensor(&client, &[1.0, -2.5, 2e300]);

    let flagged = check_equivalent(&client, expected, actual).expect_err("the last value differs");
    assert!(flagged.contains("element 2"), "{flagged}");
}
