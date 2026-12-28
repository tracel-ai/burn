//! What the autotune checks compare two candidates' outputs by: the floats they hold, close enough,
//! and the integers, exactly.

use cubecl::client::Client;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::std::tensor::TensorHandle;

crate::tune::checks_tests_mod!(equivalence);

/// Two candidates' outputs for one problem hold the same floats, within the tolerance two
/// summation orders differ by.
///
/// # Errors
///
/// Where they hold different counts of elements, or differ past the tolerance at one, or, for an
/// integer output, differ at all.
pub(crate) fn check_equivalent(
    client: &Client,
    expected: TensorHandle,
    actual: TensorHandle,
) -> Result<(), String> {
    if !matches!(expected.dtype, ElemType::Float(_)) {
        return check_identical(client, expected, actual);
    }
    let (expected, actual) = (read_floats(client, expected), read_floats(client, actual));
    if expected.len() != actual.len() {
        return Err(format!(
            "two candidates for one problem returned different element counts: {} vs {}",
            expected.len(),
            actual.len()
        ));
    }
    // Relative, with an absolute floor so values near zero do not fail on the last bit of a
    // denormal.
    const RELATIVE: f64 = 1e-2;
    const ABSOLUTE: f64 = 1e-4;
    let differing = expected.iter().zip(actual.iter()).position(|(want, got)| {
        let tolerance = ABSOLUTE + RELATIVE * want.abs();
        !((want - got).abs() <= tolerance || (want.is_nan() && got.is_nan()))
    });
    match differing {
        Some(index) => Err(format!(
            "candidates disagree at element {index}: {} vs {}",
            expected[index], actual[index]
        )),
        None => Ok(()),
    }
}

/// Two outputs of an integer element hold the same bytes.
fn check_identical(
    client: &Client,
    expected: TensorHandle,
    actual: TensorHandle,
) -> Result<(), String> {
    let read = |tensor: TensorHandle| {
        client
            .read_one(tensor.handle)
            .expect("the output reads back")
    };
    let (expected, actual) = (read(expected), read(actual));
    match expected
        .iter()
        .zip(actual.iter())
        .position(|(want, got)| want != got)
    {
        Some(index) => Err(format!(
            "candidates disagree at byte {index}: {} vs {}",
            expected[index], actual[index]
        )),
        None if expected.len() != actual.len() => Err(format!(
            "two candidates for one problem returned different byte counts: {} vs {}",
            expected.len(),
            actual.len()
        )),
        None => Ok(()),
    }
}

/// `tensor`'s buffer read back as `f64`, which holds every value of the floats a routine writes.
fn read_floats(client: &Client, tensor: TensorHandle) -> Vec<f64> {
    let bytes = client
        .read_one(tensor.handle)
        .expect("the output reads back");
    match tensor.dtype {
        ElemType::Float(FloatKind::F64) => bytemuck::cast_slice::<u8, f64>(&bytes).to_vec(),
        ElemType::Float(FloatKind::F32 | FloatKind::Flex32 | FloatKind::TF32) => {
            bytemuck::cast_slice::<u8, f32>(&bytes)
                .iter()
                .map(|&value| value.into())
                .collect()
        }
        ElemType::Float(FloatKind::F16) => bytemuck::cast_slice::<u8, half::f16>(&bytes)
            .iter()
            .map(|value| value.to_f64())
            .collect(),
        ElemType::Float(FloatKind::BF16) => bytemuck::cast_slice::<u8, half::bf16>(&bytes)
            .iter()
            .map(|value| value.to_f64())
            .collect(),
        elem => panic!("an output is a float the routines write, not {elem:?}"),
    }
}
