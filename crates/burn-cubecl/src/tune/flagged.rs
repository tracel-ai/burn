//! What the device tests of the autotune checks share: a candidate that writes nothing, or writes
//! values another candidate does not, must be flagged against a correct one.

use cubecl::{
    client::Client,
    ir::{ElemType, FloatKind},
    std::tensor::TensorHandle,
};

/// `count` values of a ramp, `scale` apart, that no two of a dozen neighbours share.
pub(crate) fn ramp(count: usize, scale: f32) -> Vec<f32> {
    (0..count)
        .map(|i| scale * ((i % 13) as f32 * 0.1 - 0.5) + 0.25)
        .collect()
}

/// `values` as an `f32` buffer of `client`, contiguous in `shape`.
pub(crate) fn f32_tensor(client: &Client, shape: &[usize], values: &[f32]) -> TensorHandle {
    let strides = contiguous_strides(shape);
    let handle = client.create_from_slice(bytemuck::cast_slice(values));
    TensorHandle::new(
        handle,
        shape.to_vec(),
        strides,
        ElemType::Float(FloatKind::F32),
    )
}

/// A buffer of `template`'s shape that no routine has written: NaN, or all ones for an integer, so
/// a destination that nothing wrote cannot hold the result by chance.
pub(crate) fn unwritten_like(client: &Client, template: &TensorHandle) -> TensorHandle {
    let count: usize = template.shape().iter().product();
    let bytes = match template.dtype {
        ElemType::Float(_) => bytemuck::cast_slice(&vec![f32::NAN; count]).to_vec(),
        dtype => vec![u8::MAX; count * dtype.size()],
    };
    TensorHandle::new(
        client.create_from_slice(&bytes),
        template.shape().clone(),
        template.strides().clone(),
        template.dtype,
    )
}

fn contiguous_strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1; shape.len()];
    for dim in (0..shape.len().saturating_sub(1)).rev() {
        strides[dim] = strides[dim + 1] * shape[dim + 1];
    }
    strides
}

/// The two tests every autotune owes: its race of a correct candidate then `$writes_nothing`, and
/// then `$writes_wrong_values`, panics. `$race(tuner, candidate)` runs such a race on `$key`.
///
/// With a tune decisions sink enabled, cubecl collects a mismatch instead of panicking, so these
/// then fail on "did not panic": a loud failure, never a false pass.
macro_rules! flagged_tests {
    ($key:ty, $race:path, $writes_nothing:path, $writes_wrong_values:path) => {
        static SILENT: cubecl::tune::LocalTuner<$key, cubecl::CubeTuneId> =
            cubecl::tune::local_tuner!("silent");
        static WRONG: cubecl::tune::LocalTuner<$key, cubecl::CubeTuneId> =
            cubecl::tune::local_tuner!("wrong");

        #[test]
        #[should_panic(expected = "should match the reference output")]
        fn candidate_that_writes_nothing_is_flagged() {
            $race(&SILENT, $writes_nothing);
        }

        #[test]
        #[should_panic(expected = "should match the reference output")]
        fn candidate_that_writes_wrong_values_is_flagged() {
            $race(&WRONG, $writes_wrong_values);
        }
    };
}
pub(crate) use flagged_tests;
