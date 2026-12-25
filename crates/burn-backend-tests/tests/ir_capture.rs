//! Tests for capturing operation graphs and declaring their inputs and outputs.

use burn_tensor::{CaptureError, DType, Device, DeviceConfig, Int, IntDType, Tensor};

#[test]
fn test_capture_scope_boundary_helpers_single_io() {
    let device = Device::capture();

    let captured = device
        .capture_scope(|mut scope| {
            let x = Tensor::<2>::from_data([[1.0, 2.0], [3.0, 4.0]], &device);
            let x = scope.input(x);
            let y = x * 2.0;
            scope.complete_with([&y])
        })
        .expect("Capture should succeed");

    assert_eq!(captured.graph.inputs.len(), 1);
    assert_eq!(captured.graph.outputs.len(), 1);
}

#[test]
fn test_capture_scope_boundary_helpers_tuple_multi_io() {
    let device = Device::capture();

    let mut x1_id = None;
    let mut x2_id = None;

    let captured = device
        .capture_scope(|mut scope| {
            let x1 = Tensor::<2>::from_data([[1.0, 2.0], [3.0, 4.0]], &device);
            let x2 = Tensor::<2>::from_data([[5.0, 6.0], [7.0, 8.0]], &device);
            let x1 = scope.input(x1);
            let x2 = scope.input(x2);
            x1_id = Some(x1.capture_id());
            x2_id = Some(x2.capture_id());
            let y1 = x1.clone() + x2.clone();
            let y2 = x1 * 3.0;
            scope.complete_with((&y1, &y2))
        })
        .expect("Capture should succeed");

    assert_eq!(captured.graph.inputs, vec![x1_id.unwrap(), x2_id.unwrap()]);
    assert_eq!(captured.graph.outputs.len(), 2);
}

#[test]
fn test_capture_scope_inner_tensor_as_input_fails() {
    let device = Device::capture();

    let result = device.capture_scope(|mut scope| {
        // Tensor instantiated directly inside capture scope via zeros -> recorded as operation output
        let inner = Tensor::<2>::zeros([2, 2], &device);
        let inner = scope.input(inner);
        let y = inner * 2.0;
        scope.complete_with([&y])
    });

    match result {
        Err(CaptureError::InvalidInput { .. }) => (),
        other => panic!("Expected Err(CaptureError::InvalidInput), got {other:?}"),
    }
}

/// A capture device holds no data, so reading a tensor back while recording fails.
#[test]
fn one_hot_fill_records_without_reading_the_indices() {
    let device = Device::capture();

    device
        .capture_scope(|scope| {
            let floats = Tensor::<1>::zeros([4], &device);
            let ints = Tensor::<1, Int>::zeros([4], &device);
            let floats: Tensor<2> = floats.one_hot_fill(3, 5.0, 1.0, -1);
            let ints: Tensor<2, Int> = ints.one_hot_fill(3, 5.0, 1.0, 0);
            assert_eq!(floats.dims(), [4, 3]);
            assert_eq!(ints.dims(), [3, 4]);
            scope.complete_with((&floats, &ints))
        })
        .expect("Capture should succeed");
}

#[test]
fn integer_sort_records_the_configured_dtype_at_its_index_limit() {
    let device = Device::capture();
    device
        .capture_scope(|scope| {
            device
                .clone()
                .configure(DeviceConfig::default().int_dtype(IntDType::I8))
                .unwrap();
            let input = Tensor::<2, Int>::zeros([2, 128], (&device, DType::I32));
            let argsort = input.clone().argsort(-1);
            let (values, indices) = input.sort_with_indices(-1);
            assert_eq!(values.dtype(), DType::I32);
            assert_eq!(argsort.dtype(), DType::I8);
            assert_eq!(indices.dtype(), DType::I8);
            scope.complete_with([&argsort, &values, &indices])
        })
        .unwrap();
}

fn capture_indices_on_long_axis(op: impl FnOnce(Tensor<1, Int>) -> Tensor<1, Int>) {
    let device = Device::capture();
    device
        .capture_scope(|scope| {
            device
                .clone()
                .configure(DeviceConfig::default().int_dtype(IntDType::I8))
                .unwrap();
            let input = Tensor::<1, Int>::zeros([129], (&device, DType::I32));
            let indices = op(input);
            scope.complete_with([&indices])
        })
        .unwrap();
}

#[test]
#[should_panic(
    expected = "Index dtype I8 cannot represent index 128 along dimension 0 of length 129"
)]
fn sort_with_indices_rejects_index_overflow() {
    capture_indices_on_long_axis(|x| x.sort_with_indices(0).1);
}

#[test]
#[should_panic(
    expected = "Index dtype I8 cannot represent index 128 along dimension 0 of length 129"
)]
fn sort_descending_with_indices_rejects_index_overflow() {
    capture_indices_on_long_axis(|x| x.sort_descending_with_indices(0).1);
}

#[test]
#[should_panic(
    expected = "Index dtype I8 cannot represent index 128 along dimension 0 of length 129"
)]
fn argsort_rejects_index_overflow() {
    capture_indices_on_long_axis(|x| x.argsort(0));
}

#[test]
#[should_panic(
    expected = "Index dtype I8 cannot represent index 128 along dimension 0 of length 129"
)]
fn argsort_descending_rejects_index_overflow() {
    capture_indices_on_long_axis(|x| x.argsort_descending(0));
}

#[test]
#[should_panic(
    expected = "Index dtype I8 cannot represent index 128 along dimension 0 of length 129"
)]
fn argtopk_rejects_index_overflow() {
    capture_indices_on_long_axis(|x| x.argtopk(1, 0));
}

#[test]
#[should_panic(
    expected = "Index dtype I8 cannot represent index 128 along dimension 0 of length 129"
)]
fn topk_with_indices_rejects_index_overflow() {
    capture_indices_on_long_axis(|x| x.topk_with_indices(1, 0).1);
}

#[test]
#[should_panic(
    expected = "Index dtype I8 cannot represent index 128 along dimension 0 of length 129"
)]
fn argmax_rejects_index_overflow() {
    capture_indices_on_long_axis(|x| x.argmax(0));
}

#[test]
#[should_panic(
    expected = "Index dtype I8 cannot represent index 128 along dimension 0 of length 129"
)]
fn argmin_rejects_index_overflow() {
    capture_indices_on_long_axis(|x| x.argmin(0));
}

#[test]
#[should_panic(
    expected = "Index dtype I8 cannot represent index 128 along dimension 0 of length 129"
)]
fn max_dim_with_indices_rejects_index_overflow() {
    capture_indices_on_long_axis(|x| x.max_dim_with_indices(0).1);
}

#[test]
#[should_panic(
    expected = "Index dtype I8 cannot represent index 128 along dimension 0 of length 129"
)]
fn min_dim_with_indices_rejects_index_overflow() {
    capture_indices_on_long_axis(|x| x.min_dim_with_indices(0).1);
}

#[test]
fn integer_reductions_record_the_configured_index_dtype() {
    let device = Device::capture();
    device
        .capture_scope(|scope| {
            device
                .clone()
                .configure(DeviceConfig::default().int_dtype(IntDType::I16))
                .unwrap();
            let input = Tensor::<1, Int>::zeros([129], (&device, DType::I8));
            let indices = [
                input.clone().argmax(0),
                input.clone().argmin(0),
                input.clone().argtopk(2, 0),
                input.clone().max_dim_with_indices(0).1,
                input.clone().min_dim_with_indices(0).1,
                input.topk_with_indices(2, 0).1,
            ];
            for index in &indices {
                assert_eq!(index.dtype(), DType::I16);
            }
            scope.complete_with(indices.each_ref())
        })
        .unwrap();
}

#[cfg(feature = "flex")]
mod flex_capture_tests {
    use super::*;

    #[test]
    fn test_capture_scope_boundary_helpers_flex_transfer() {
        let capture_device = Device::capture();
        let flex_device = Device::flex();

        let x = Tensor::<2>::zeros([2, 2], &flex_device);

        let captured = capture_device
            .capture_scope(|mut scope| {
                let x = scope.input(x.to_device(&capture_device));
                let y = x * 2.0;
                scope.complete_with([&y])
            })
            .expect("Capture should succeed");

        assert_eq!(captured.graph.inputs.len(), 1);
        assert_eq!(captured.graph.outputs.len(), 1);
    }

    #[test]
    fn test_capture_scope_boundary_helpers_flex_multi_io() {
        let capture_device = Device::capture();
        let flex_device = Device::flex();

        let x1 = Tensor::<2>::zeros([2, 2], &flex_device);
        let x2 = Tensor::<2>::ones([2, 2], &flex_device);

        let mut x1_id = None;
        let mut x2_id = None;

        let captured = capture_device
            .capture_scope(|mut scope| {
                let x1 = scope.input(x1.to_device(&capture_device));
                let x2 = scope.input(x2.to_device(&capture_device));
                x1_id = Some(x1.capture_id());
                x2_id = Some(x2.capture_id());
                let y1 = x1.clone() + x2.clone();
                let y2 = x1 * 3.0;
                scope.complete_with((&y1, &y2))
            })
            .expect("Capture should succeed");

        assert_eq!(captured.graph.inputs, vec![x1_id.unwrap(), x2_id.unwrap()]);
        assert_eq!(captured.graph.outputs.len(), 2);
    }
}
