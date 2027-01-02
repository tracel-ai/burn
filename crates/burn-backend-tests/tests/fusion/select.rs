//! Tests that a fused `select` reads its input at the coordinates of its own output.

use super::*;
use burn_fusion::inspect::FusionInspector;
use burn_tensor::TensorData;

/// A `select` followed by a wider element-wise op in the same block: the wider op must not
/// widen the block's reference past the `select`, whose layout it computes its coordinates from.
#[test]
fn select_then_wider_elementwise_reads_the_selected_index() {
    let stream = test_stream();
    stream.executes(|| {
        let device = Default::default();
        let tensor = TestTensorInt::<2>::from_data([[10, 20, 30, 40]], &device).add_scalar(1);
        let indices = TestTensorInt::<1>::from_data([2], &device);
        device.sync().unwrap();

        let selected = tensor.clone().select(1, indices);
        let doubled = tensor.mul_scalar(2);
        let out = TestTensorInt::cat(vec![selected, doubled], 1).into_data();

        assert_eq!(
            out,
            TensorData::from([[31, 22, 42, 62, 82]]).convert_dtype(out.dtype())
        );
    });
}

#[test]
fn singleton_select_is_independent_of_unrelated_wide_operations() {
    let stream = test_stream();
    stream.executes(|| {
        let device = burn_tensor::Device::default().autodiff();

        for large_first in [false, true] {
            let input = TestTensor::<1>::from_data(
                TensorData::new((0..32).map(|index| index as f32).collect(), [32]),
                &device,
            )
            .require_grad();
            let mut index_storage = vec![19; 65_536];
            index_storage[0] = 7;
            let indices =
                TestTensorInt::<1>::from_data(TensorData::new(index_storage, [65_536]), &device)
                    .slice(0..1);
            let scalar = TestTensor::<1>::from_data([100.0], &device);
            let large =
                TestTensor::<1>::from_data(TensorData::new(vec![-1.0; 65_536], [65_536]), &device)
                    .require_grad();
            let expression = || large.clone().mul_scalar(2.0).add_scalar(1.0).square();

            let pending = if large_first {
                Some(expression())
            } else {
                None
            };
            let selected = scalar.sub(input.select(0, indices));
            let unrelated = pending.unwrap_or_else(expression);
            let _ = unrelated.into_data();

            assert_eq!(
                selected.into_scalar::<f32>(),
                93.0,
                "large_first={large_first}"
            );
        }
    });
}

/// The selected rows have a singleton last dimension, which every vector lane repeats. They are
/// also read on their own, so the kernel writes an output smaller than its reference.
#[test]
fn select_broadcast_along_the_last_axis_fuses() {
    test_stream().executes(|| {
        let device = Default::default();
        let tensor = TestTensor::<3>::from_data([[[10.]], [[20.]], [[30.]]], &device);
        let indices = TestTensorInt::<1>::from_data([2, 0], &device);
        let other = TestTensor::<3>::from_data(
            [
                [[1., 2., 3., 4.], [5., 6., 7., 8.]],
                [[1., 2., 3., 4.], [5., 6., 7., 8.]],
            ],
            &device,
        );
        device.sync().unwrap();

        let inspector = FusionInspector::install(burn_tensor::StreamId::current());
        let selected = tensor.select(0, indices);
        let out = (selected.clone() + other).into_data();

        out.assert_eq(
            &TensorData::from([
                [[31., 32., 33., 34.], [35., 36., 37., 38.]],
                [[11., 12., 13., 14.], [15., 16., 17., 18.]],
            ]),
            false,
        );
        assert_select_and_add_fused(&inspector);
        selected
            .into_data()
            .assert_eq(&TensorData::from([[[30.]], [[10.]]]), false);
    });
}

/// The select is along the last axis, and broadcast along the first.
#[test]
fn select_on_the_last_axis_broadcast_along_another_fuses() {
    test_stream().executes(|| {
        let device = Default::default();
        let tensor = TestTensor::<2>::from_data([[10., 20., 30., 40., 50.]], &device);
        let indices = TestTensorInt::<1>::from_data([4, 0, 3, 1], &device);
        let other = TestTensor::<2>::from_data([[1., 2., 3., 4.], [5., 6., 7., 8.]], &device);
        device.sync().unwrap();

        let inspector = FusionInspector::install(burn_tensor::StreamId::current());
        let out = (tensor.select(1, indices) + other).into_data();

        out.assert_eq(
            &TensorData::from([[51., 12., 43., 24.], [55., 16., 47., 28.]]),
            false,
        );
        assert_select_and_add_fused(&inspector);
    });
}

/// A single index is broadcast along the axis it selects on.
#[test]
fn select_of_a_single_index_broadcast_along_its_axis_fuses() {
    test_stream().executes(|| {
        let device = Default::default();
        let tensor = TestTensor::<2>::from_data([[10., 20., 30.], [40., 50., 60.]], &device);
        let indices = TestTensorInt::<1>::from_data([1], &device);
        let wide = TestTensor::<2>::from_data([[1., 2., 3., 4.], [5., 6., 7., 8.]], &device);
        let tall = TestTensor::<2>::from_data([[1., 2., 3.], [4., 5., 6.], [7., 8., 9.]], &device);
        device.sync().unwrap();

        let inspector = FusionInspector::install(burn_tensor::StreamId::current());
        let out = (tensor.clone().select(1, indices.clone()) + wide).into_data();
        out.assert_eq(
            &TensorData::from([[21., 22., 23., 24.], [55., 56., 57., 58.]]),
            false,
        );
        assert_select_and_add_fused(&inspector);

        let out = (tensor.select(0, indices) + tall).into_data();
        out.assert_eq(
            &TensorData::from([[41., 52., 63.], [44., 55., 66.], [47., 58., 69.]]),
            false,
        );
        assert_select_and_add_fused(&inspector);
    });
}

fn assert_select_and_add_fused(inspector: &FusionInspector) {
    let reports = inspector.drain();
    assert!(
        reports
            .iter()
            .flat_map(|report| report.fused_blocks())
            .any(|block| block.operations.len() == 2),
        "select and add should share a fused block: {reports:#?}",
    );
}
