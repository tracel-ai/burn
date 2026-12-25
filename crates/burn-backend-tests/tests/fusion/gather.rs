use super::*;
use burn_fusion::inspect::FusionInspector;
use burn_tensor::TensorData;

#[test]
fn singleton_index_on_middle_axis_fuses() {
    test_stream().executes(|| {
        let device = Default::default();
        let tensor = TestTensor::<3>::from_data(
            TensorData::new((0..24).map(|i| i as f32).collect(), [2, 3, 4]),
            &device,
        );
        let indices = TestTensorInt::<3>::from_data(
            TensorData::new(vec![2, 0, 1, 2, 1, 0, 2, 1], [2, 1, 4]),
            &device,
        );
        device.sync().unwrap();

        let inspector = FusionInspector::install(burn_tensor::StreamId::current());
        let out = tensor.gather(1, indices).add_scalar(10).into_data();

        out.assert_eq(
            &TensorData::from([[[18., 11., 16., 21.]], [[26., 23., 32., 29.]]]),
            false,
        );
        assert_gather_and_add_fused(&inspector);
    });
}

#[test]
fn singleton_index_on_last_axis_survives_wide_allocation() {
    test_stream().executes(|| {
        let device = Default::default();
        let buffers: Vec<TestTensorInt<1>> = (0..64)
            .map(|_| TestTensorInt::<1>::from_data([500; 64], &device))
            .collect();
        for buffer in buffers {
            let _ = (buffer + 0).into_data();
        }

        let tensor = TestTensor::<2>::from_data(
            TensorData::new((0..1024).map(|i| i as f32).collect(), [1, 1024]),
            &device,
        );
        let indices = TestTensorInt::<2>::from_data(TensorData::new(vec![7], [1, 1]), &device);
        device.sync().unwrap();

        let inspector = FusionInspector::install(burn_tensor::StreamId::current());
        let picked = tensor.gather(1, indices).add_scalar(10);
        let _fill = TestTensor::<2>::full([1, 128], 0.0, &device);
        let out = picked.into_data();

        out.assert_eq(&TensorData::from([[17.]]), false);
        assert_gather_and_add_fused(&inspector);
    });
}

fn assert_gather_and_add_fused(inspector: &FusionInspector) {
    let reports = inspector.drain();
    assert!(
        reports
            .iter()
            .flat_map(|report| report.fused_blocks())
            .any(|block| block.operations.len() >= 2),
        "gather and its epilogue should share a fused block: {reports:#?}",
    );
}
