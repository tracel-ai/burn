use super::*;
use burn_fusion::inspect::FusionInspector;
use burn_ir::{IntOperationIr, NumericOperationIr, OperationIr};
use burn_tensor::{DType, TensorData};

#[test]
fn arange_and_add_share_one_elementwise_kernel() {
    let stream = test_stream();
    stream.executes(|| {
        let device = Default::default();
        let bounds = -400..380;
        let step = 3;
        let offsets: [i32; 260] = core::array::from_fn(|i| (i % 7) as i32);
        let input = TestTensorInt::from_data(offsets, (&device, DType::I32));
        let expected: Vec<_> = bounds
            .clone()
            .step_by(step)
            .zip(offsets)
            .map(|(value, offset)| value as i32 + offset)
            .collect();
        device.sync().unwrap();
        let inspector = FusionInspector::install(stream);

        let range = TestTensorInt::arange_step(bounds, step, (&device, DType::I32));
        (range + input)
            .into_data()
            .assert_eq(&TensorData::from(expected.as_slice()), true);

        let reports = inspector.drain();
        assert_eq!(reports.len(), 1, "{reports:#?}");
        let block = reports[0].assert_single_fused_block();
        assert_eq!(block.fuser_name(), Some("ElementWise"));
        assert!(
            matches!(
                block.operations.as_slice(),
                [
                    OperationIr::Int(IntOperationIr::Arange(_)),
                    OperationIr::NumericInt(_, NumericOperationIr::Add(_))
                ]
            ),
            "{block:#?}"
        );
    });
}

#[test]
fn singleton_arange_broadcasts_its_first_value() {
    let device = Default::default();
    let input = TestTensorInt::from_data([1, 4, 9, 16], (&device, DType::I32));
    let range = TestTensorInt::arange_step(5..9, usize::MAX, (&device, DType::I32));
    (range + input)
        .into_data()
        .assert_eq(&TensorData::from([6, 9, 14, 21]), true);
}
