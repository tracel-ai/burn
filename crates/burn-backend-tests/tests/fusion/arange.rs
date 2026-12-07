use super::*;
use burn_fusion::inspect::FusionInspector;
use burn_ir::{IntOperationIr, NumericOperationIr, OperationIr};
use burn_tensor::{DType, TensorData};

#[test]
fn arange_and_add_share_one_elementwise_kernel() {
    let stream = test_stream();
    stream.executes(|| {
        let device = Default::default();
        let input = TestTensorInt::from_data([3, 8, 1, 9, 2, 6, 0, 4], (&device, DType::I32));
        device.sync().unwrap();
        let inspector = FusionInspector::install(stream);

        let range = TestTensorInt::arange_step(-11..12, 3, (&device, DType::I32));
        (range + input)
            .into_data()
            .assert_eq(&TensorData::from([-8, 0, -4, 7, 3, 10, 7, 14]), true);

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
