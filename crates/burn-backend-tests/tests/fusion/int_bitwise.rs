use super::*;
use burn_fusion::inspect::{BlockKind, FusionInspector, matchers};
use burn_tensor::TensorData;

#[test]
fn int_bitwise_chain_and_float_cast_fuse_into_single_kernel() {
    let stream = test_stream();
    stream.executes(|| {
        let device = Default::default();

        let lhs = TestTensorInt::<1>::from_data([13, 7, 3, 12], &device);
        let rhs = TestTensorInt::<1>::from_data([11, 3, 5, 9], &device);
        device.sync().unwrap();

        let inspector = FusionInspector::install(stream);

        let bitwise = lhs
            .clone()
            .bitwise_xor(rhs)
            .bitwise_and_scalar(7)
            .bitwise_right_shift_scalar(1)
            .bitwise_or(lhs.bitwise_not());

        let output = bitwise.float().mul_scalar(0.5);
        let dtype = output.dtype();
        output
            .into_data()
            .assert_eq(&TensorData::from([-6.5_f32, -3.0, -0.5, -6.5]), false);
        device.sync().unwrap();

        let reports = inspector.drain();
        let tables = reports
            .iter()
            .map(|report| report.format_table())
            .collect::<Vec<_>>()
            .join("\n\n");

        let block = reports
            .iter()
            .flat_map(|report| report.blocks.iter())
            .find(|block| block.operations.iter().any(matchers::is_bitwise_xor_int()))
            .unwrap_or_else(|| panic!("no bitwise fused block found\n\n{tables}"));

        assert!(
            matches!(
                block.kind,
                BlockKind::Fused {
                    name: "ElementWise",
                    ..
                }
            ),
            "expected ElementWise fused block, got {:?}\n\n{tables}",
            block.kind,
        );

        assert!(
            block.operations.iter().any(matchers::is_bitwise_xor_int()),
            "BitwiseXor missing from fused block\n\n{tables}",
        );
        assert!(
            block
                .operations
                .iter()
                .any(matchers::is_bitwise_and_scalar_int()),
            "BitwiseAndScalar missing from fused block\n\n{tables}",
        );
        assert!(
            block
                .operations
                .iter()
                .any(matchers::is_bitwise_right_shift_scalar_int()),
            "BitwiseRightShiftScalar missing from fused block\n\n{tables}",
        );
        assert!(
            block.operations.iter().any(matchers::is_bitwise_not_int()),
            "BitwiseNot missing from fused block\n\n{tables}",
        );
        assert!(
            block.operations.iter().any(matchers::is_bitwise_or_int()),
            "BitwiseOr missing from fused block\n\n{tables}",
        );
        assert!(
            block.operations.iter().any(matchers::is_int_into_float()),
            "IntoFloat missing from fused block\n\n{tables}",
        );
        assert!(
            block
                .operations
                .iter()
                .any(matchers::is_mul_scalar_float(dtype)),
            "MulScalar missing from fused block\n\n{tables}",
        );
    });
}

#[test]
fn int_left_shift_fused_wraps_amount_to_dtype_width() {
    let stream = test_stream();
    stream.executes(|| {
        let device = Default::default();

        let lhs = TestTensorInt::<1>::from_data([1; 8], &device);
        let rhs = TestTensorInt::<1>::from_data([-1, -31, 3, 32, 33, -32, 31, 0], &device);
        device.sync().unwrap();

        let inspector = FusionInspector::install(stream);

        let output = lhs.bitwise_left_shift(rhs).float().mul_scalar(0.5);
        output.into_data().assert_eq(
            &TensorData::from([
                -1073741824.0_f32,
                1.0,
                4.0,
                0.5,
                1.0,
                0.5,
                -1073741824.0,
                0.5,
            ]),
            false,
        );
        device.sync().unwrap();

        let fused = inspector.drain().iter().any(|report| {
            report.blocks.iter().any(|block| {
                matches!(block.kind, BlockKind::Fused { .. })
                    && block
                        .operations
                        .iter()
                        .any(matchers::is_bitwise_left_shift_int())
            })
        });
        assert!(fused, "BitwiseLeftShift did not run in a fused kernel");
    });
}
