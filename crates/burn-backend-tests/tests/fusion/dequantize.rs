use super::*;
use burn_tensor::quantization::{
    BlockScale, BlockSize, QuantScheme, QuantStore, QuantValue, ScaleDtype,
};
use burn_tensor::{TensorData, Tolerance};

const VALUES: [f32; 12] = [
    1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
];

fn row_scheme() -> QuantScheme {
    QuantScheme::new(QuantValue::Q8S, QuantStore::PackedU32(0))
        .with_levels([BlockScale::per_block(BlockSize::ROW, ScaleDtype::F32)])
}

#[test]
fn a_fused_dequantize_reads_a_scale_per_row() {
    test_stream().executes(|| {
        let device: burn_tensor::Device = Default::default();
        let scheme = row_scheme();
        let rows = [VALUES, VALUES.map(|value| value * 1000.0)];
        let quant = TestTensor::<2>::from_data(rows, &device).quantize_dynamic(&scheme);
        let zeros = TestTensor::<2>::zeros([2, VALUES.len()], &device);
        let output = zeros + quant.dequantize();
        output
            .into_data()
            .assert_approx_eq::<FloatElem>(&TensorData::from(rows), Tolerance::rel_abs(0.05, 0.05));
    });
}

#[test]
fn dequantize_is_unchanged_by_input_drop() {
    test_stream().executes(|| {
        let device: burn_tensor::Device = Default::default();
        let run = |drop_input| {
            let source = TestTensor::<2>::from_data([VALUES], &device);
            let quant = source.quantize_dynamic(&device.settings().quantization.scheme);
            let input = TestTensor::<2>::from_data(VALUES.map(|v| [v]), &device).swap_dims(0, 1);
            let output = input.clone() + quant.dequantize();
            if drop_input {
                drop(input);
            }
            output.into_data()
        };
        let without_drop = run(false);
        let with_drop = run(true);
        with_drop.assert_approx_eq::<FloatElem>(&without_drop, Tolerance::default());
    });
}

#[test]
fn compressed_moment_update_fuses_with_row_calibration() {
    use burn_fusion::inspect::FusionInspector;
    use burn_ir::{FloatOperationIr, NumericOperationIr, OperationIr};
    use burn_tensor::{DType, FloatDType};

    let stream = test_stream();
    stream.executes(|| {
        let device = burn_tensor::Device::default();
        let options = (&device, DType::F32);
        let scheme = row_scheme();
        let moment = TestTensor::<2>::from_data(
            [[-127., 4., 0., 12.], [8., -6., 254., 0.], [0.; 4]],
            options,
        )
        .quantize_dynamic(&scheme);
        let grad =
            TestTensor::<2>::from_data([[-381., 0., 4., 2.5], [0., 4., 0., -6.], [0.; 4]], options);
        let weights = TestTensor::<2>::ones([3, 4], options);
        device.sync().unwrap();

        let inspector = FusionInspector::install(stream);
        let updated = moment.cast(FloatDType::F32).mul_scalar(0.5) + grad.mul_scalar(0.5);
        let weights = weights - updated.clone().mul_scalar(0.5);
        let stored = updated.quantize_dynamic(&scheme);
        device.sync().unwrap();

        let reports = inspector.drain();
        let decode =
            |op: &OperationIr| matches!(op, OperationIr::Float(_, FloatOperationIr::Dequantize(_)));
        let calibrate = |op: &OperationIr| {
            matches!(
                op,
                OperationIr::NumericFloat(_, NumericOperationIr::MaxAbsDim(_))
            )
        };
        assert!(
            reports
                .iter()
                .flat_map(|report| report.fused_blocks())
                .any(|block| {
                    block.operations.iter().any(decode) && block.operations.iter().any(calibrate)
                }),
            "{reports:#?}"
        );

        // The weight update uses 7.25 before the stored moment rounds to 8.
        weights.into_data().assert_approx_eq::<f32>(
            &TensorData::from([[128., 0., 0., -2.625], [-1., 1.5, -62.5, 2.5], [1.; 4]]),
            Tolerance::default(),
        );
        // Opposite extrema set the two nonzero rows' new scales to 2 and 1.
        let expected = TensorData::from([[-254., 2., 2., 8.], [4., -1., 127., -3.], [0.; 4]]);
        stored
            .dequantize()
            .into_data()
            .assert_approx_eq::<FloatElem>(&expected, Tolerance::default());
    });
}
