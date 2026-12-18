use super::*;
use burn_cubecl_fusion::inspect::{TraceWrites, inspect_trace_writes};
use burn_fusion::inspect::FusionInspector;
use burn_ir::{FloatOperationIr, OperationIr, QuantizeParamsIr};
use burn_tensor::quantization::{
    BlockScale, BlockSize, QuantScheme, QuantStore, QuantValue, ScaleDtype,
};
use burn_tensor::{DType, FloatDType, TensorData, Tolerance};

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

fn check_moment_launch(
    device: &burn_tensor::Device,
    inspector: FusionInspector,
    writes: Vec<TraceWrites>,
    moments: usize,
) {
    // Each moment binds old and new codes and scales. The gradient, old and new
    // weights, and metadata take four more bindings. Still test values on smaller devices.
    if let Some(caps) = device.capabilities() {
        let hw = &caps.properties.hardware;
        if hw.max_bindings < 4 * moments as u32 + 4
            || (moments == 2 && hw.max_units_per_cube.min(hw.max_cube_dim.0) < 4)
        {
            return;
        }
    }
    let reports = inspector.drain();
    assert_eq!(reports.len(), 1, "{reports:#?}");
    let block = reports[0].assert_single_fused_block();
    assert_eq!(block.fuser_name(), Some("Quantize"), "{reports:#?}");
    let mut reads = 0;
    let mut stores = 0;
    for op in &block.operations {
        match op {
            OperationIr::Float(_, FloatOperationIr::Dequantize(_)) => reads += 1,
            OperationIr::Float(_, FloatOperationIr::Quantize(desc)) => {
                assert_eq!(desc.qparams, QuantizeParamsIr::Dynamic);
                stores += 1;
            }
            _ => (),
        }
    }
    assert_eq!((reads, stores), (moments, moments));
    // Weights are the sole ordinary output. No floating-point moment leaves the kernel.
    assert_eq!(writes, [TraceWrites::External(1)], "{reports:#?}");
}

#[test]
fn compressed_moment_update_fuses_with_row_calibration() {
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
        let writes = inspect_trace_writes(stream);
        let updated = moment.cast(FloatDType::F32).mul_scalar(0.5) + grad.mul_scalar(0.5);
        let weights = weights - updated.clone().mul_scalar(0.5);
        let stored = updated.quantize_dynamic(&scheme);
        device.sync().unwrap();

        check_moment_launch(&device, inspector, writes(), 1);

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

#[test]
fn two_moments_share_one_launch_with_independent_block_scales() {
    let stream = test_stream();
    stream.executes(|| {
        let device = burn_tensor::Device::default();
        let options = (&device, DType::F32);
        let scheme = row_scheme().with_levels([BlockScale::per_block([12], ScaleDtype::F32)]);
        // Distinct scales per moment and block, including one all-zero block.
        let first_scale = [1., 4., 0., 2.];
        let second_scale = [4., 2., 0., 1.];
        let samples = |value: fn(f32, f32, f32) -> f32| {
            let data = (0..48)
                .map(|i| {
                    let x = [-127.0f32, 4., -3., 10.][i % 4];
                    let m = x * first_scale[i / 12];
                    let v = x.abs() * second_scale[i / 12];
                    let g = m / 2.;
                    value(m, v, g)
                })
                .collect();
            TestTensor::<2>::from_data(TensorData::new(data, [2, 24]), options)
        };
        let first = samples(|m, _, _| m).quantize_dynamic(&scheme);
        let second = samples(|_, v, _| v).quantize_dynamic(&scheme);
        let grad = samples(|_, _, g| g);
        let weights = TestTensor::<2>::ones([2, 24], options);
        device.sync().unwrap();
        let inspector = FusionInspector::install(stream);
        let writes = inspect_trace_writes(stream);
        let m = first.cast(FloatDType::F32).mul_scalar(0.5) + grad.clone().mul_scalar(0.5);
        let v = second.cast(FloatDType::F32).mul_scalar(0.75) + grad.square().mul_scalar(0.25);
        let weights = weights - m.clone() / v.clone().sqrt().add_scalar(1.);
        let m = m.quantize_dynamic(&scheme);
        let v = v.quantize_dynamic(&scheme);
        device.sync().unwrap();
        check_moment_launch(&device, inspector, writes(), 2);

        let expected_weights =
            samples(|m, v, g| 1. - (m * 0.5 + g * 0.5) / ((v * 0.75 + g * g * 0.25).sqrt() + 1.));
        weights
            .into_data()
            .assert_approx_eq::<f32>(&expected_weights.into_data(), Tolerance::default());
        for (moment, expected) in [
            (m, samples(|m, _, g| m * 0.5 + g * 0.5)),
            (v, samples(|_, v, g| v * 0.75 + g * g * 0.25)),
        ] {
            let reference = expected.quantize_dynamic(&scheme).into_data();
            assert_eq!(moment.into_data().as_bytes(), reference.as_bytes());
        }
    });
}

#[test]
fn only_dynamic_quantization_fuses_calibration_and_packing() {
    use burn_tensor::quantization::QuantizationParameters;
    let stream = test_stream();
    stream.executes(|| {
        let device = burn_tensor::Device::default();
        let scheme = row_scheme().with_levels([BlockScale::per_tensor(ScaleDtype::F32)]);
        let input = || TestTensor::<1>::from_data([-127., 0.75, 8., 2.], (&device, DType::F32));
        let writes = inspect_trace_writes(stream);
        let stored = input().mul_scalar(1.0).quantize_dynamic(&scheme);
        device.sync().unwrap();
        assert_eq!(writes(), [TraceWrites::External(0)]);
        assert_eq!(
            stored.dequantize().into_data().iter::<f32>().nth(1),
            Some(1.)
        );

        // Explicit scales stay explicit even when they reproduce the default calibration.
        for (factor, expected) in [(2., 1.), (4., 0.)] {
            let input = input();
            device.sync().unwrap();
            let writes = inspect_trace_writes(stream);
            let moment = input.mul_scalar(1.0);
            let scales = moment.clone().max_abs().mul_scalar(factor).div_scalar(254.);
            let stored = moment.quantize(
                &scheme,
                QuantizationParameters {
                    scales,
                    coarser: None,
                },
            );
            let data = stored.dequantize().into_data();
            assert_eq!(data.iter::<f32>().nth(1).unwrap(), expected);
            assert!(
                writes()
                    .iter()
                    .all(|w| matches!(w, TraceWrites::Ordinary(_)))
            );
        }
    });
}

#[test]
fn packed_update_spans_multiple_words_per_unit() {
    let stream = test_stream();
    stream.executes(|| {
        let device = burn_tensor::Device::default();

        let input = |sign: f32| {
            let data = (0..2056)
                .map(|i| {
                    let x = if i % 1028 == 1027 {
                        -255.0
                    } else {
                        (i % 193) as f32 - 96.
                    };
                    sign * x * if i < 1028 { 1.0 } else { 4.0 }
                })
                .collect();
            TestTensor::<2>::from_data(TensorData::new(data, [2, 1028]), (&device, DType::F32))
        };
        for store in [QuantStore::PackedU32(0), QuantStore::Native] {
            let scheme = row_scheme().with_value(QuantValue::Q8F).with_store(store);
            if store == QuantStore::Native && !device.supports_dtype(DType::QFloat(scheme)) {
                continue;
            }
            let expected = input(-1.).quantize_dynamic(&scheme).into_data();
            let writes = inspect_trace_writes(stream);
            let packed = input(1.).neg().quantize_dynamic(&scheme).into_data();
            let launches = writes();
            if let Some(caps) = device.capabilities() {
                let hw = &caps.properties.hardware;
                if hw.max_units_per_cube.min(hw.max_cube_dim.0) >= 256 {
                    assert_eq!(launches, [TraceWrites::External(0)]);
                }
            }
            assert_eq!(packed.as_bytes(), expected.as_bytes());
        }
    });
}

#[test]
fn oversized_rows_replay_the_fused_producer_before_packing() {
    let stream = test_stream();
    stream.executes(|| {
        let device = burn_tensor::Device::default();
        // The same relative shape goes from one packed word to more than
        // 32 words per unit, beyond the packed kernel's private storage limit.
        for (width, expected) in [
            (4, TraceWrites::External(0)),
            (32_772, TraceWrites::Ordinary(1)),
        ] {
            let data = |pattern: [f32; 4]| {
                TestTensor::<2>::from_data(
                    TensorData::new(pattern.repeat(2 * width / pattern.len()), [2, width]),
                    (&device, DType::F32),
                )
            };
            let reference = data([-254., 6., 10., 2.])
                .quantize_dynamic(&row_scheme())
                .into_data();
            let input = data([-128., 2., 4., 0.]);
            device.sync().unwrap();
            let writes = inspect_trace_writes(stream);
            let packed = input
                .add_scalar(1.)
                .mul_scalar(2.)
                .quantize_dynamic(&row_scheme());
            device.sync().unwrap();
            assert_eq!(writes(), [expected]);
            assert_eq!(packed.into_data().as_bytes(), reference.as_bytes());
        }
    });
}

#[test]
fn a_different_second_scheme_keeps_the_first_packed_store() {
    let stream = test_stream();
    stream.executes(|| {
        let device = burn_tensor::Device::default();
        let tensor_scheme = row_scheme().with_levels([BlockScale::per_tensor(ScaleDtype::F32)]);
        let data = [[-127., 4., 6., 0.], [254., -8., 10., 0.]];
        let input = TestTensor::<2>::from_data(data, (&device, DType::F32));
        device.sync().unwrap();
        let writes = inspect_trace_writes(stream);
        let first = input.neg();
        let second = first.clone().mul_scalar(2.);
        let rows = first.quantize_dynamic(&row_scheme());
        let tensor = second.quantize_dynamic(&tensor_scheme);
        device.sync().unwrap();
        // The producer packs the first output and writes the second for its own calibration.
        assert_eq!(writes(), [TraceWrites::External(1)]);
        for (packed, factor, scheme) in [(rows, -1., row_scheme()), (tensor, -2., tensor_scheme)] {
            let reference = TestTensor::<2>::from_data(
                data.map(|row| row.map(|x| x * factor)),
                (&device, DType::F32),
            )
            .quantize_dynamic(&scheme);
            assert_eq!(
                packed.into_data().as_bytes(),
                reference.into_data().as_bytes()
            );
        }
    });
}

#[test]
fn rectangular_blocks_leave_the_producer_to_elementwise_fusion() {
    let stream = test_stream();
    stream.executes(|| {
        let device = burn_tensor::Device::default();
        let scheme = row_scheme().with_levels([BlockScale::per_block([2, 4], ScaleDtype::F32)]);
        let data = |x| TestTensor::<2>::from_data([[x; 8]; 4], (&device, DType::F32));
        let expected = data(6.).quantize_dynamic(&scheme).into_data();
        let input = data(2.);
        device.sync().unwrap();
        let inspector = FusionInspector::install(stream);
        let packed = input
            .add_scalar(1.)
            .mul_scalar(2.)
            .quantize_dynamic(&scheme);
        device.sync().unwrap();
        let reports = inspector.drain();
        let mut fused = reports.iter().flat_map(|report| report.fused_blocks());
        let producer = fused.next().expect("fused producer");
        assert_eq!(producer.fuser_name(), Some("ElementWise"), "{reports:#?}");
        assert_eq!(producer.operations.len(), 2);
        assert_eq!(packed.into_data().as_bytes(), expected.as_bytes());
    });
}

#[test]
fn quantization_preserves_a_retained_float_moment() {
    test_stream().executes(|| {
        let device = burn_tensor::Device::default();
        let input = TestTensor::<2>::from_data([[254., 7.25, -6., 3.]], (&device, DType::F32));
        let moment = input.mul_scalar(0.5);
        let packed = moment.clone().quantize_dynamic(&row_scheme());
        assert_eq!(
            packed.dequantize().into_data().iter::<f32>().nth(1),
            Some(4.)
        );
        assert_eq!(moment.into_data().iter::<f32>().nth(1), Some(3.625));
    });
}
