use super::qtensor::*;
use super::*;
use burn_tensor::Tolerance;
use burn_tensor::quantization::{BlockScale, QuantScheme, QuantStore, QuantValue, ScaleDtype};
use burn_tensor::{DType, TensorData};

#[test]
#[ignore]
fn test_matmul_vectors() {
    let tensor_1 = QTensor::<2>::int8([[1.0, 2.0, 3.0, 6.35]]);
    let tensor_2 = QTensor::<2>::int8([[12.7], [4.0], [5.0], [1.0]]);

    let tensor_3 = tensor_1.matmul(tensor_2);

    let expected = TensorData::from([[42.05]]);
    tensor_3
        .into_data()
        .assert_approx_eq::<FloatElem>(&expected, Tolerance::relative(2e-2));
}

#[test]
#[ignore]
fn test_matmul_2d() {
    let tensor_1 = QTensor::<2>::int8([[1.0, 6.35], [2.0, 3.0], [1.0, 3.0]]);
    let tensor_2 = QTensor::<2>::int8([[4.0, 8.0, 12.7], [2.0, 3.0, 6.0]]);
    let tensor_3 = tensor_1.matmul(tensor_2);

    let expected = TensorData::from([[16.7, 27.05, 50.8], [14., 25., 43.4], [10., 17., 30.7]]);
    tensor_3
        .into_data()
        .assert_approx_eq::<FloatElem>(&expected, Tolerance::relative(2e-2));
}

#[test]
fn test_matmul_2d_aligned() {
    let tensor_1 = QTensor::<2>::int8([
        [1.0, 2.0, 3.0, 4.0],
        [5.0, 6.0, 7.0, 8.0],
        [9.0, 10.0, 11.0, 12.0],
    ]);
    let tensor_2 = QTensor::<2>::int8([
        [2.0, 0.0, 1.0, 0.0],
        [1.0, 2.0, 0.0, 0.0],
        [0.0, 1.0, 2.0, 0.0],
        [1.0, 0.0, 0.0, 1.0],
    ]);
    let tensor_3 = tensor_1.matmul(tensor_2);

    let expected = TensorData::from([
        [8.0, 7.0, 7.0, 4.0],
        [24.0, 19.0, 19.0, 8.0],
        [40.0, 31.0, 31.0, 12.0],
    ]);
    tensor_3
        .into_data()
        .assert_approx_eq::<FloatElem>(&expected, Tolerance::relative(2e-2));
}

#[test]
fn test_matmul_2d_aligned_fused() {
    let tensor_1 = QTensor::<2>::int8([
        [1.0, 2.0, 3.0, 4.0],
        [5.0, 6.0, 7.0, 8.0],
        [9.0, 10.0, 11.0, 12.0],
    ]);
    let tensor_2 = QTensor::<2>::int8([
        [2.0, 0.0, 1.0, 0.0],
        [1.0, 2.0, 0.0, 0.0],
        [0.0, 1.0, 2.0, 0.0],
        [1.0, 0.0, 0.0, 1.0],
    ]);
    let tensor_3 = tensor_1.matmul(tensor_2);
    let tensor_4 = tensor_3 / 2.0;

    let expected = TensorData::from([
        [4.0, 3.5, 3.5, 2.0],
        [12.0, 9.5, 9.5, 4.0],
        [20.0, 15.5, 15.5, 6.0],
    ]);
    tensor_4
        .into_data()
        .assert_approx_eq::<FloatElem>(&expected, Tolerance::relative(2e-2));
}

#[test]
#[ignore]
fn test_matmul_3d() {
    let tensor_1 = QTensor::<3>::int8([[[1.0, 6.35], [2.0, 3.0]]]);
    let tensor_2 = QTensor::<3>::int8([[[12.7, 4.0], [2.0, 3.0]]]);

    let tensor_3 = tensor_1.matmul(tensor_2);

    let expected = TensorData::from([[[25.4, 23.05], [31.4, 17.0]]]);
    tensor_3
        .into_data()
        .assert_approx_eq::<FloatElem>(&expected, Tolerance::relative(2e-2));
}

#[test]
#[ignore]
fn test_matmul_broadcast_4d() {
    let tensor_1 = QTensor::<4>::int8([[[[1.0, 7.0], [2.0, 3.0]]], [[[2.0, 5.0], [6.0, 3.0]]]]);
    let tensor_2 = QTensor::<4>::int8([[[[9.0, 8.0], [1.0, 4.0]], [[2.0, 7.0], [3.0, 5.0]]]]);

    // [2, 1, 2, 2] @ [1, 2, 2, 2] -> [2, 2, 2, 2]
    let tensor_3 = tensor_1.matmul(tensor_2);
    let expected = TensorData::from([
        [[[16.0, 36.0], [21.0, 28.0]], [[23.0, 42.0], [13.0, 29.0]]],
        [[[23.0, 36.0], [57.0, 60.0]], [[19.0, 39.0], [21.0, 57.0]]],
    ]);

    tensor_3
        .into_data()
        .assert_approx_eq::<FloatElem>(&expected, Tolerance::relative(2e-2));
}

#[test]
#[ignore]
fn test_matmul_broadcast() {
    let tensor_1 = QTensor::<3>::int8([[[1.0, 7.0], [2.0, 3.0]]]);
    let tensor_2 = QTensor::<3>::int8([[[4.0, 7.0], [2.0, 3.0]], [[2.0, 5.0], [6.0, 3.0]]]);

    let tensor_3 = tensor_1.matmul(tensor_2);
    let expected = TensorData::from([[[18.0, 28.0], [14.0, 23.0]], [[44.0, 26.0], [22.0, 19.0]]]);

    tensor_3
        .into_data()
        .assert_approx_eq::<FloatElem>(&expected, Tolerance::relative(2e-2));
}

#[test]
#[should_panic]
fn should_panic_when_inner_dimensions_are_not_equal() {
    let tensor_1 = QTensor::<2>::int8([[3., 3.], [4., 4.], [5., 5.], [6., 6.]]);
    let tensor_2 = QTensor::<2>::int8([[1., 2., 3., 4.], [1., 2., 3., 4.], [1., 2., 3., 4.]]);

    let _ = tensor_1.matmul(tensor_2);
}

#[test]
fn test_matmul_lhs_float_rhs_quantized() {
    // Simulates a typical workflow with linear layers (e.g., transformers), where the rhs
    // represents the weights. The lhs might be a float if a previous operation did not propagate
    // the quantization. We still want to perform an efficient matmul with quantized weights.
    let tensor_1 = TestTensor::<2>::from([
        [1.0, 6.35, 2.0, 3.0],
        [2.0, 3.0, 4.0, 5.0],
        [1.0, 3.0, 5.0, 7.0],
    ]);
    let tensor_2 = QTensor::<2>::int8([
        [4.0, 8.0, 12.7, 1.6],
        [2.0, 3.0, 6.0, 4.0],
        [1.0, 5.0, 9.0, 2.5],
        [3.0, 7.0, 11.0, 0.5],
    ]);
    let tensor_3 = tensor_1.matmul(tensor_2);

    let expected = TensorData::from([
        [27.7, 58.05, 101.8, 33.5],
        [33., 80., 134.4, 27.7],
        [36., 91., 152.7, 29.6],
    ]);
    let output = tensor_3.into_data();
    output.assert_approx_eq::<FloatElem>(&expected, Tolerance::default());

    // Default quantization scheme does not propagate quantization with matmul
    assert!(output.dtype().is_float());
}

#[test]
fn test_matmul_lhs_quantized_rhs_float() {
    // Mirror of test_matmul_lhs_float_rhs_quantized: pins the symmetric
    // (QFloat, Float) arm of the q_matmul dispatch so a future split of the
    // collapsed match arm cannot regress one direction silently. Uses the
    // relative tolerance shared by the other quantized matmul tests in this
    // file because the lhs dynamic range here is smaller than the rhs in the
    // sibling test, so int8 noise dominates the result more.
    let tensor_1 = QTensor::<2>::int8([
        [1.0, 6.35, 2.0, 3.0],
        [2.0, 3.0, 4.0, 5.0],
        [1.0, 3.0, 5.0, 7.0],
    ]);
    let tensor_2 = TestTensor::<2>::from([
        [4.0, 8.0, 12.7, 1.6],
        [2.0, 3.0, 6.0, 4.0],
        [1.0, 5.0, 9.0, 2.5],
        [3.0, 7.0, 11.0, 0.5],
    ]);
    let tensor_3 = tensor_1.matmul(tensor_2);

    let expected = TensorData::from([
        [27.7, 58.05, 101.8, 33.5],
        [33., 80., 134.4, 27.7],
        [36., 91., 152.7, 29.6],
    ]);
    let output = tensor_3.into_data();
    output.assert_approx_eq::<FloatElem>(&expected, Tolerance::relative(2e-2));

    // Default quantization scheme does not propagate quantization with matmul
    assert!(output.dtype().is_float());
}

#[test]
fn test_matmul_mixed_block_scale() {
    let tensor_1 = TestTensor::<2>::from([
        [1.0, 6.35, 2.0, 3.0],
        [2.0, 3.0, 4.0, 5.0],
        [1.0, 3.0, 5.0, 7.0],
    ]);
    let tensor_2 = QTensor::<2>::int8_block([
        [
            6.110, 4.0, 9.360, 7.850, 0.630, 1.770, 0.430, 7.550, 9.690, 3.560, 2.920, 9.130,
            3.390, 0.510, 1.620, 1.460,
        ],
        [
            6.140, 8.260, 5.660, 5.610, 7.070, 3.050, 9.890, 5.520, 1.350, 3.810, 5.630, 0.250,
            0.350, 8.860, 3.610, 6.240,
        ],
        [
            8.810, 4.620, 7.420, 8.110, 2.560, 4.710, 5.730, 8.980, 1.170, 6.090, 4.140, 3.610,
            4.960, 9.720, 5.710, 1.470,
        ],
        [
            2.260, 9.640, 6.320, 6.980, 9.860, 1.030, 8.340, 1.570, 4.140, 4.760, 4.590, 6.400,
            5.350, 1.430, 4.960, 1.180,
        ],
    ]);
    let tensor_3 = tensor_1.matmul(tensor_2);

    let expected = TensorData::from([
        [
            69.499, 94.611, 79.101, 80.633, 80.225, 33.647, 99.711, 65.272, 33.022, 54.213, 60.721,
            37.138, 31.582, 80.501, 50.843, 47.564,
        ],
        [
            77.180, 99.460, 96.980, 99.870, 82.010, 36.680, 95.150, 75.430, 48.810, 66.710, 62.240,
            65.450, 54.420, 73.630, 61.710, 33.420,
        ],
        [
            84.400, 119.360, 107.680, 114.090, 103.660, 41.680, 117.130, 80.0, 48.570, 78.760,
            72.640, 72.730, 66.690, 85.700, 75.720, 35.790,
        ],
    ]);
    let output = tensor_3.into_data();
    output.assert_approx_eq::<FloatElem>(&expected, Tolerance::permissive());

    // Default quantization scheme does not propagate quantization with matmul
    assert!(output.dtype().is_float());
}

/// A two-level rhs, its blocks under a per-tensor scale, is read as stored.
#[test]
fn should_matmul_two_level_rhs() {
    let device = Default::default();

    let lhs: TestTensor<2> = TestTensorInt::arange(0..256, &device)
        .float()
        .div_scalar(256.)
        .reshape([16, 16]);
    let rhs: TestTensor<2> = TestTensorInt::arange(0..256, &device)
        .float()
        .div_scalar(256.)
        .reshape([16, 16]);

    let scheme = device
        .settings()
        .quantization
        .scheme
        .with_value(QuantValue::Q8S)
        .with_levels([
            BlockScale::per_block([2, 16], ScaleDtype::F16),
            BlockScale::per_tensor(ScaleDtype::F32),
        ]);

    let quantized = rhs.quantize_dynamic(&scheme);
    let expected = lhs
        .clone()
        .matmul(quantized.clone().dequantize())
        .into_data();
    let actual = lhs.matmul(quantized).into_data();

    actual.assert_approx_eq::<FloatElem>(&expected, Tolerance::relative(1e-2));
}

// NVFP4 needs scalar FP8 scale storage, which WGSL lacks.
fn nvfp4_scheme(device: &burn_tensor::Device) -> Option<QuantScheme> {
    let scheme = device
        .settings()
        .quantization
        .scheme
        .with_value(QuantValue::E2M1)
        .with_levels([
            BlockScale::per_block([16], ScaleDtype::UE4M3),
            BlockScale::per_tensor(ScaleDtype::F32),
        ])
        .with_store(QuantStore::PackedU32(0));
    device
        .supports_dtype(DType::QFloat(scheme))
        .then_some(scheme)
}

/// An NVFP4 rhs (`e2m1` values under 16-wide `ue4m3` block scales and an `f32` per-tensor
/// scale), at one row and at many: the few-rows and the many-rows routines both read it.
#[test]
fn should_matmul_nvfp4_rhs() {
    let device = Default::default();
    let Some(scheme) = nvfp4_scheme(&device) else {
        return;
    };
    let rhs: TestTensor<2> = TestTensorInt::arange(0..64 * 32, &device)
        .float()
        .div_scalar(2048.)
        .reshape([64, 32]);
    let quantized = rhs.quantize_dynamic(&scheme);

    for rows in [1, 48] {
        let lhs: TestTensor<2> = TestTensorInt::arange(0..rows * 64, &device)
            .float()
            .div_scalar((rows * 64) as f32)
            .reshape([rows as usize, 64]);
        let expected = lhs
            .clone()
            .matmul(quantized.clone().dequantize())
            .into_data();
        let actual = lhs.matmul(quantized.clone()).into_data();

        actual.assert_approx_eq::<FloatElem>(&expected, Tolerance::relative(1e-2));
    }
}

/// A tied embedding as the vocabulary head reads it: `[n, k]` packed in NVFP4 along `k`, then
/// transposed to the `[k, n]` rhs, at one row and at many.
#[test]
fn should_matmul_nvfp4_transposed_rhs() {
    let device = Default::default();
    let Some(scheme) = nvfp4_scheme(&device) else {
        return;
    };
    let embedding: TestTensor<2> = TestTensorInt::arange(0..96 * 64, &device)
        .float()
        .div_scalar(6144.)
        .reshape([96, 64]);
    let head = embedding.quantize_dynamic(&scheme).transpose();

    for rows in [1, 48] {
        let lhs: TestTensor<2> = TestTensorInt::arange(0..rows * 64, &device)
            .float()
            .div_scalar((rows * 64) as f32)
            .reshape([rows as usize, 64]);
        let expected = lhs.clone().matmul(head.clone().dequantize()).into_data();
        let actual = lhs.matmul(head.clone()).into_data();

        actual.assert_approx_eq::<FloatElem>(&expected, Tolerance::relative(1e-2));
    }
}

/// Two inputs of 8-bit integers under blocks along the summed dimension, the weight stored `[n, k]`
/// and transposed, at few rows and at many: a kernel that multiplies the integers as they are
/// stored reads both.
#[test]
fn should_matmul_two_block_scaled_int8_inputs() {
    let device = burn_tensor::Device::default();
    let scheme = device
        .settings()
        .quantization
        .scheme
        .with_value(QuantValue::Q8S)
        .with_levels([BlockScale::per_block([32], ScaleDtype::F16)])
        .with_store(QuantStore::PackedU32(0));
    if !device.supports_dtype(DType::QFloat(scheme)) {
        return;
    }
    let quantized = |rows: usize, offset: f32| -> TestTensor<2> {
        TestTensorInt::arange(0..(rows * 64) as i64, &device)
            .float()
            .div_scalar((rows * 64) as f32)
            .sub_scalar(offset)
            .reshape([rows, 64])
            .quantize_dynamic(&scheme)
    };
    let weight = quantized(96, 0.25).transpose();

    for rows in [12, 48] {
        let lhs = quantized(rows, 0.);
        let expected = lhs
            .clone()
            .dequantize()
            .matmul(weight.clone().dequantize())
            .into_data();
        let actual = lhs.matmul(weight.clone()).into_data();

        actual
            .assert_approx_eq::<FloatElem>(&expected, Tolerance::relative(1e-2).set_absolute(1e-3));
    }
}

/// A matmul on a block-scaled rhs followed by an element-wise tail, which a fusing backend runs as
/// one kernel reading the rhs as stored.
#[test]
fn should_fuse_tail_of_block_scaled_matmul() {
    assert_fused_tail_matches_dequantized(|scheme| {
        scheme
            .with_value(QuantValue::Q8S)
            .with_levels([BlockScale::per_block([16], ScaleDtype::F32)])
    });
}

/// As [`should_fuse_tail_of_block_scaled_matmul`], the rhs scaled per block and per tensor.
#[test]
fn should_fuse_tail_of_two_level_matmul() {
    assert_fused_tail_matches_dequantized(|scheme| {
        scheme.with_value(QuantValue::Q8S).with_levels([
            BlockScale::per_block([2, 16], ScaleDtype::F16),
            BlockScale::per_tensor(ScaleDtype::F32),
        ])
    });
}

/// `(lhs · rhs + 1) / 2` on `rhs` quantized under the device's scheme as `scheme` sets it, against
/// the same on `rhs` dequantized.
fn assert_fused_tail_matches_dequantized(scheme: impl FnOnce(QuantScheme) -> QuantScheme) {
    let device = Default::default();
    let values = |offset: i64| -> TestTensor<2> {
        TestTensorInt::arange(offset..offset + 256, &device)
            .float()
            .div_scalar(256.)
            .reshape([16, 16])
    };
    let (lhs, rhs) = (values(0), values(64));
    let quantized = rhs.quantize_dynamic(&scheme(device.settings().quantization.scheme));
    let tail = |product: TestTensor<2>| product.add_scalar(1.).div_scalar(2.);

    let expected = tail(lhs.clone().matmul(quantized.clone().dequantize())).into_data();
    let actual = tail(lhs.matmul(quantized)).into_data();

    actual.assert_approx_eq::<FloatElem>(&expected, Tolerance::relative(1e-2));
}
