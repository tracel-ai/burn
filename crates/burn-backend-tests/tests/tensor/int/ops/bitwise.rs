use super::*;
use burn_tensor::{DType, IntDType, TensorData};

#[test]
fn should_apply_bitwise_and_2d() {
    let tensor_1 = TestTensorInt::<2>::from([[3, 4, 5], [9, 3, 8]]);
    let tensor_2 = TestTensorInt::from([[6, 7, 8], [9, 10, 15]]);

    let output = tensor_1.bitwise_and(tensor_2);

    output
        .into_data()
        .assert_eq(&TensorData::from([[2, 4, 0], [9, 2, 8]]), false);
}

#[test]
fn should_apply_bitwise_and_1d() {
    let tensor_1 = TestTensorInt::<1>::from([13, 7]);
    let tensor_2 = TestTensorInt::from([11, 3]);

    let output = tensor_1.bitwise_and(tensor_2);

    output
        .into_data()
        .assert_eq(&TensorData::from([9, 3]), false);
}

#[test]
fn should_apply_bitwise_and_scalar_2d() {
    let tensor_1 = TestTensorInt::<2>::from([[3, 4, 5], [9, 3, 8]]);
    let scalar = 5;

    let output = tensor_1.bitwise_and_scalar(scalar);

    output
        .into_data()
        .assert_eq(&TensorData::from([[1, 4, 5], [1, 1, 0]]), false);
}

#[test]
fn should_apply_bitwise_not_2d() {
    let tensor_1 = TestTensorInt::<2>::from([[3, 4, 5], [9, 3, 8]]);

    let output = tensor_1.bitwise_not();

    output
        .into_data()
        .assert_eq(&TensorData::from([[-4, -5, -6], [-10, -4, -9]]), false);
}

#[test]
fn should_apply_bitwise_or_scalar_2d() {
    let tensor_1 = TestTensorInt::<2>::from([[3, 4, 5], [9, 3, 8]]);
    let scalar = 5;

    let output = tensor_1.bitwise_or_scalar(scalar);

    output
        .into_data()
        .assert_eq(&TensorData::from([[7, 5, 5], [13, 7, 13]]), false);
}

#[test]
fn should_apply_bitwise_or_2d() {
    let tensor_1 = TestTensorInt::<2>::from([[3, 4, 5], [9, 3, 8]]);
    let tensor_2 = TestTensorInt::from([[6, 7, 8], [9, 10, 15]]);

    let output = tensor_1.bitwise_or(tensor_2);

    output
        .into_data()
        .assert_eq(&TensorData::from([[7, 7, 13], [9, 11, 15]]), false);
}

#[test]
fn should_apply_bitwise_or_1d() {
    let tensor_1 = TestTensorInt::<1>::from([13, 7]);
    let tensor_2 = TestTensorInt::from([11, 3]);

    let output = tensor_1.bitwise_or(tensor_2);

    output
        .into_data()
        .assert_eq(&TensorData::from([15, 7]), false);
}

#[test]
fn should_apply_bitwise_xor_scalar_2d() {
    let tensor_1 = TestTensorInt::<2>::from([[3, 4, 5], [9, 3, 8]]);
    let scalar = 5;

    let output = tensor_1.bitwise_xor_scalar(scalar);

    output
        .into_data()
        .assert_eq(&TensorData::from([[6, 1, 0], [12, 6, 13]]), false);
}

#[test]
fn should_apply_bitwise_xor_2d() {
    let tensor_1 = TestTensorInt::<2>::from([[3, 4, 5], [9, 3, 8]]);
    let tensor_2 = TestTensorInt::from([[6, 7, 8], [9, 10, 15]]);

    let output = tensor_1.bitwise_xor(tensor_2);

    output
        .into_data()
        .assert_eq(&TensorData::from([[5, 3, 13], [0, 9, 7]]), false);
}

#[test]
fn should_apply_bitwise_xor_1d() {
    let tensor_1 = TestTensorInt::<1>::from([13, 7]);
    let tensor_2 = TestTensorInt::from([11, 3]);

    let output = tensor_1.bitwise_xor(tensor_2);

    output
        .into_data()
        .assert_eq(&TensorData::from([6, 4]), false);
}

#[test]
fn should_apply_bitwise_left_shift_2d() {
    if (IntElem::MAX as u32) < 512 {
        return;
    }

    let tensor_1 = TestTensorInt::<2>::from([[3, 4, 5], [9, 3, 8]]);
    let tensor_2 = TestTensorInt::from([[1, 2, 3], [4, 5, 6]]);

    let output = tensor_1.bitwise_left_shift(tensor_2);

    output
        .into_data()
        .assert_eq(&TensorData::from([[6, 16, 40], [144, 96, 512]]), false);
}

#[test]
fn should_apply_bitwise_left_shift_scalar_2d() {
    let tensor_1 = TestTensorInt::<2>::from([[3, 4, 5], [9, 3, 8]]);
    let scalar = 2;

    let output = tensor_1.bitwise_left_shift_scalar(scalar);

    output
        .into_data()
        .assert_eq(&TensorData::from([[12, 16, 20], [36, 12, 32]]), false);
}

#[test]
fn should_apply_bitwise_right_shift_2d() {
    let tensor_1 = TestTensorInt::<2>::from([[3, 4, 5], [9, 3, 8]]);
    let tensor_2 = TestTensorInt::from([[1, 2, 3], [4, 5, 6]]);

    let output = tensor_1.bitwise_right_shift(tensor_2);

    output
        .into_data()
        .assert_eq(&TensorData::from([[1, 1, 0], [0, 0, 0]]), false);
}

#[test]
fn should_apply_bitwise_right_shift_scalar_2d() {
    let tensor_1 = TestTensorInt::<2>::from([[3, 4, 5], [9, 3, 8]]);
    let scalar = 2;

    let output = tensor_1.bitwise_right_shift_scalar(scalar);

    output
        .into_data()
        .assert_eq(&TensorData::from([[0, 1, 1], [2, 0, 2]]), false);
}

#[test]
fn should_sign_extend_bitwise_right_shift() {
    let device = Default::default();

    for (dtype, width, min, max) in [
        (IntDType::I8, 8, i8::MIN as i64, i8::MAX as i64),
        (IntDType::I16, 16, i16::MIN as i64, i16::MAX as i64),
        (IntDType::I32, 32, i32::MIN as i64, i32::MAX as i64),
        (IntDType::I64, 64, i64::MIN, i64::MAX),
    ] {
        let dtype = DType::from(dtype);
        if !TestTensorInt::<1>::zeros([1], &device)
            .device()
            .supports_dtype(dtype)
        {
            continue;
        }

        // Long enough to go through the vectorized kernel path.
        let values = [1, -1, -16, -7, min, max, min, -1].repeat(4);
        let amounts = [5, 5, 2, 1, width - 1, width - 2, 0, width - 1].repeat(4);
        let expected = [0, -1, -4, -4, -1, 1, min, -1].repeat(4);
        let input =
            TestTensorInt::<1>::from_data(TensorData::from(values.as_slice()), (&device, dtype));
        let rhs =
            TestTensorInt::<1>::from_data(TensorData::from(amounts.as_slice()), (&device, dtype));

        input
            .clone()
            .bitwise_right_shift(rhs)
            .into_data()
            .assert_eq(&TensorData::from(expected.as_slice()), false);

        for amount in [0, 1, 5, width - 1] {
            let expected: Vec<i64> = values.iter().map(|v| v >> amount).collect();
            input
                .clone()
                .bitwise_right_shift_scalar(amount)
                .into_data()
                .assert_eq(&TensorData::from(expected.as_slice()), false);
        }
    }
}
