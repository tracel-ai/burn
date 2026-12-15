//! Regression coverage for opt-in deterministic float index updates.

use burn_tensor::{DType, Device, IndexingUpdateOp, Int, Tensor, TensorData};

const SLOTS: usize = 23;
const WIDTH: usize = 48;
const ROWS: usize = 4096;
const HALF_ROWS: usize = 512;

fn accumulated(device: &Device, values: Vec<f32>, rows: usize) -> Tensor<2> {
    let indices: Vec<i64> = (0..rows)
        .map(|row| ((row * 17 + (row * row) % SLOTS) % SLOTS) as i64)
        .collect();
    let indices = Tensor::<1, Int>::from_ints(indices.as_slice(), device);
    let values = Tensor::<1>::from_data(values.as_slice(), device).reshape([rows, WIDTH]);

    Tensor::<2>::zeros([SLOTS, WIDTH], device).select_assign(
        0,
        indices,
        values,
        IndexingUpdateOp::Add,
    )
}

fn f32_values() -> Vec<f32> {
    let mut values = Vec::with_capacity(ROWS * WIDTH);
    for row in 0..ROWS {
        for column in 0..WIDTH {
            let scale = match (row * 7 + column * 13) % 7 {
                0 => 1e-4,
                1 => 1.0,
                2 => 1e3,
                3 => 1e-2,
                4 => 1e2,
                5 => 1e-1,
                _ => 1e4,
            };
            values.push(((row * 37 + column * 11) as f32 * 0.001).sin() * scale);
        }
    }
    values
}

fn half_values() -> Vec<f32> {
    let mut values = Vec::with_capacity(HALF_ROWS * WIDTH);
    for row in 0..HALF_ROWS {
        for column in 0..WIDTH {
            let scale = match (row * 7 + column * 13) % 5 {
                0 => 1e-2,
                1 => 1.0,
                2 => 1e2,
                3 => 1e-1,
                _ => 1e1,
            };
            values.push(((row * 37 + column * 11) as f32 * 0.001).sin() * scale);
        }
    }
    values
}

#[test]
fn deterministic_index_updates_keep_duplicate_accumulation_bit_identical() {
    unsafe { std::env::set_var("BURN_DETERMINISTIC_INDEX_UPDATES", "1") };

    let device = Device::default();
    let values = f32_values();
    let first = accumulated(&device, values.clone(), ROWS).to_data();
    let second = accumulated(&device, values, ROWS).to_data();

    first.assert_eq(&second, true);
}

#[test]
fn deterministic_index_updates_preserve_half_accumulation() {
    unsafe { std::env::set_var("BURN_DETERMINISTIC_INDEX_UPDATES", "1") };

    let device = Device::default();
    for dtype in [DType::F16, DType::BF16] {
        if !device.supports_dtype(dtype) {
            continue;
        }

        let half_data = TensorData::new(half_values(), [HALF_ROWS * WIDTH]).convert_dtype(dtype);
        let half_f32_data = half_data.clone().convert_dtype(DType::F32);
        let reference_values: Vec<f32> = half_f32_data.clone().try_into_vec().unwrap();
        let expected = accumulated(&device, reference_values, HALF_ROWS)
            .cast(dtype)
            .cast(DType::F32)
            .to_data();

        let indices: Vec<i64> = (0..HALF_ROWS)
            .map(|row| ((row * 17 + (row * row) % SLOTS) % SLOTS) as i64)
            .collect();
        let indices = Tensor::<1, Int>::from_ints(indices.as_slice(), &device);
        let values =
            Tensor::<1>::from_data(half_data, (&device, dtype)).reshape([HALF_ROWS, WIDTH]);
        let zeros = Tensor::<2>::zeros([SLOTS, WIDTH], &device).cast(dtype);
        let actual = zeros
            .select_assign(0, indices, values, IndexingUpdateOp::Add)
            .cast(DType::F32)
            .to_data();

        actual.assert_eq(&expected, true);
    }
}
