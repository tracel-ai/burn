use burn::{
    data::{
        dataloader::batcher::Batcher,
        dataset::{Dataset, DatasetError},
    },
    prelude::*,
};

/// Number of past values used to predict the next one.
pub const WINDOW_SIZE: usize = 24;

/// Total number of points in the synthetic series.
const SERIES_LEN: usize = 2_400;

/// Fraction of windows kept for validation (the most recent ones).
const VALID_FRACTION: f32 = 0.2;

/// One training sample: a window of past values and the next value.
#[derive(Clone, Debug)]
pub struct WindowItem {
    pub window: [f32; WINDOW_SIZE],
    pub target: f32,
}

/// Deterministic synthetic series: trend + two seasonal waves + small noise.
///
/// The noise comes from a simple LCG so the example needs no dataset
/// download and produces the same series on every run.
pub fn synthetic_series(len: usize) -> Vec<f32> {
    let mut state: u64 = 0x2545_F491_4F6C_DD1D;
    let mut noise = move || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 33) as f32 / (1u64 << 31) as f32 - 0.5) * 0.1
    };

    (0..len)
        .map(|t| {
            let t = t as f32;
            let trend = 0.002 * t;
            let daily = (2.0 * core::f32::consts::PI * t / 24.0).sin();
            let weekly = 0.5 * (2.0 * core::f32::consts::PI * t / 168.0).sin();
            trend + daily + weekly + noise()
        })
        .collect()
}

/// Sliding windows over the synthetic series, split chronologically so
/// validation windows are always more recent than training windows.
pub struct WindowDataset {
    items: Vec<WindowItem>,
}

impl WindowDataset {
    pub fn train() -> Self {
        Self::split(true)
    }

    pub fn validation() -> Self {
        Self::split(false)
    }

    fn split(train: bool) -> Self {
        let series = synthetic_series(SERIES_LEN);
        let windows: Vec<WindowItem> = series
            .windows(WINDOW_SIZE + 1)
            .map(|w| {
                let mut window = [0.0f32; WINDOW_SIZE];
                window.copy_from_slice(&w[..WINDOW_SIZE]);
                WindowItem {
                    window,
                    target: w[WINDOW_SIZE],
                }
            })
            .collect();

        let split_at = ((windows.len() as f32) * (1.0 - VALID_FRACTION)) as usize;
        let items = if train {
            windows[..split_at].to_vec()
        } else {
            windows[split_at..].to_vec()
        };

        Self { items }
    }
}

impl Dataset<WindowItem> for WindowDataset {
    fn get(&self, index: usize) -> Result<WindowItem, DatasetError> {
        self.items.get(index).cloned().ok_or_else(|| {
            DatasetError::new(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "index out of bounds",
            ))
        })
    }

    fn len(&self) -> usize {
        self.items.len()
    }
}

#[derive(Clone, Debug)]
pub struct WindowBatcher;

#[derive(Clone, Debug)]
pub struct WindowBatch {
    pub inputs: Tensor<2>,
    pub targets: Tensor<1>,
}

impl Batcher<WindowItem, WindowBatch> for WindowBatcher {
    fn batch(&self, items: Vec<WindowItem>, device: &Device) -> WindowBatch {
        let inputs = items
            .iter()
            .map(|item| Tensor::<1>::from_floats(item.window, device).unsqueeze())
            .collect();
        let inputs = Tensor::cat(inputs, 0);

        let targets = items
            .iter()
            .map(|item| Tensor::<1>::from_floats([item.target], device))
            .collect();
        let targets = Tensor::cat(targets, 0);

        WindowBatch { inputs, targets }
    }
}

/// RMSE of the naive forecast "next value = last observed value" on the
/// validation split, as a baseline the model should beat.
pub fn naive_baseline_rmse() -> f32 {
    let dataset = WindowDataset::validation();
    let mut squared_error = 0.0f32;
    for i in 0..dataset.len() {
        let item = dataset.get(i).expect("index within dataset");
        let error = item.window[WINDOW_SIZE - 1] - item.target;
        squared_error += error * error;
    }
    (squared_error / dataset.len() as f32).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn series_is_deterministic() {
        assert_eq!(synthetic_series(100), synthetic_series(100));
    }

    #[test]
    fn windows_have_expected_shape() {
        let dataset = WindowDataset::train();
        let item = dataset.get(0).unwrap();
        assert_eq!(item.window.len(), WINDOW_SIZE);
        assert!(dataset.len() > WindowDataset::validation().len());
    }

    #[test]
    fn naive_baseline_is_finite() {
        let rmse = naive_baseline_rmse();
        assert!(rmse.is_finite() && rmse > 0.0);
    }
}
