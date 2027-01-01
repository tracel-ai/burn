use burn::tensor::Device;
use time_series_forecasting::training;

static ARTIFACT_DIR: &str = "/tmp/burn-example-time-series-forecasting";

#[cfg(feature = "flex")]
mod flex {
    use burn::tensor::Device;

    pub fn run() {
        super::run(Device::flex());
    }
}

#[cfg(feature = "wgpu")]
mod wgpu {
    use burn::tensor::{Device, DeviceKind};

    pub fn run() {
        super::run(Device::wgpu(DeviceKind::DefaultDevice));
    }
}

/// Train a forecasting model on a synthetic time series.
pub fn run(device: Device) {
    training::run(ARTIFACT_DIR, device);
}

fn main() {
    #[cfg(feature = "flex")]
    flex::run();
    #[cfg(feature = "wgpu")]
    wgpu::run();
}
