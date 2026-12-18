use burn_tensor::Element;
use ctor::ctor;

// Re-export
use super::{FloatElem, IntElem};

#[ctor(unsafe)]
fn init_device_settings() {
    #[cfg(all(
        feature = "cube",
        feature = "shared-environment",
        not(target_family = "wasm")
    ))]
    {
        use cubek::cubecl::config::{CubeClRuntimeConfig, RuntimeConfig};

        let mut config = CubeClRuntimeConfig::from_current_dir().override_from_env();
        // These tests must exercise the tuning path even if another binary saw the same key.
        if matches!(env!("CARGO_CRATE_NAME"), "gather_tune" | "execution_mode") {
            config.autotune.disable_cache = true;
        }
        // CUDA can also reuse artifacts by generated source across different executables.
        if cfg!(feature = "cuda") {
            config.compilation.cache = true;
        }
        CubeClRuntimeConfig::set(config);
    }

    let mut device = burn_tensor::Device::default();
    device
        .configure(
            burn_tensor::DeviceConfig::default()
                .float_dtype(<FloatElem as Element>::dtype())
                .int_dtype(<IntElem as Element>::dtype()),
        )
        .unwrap();

    // Populate the throughput cache before any test can elect an attention kernel.
    #[cfg(feature = "vulkan")]
    if env!("CARGO_CRATE_NAME") == "attention"
        && std::env::var("BURN_TEST_MEASURE_PEAKS").as_deref() == Ok("1")
    {
        let start = std::time::Instant::now();
        eprintln!("Measuring device peaks before Vulkan attention tests");
        device.measure_device_peaks();
        eprintln!("Device peak measurement took {:.2?}", start.elapsed());
    }
}

/// Collection of types used across tests
#[allow(unused)]
pub mod prelude {
    pub use burn_tensor::Tensor;

    use super::*;
    pub type TestTensor<const D: usize> = Tensor<D>;
    pub type TestTensorInt<const D: usize> = Tensor<D, burn_tensor::Int>;
    pub type TestTensorBool<const D: usize> = Tensor<D, burn_tensor::Bool>;
}

#[allow(unused)]
pub use prelude::*;
