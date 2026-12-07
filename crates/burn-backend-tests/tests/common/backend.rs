use burn_tensor::{DType, Element};
use ctor::ctor;

// Re-export
use super::{FloatElem, IntElem};

#[ctor(unsafe)]
fn init_device_settings() {
    let mut device = burn_tensor::Device::default();
    let int_dtype = <IntElem as Element>::dtype();
    // The narrow-index tests skip devices without I8 support.
    if int_dtype == DType::I8 && !device.supports_dtype(int_dtype) {
        return;
    }
    device
        .configure(
            burn_tensor::DeviceConfig::default()
                .float_dtype(<FloatElem as Element>::dtype())
                .int_dtype(int_dtype),
        )
        .unwrap();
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
