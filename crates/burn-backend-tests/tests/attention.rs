//! Shared attention tests. Float inputs carry their dtype explicitly so both
//! precisions can run concurrently on the same device.
#![allow(clippy::duplicate_mod)]

use burn_tensor::{Element, TensorCreationOptions};

type FloatElem = f32;
type IntElem = i32;

#[path = "common/backend.rs"]
mod backend;

fn float_options<E: Element>() -> TensorCreationOptions {
    TensorCreationOptions::default().with_dtype(E::dtype())
}

// Instantiate the same gradient checks with and without checkpointing.
macro_rules! backward_tests {
    () => {
        fn autodiff_device() -> burn_tensor::Device {
            burn_tensor::Device::default().autodiff()
        }

        mod backward;

        #[path = "."]
        mod checkpointing {
            use super::FloatElem;

            fn autodiff_device() -> burn_tensor::Device {
                super::autodiff_device().gradient_checkpointing()
            }

            mod backward;
        }
    };
}

#[path = "attention"]
mod f32 {
    use super::FloatElem;

    mod broadcast_mask;
    mod cache;
    mod forward;
    // The fallback's masking epsilon is too large for F16.
    mod masking;
    #[cfg(any(feature = "flex", feature = "cube"))]
    mod regressions;

    backward_tests!();
}

#[cfg(any(
    feature = "vulkan",
    feature = "cuda",
    feature = "rocm",
    feature = "wgpu-msl",
    feature = "metal",
    feature = "flex"
))]
#[path = "attention"]
mod f16 {
    use burn_tensor::f16 as FloatElem;
    mod cache;
    mod forward;
    // CubeCL F16 applies a broadcast mask only to the first head (#4778).
    #[cfg(not(feature = "cube"))]
    mod broadcast_mask;

    #[cfg(any(
        feature = "vulkan",
        feature = "cuda",
        feature = "rocm",
        feature = "wgpu-msl",
        feature = "metal"
    ))]
    backward_tests!();
}
