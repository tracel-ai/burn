#![cfg_attr(not(feature = "std"), no_std)]
#![warn(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]
// Without a backend, generated dispatch bodies diverge and their arguments/imports
// are unused. Keep the API available for libraries that let consumers select a backend.
#![cfg_attr(
    not(backend_enabled),
    allow(
        unused_imports,
        unused_variables,
        unused_mut,
        unused_macros,
        unused_assignments,
        dead_code,
        irrefutable_let_patterns,
        unreachable_code
    )
)]

//! Burn multi-backend dispatch.
//!
//! # Available Backends
//!
//! The dispatch backend supports the following variants, each enabled via cargo features:
//!
//! | Backend    | Feature    | Description |
//! |------------|------------|-------------|
//! | `Cube`     | `cpu`, `cuda`, `metal`, `rocm`, `vulkan`, `webgpu`, `wgpu` | Every cubecl runtime. One backend: the features decide which runtimes are compiled in, and a tensor's device says which one it runs on |
//! | `Flex`     | `flex`     | Pure Rust CPU backend using `burn-flex` |
//! | `External` | `external` | In-process backend supplied by the application |
//! | `Remote`   | `remote`   | Devices hosted by another process or machine, through `burn-remote` |
//! | `Capture`  | `capture`  | Records operation graphs instead of executing them, through `burn-capture` |
//! | `ShardedCompute` | `shard` | Experimental: tensors split over several Cube or Flex devices, through `burn-shard` |
//! | `Autodiff` | `autodiff` | Autodiff-enabled backend (used in combination with any of the backends above) |
//!
//! **Note:** The features can be combined freely. The cubecl-backed ones all
//! select the same backend, so they share the one `DispatchDevice::Cube`
//! variant — enabling several compiles several runtimes in, and the device a
//! tensor carries is what picks between them.

#[macro_use]
mod macros;

/// Dispatch backend module.
pub mod backend;
/// Dispatch device module.
pub mod device;
#[cfg(all(feature = "capture", feature = "std"))]
#[doc(hidden)]
pub mod inference;
mod ops;
#[cfg(feature = "shard")]
mod shard;
/// Dispatch tensor module.
pub mod tensor;

/// The backend dispatch behind `burn::server::RemoteServer`. Not a user path.
#[doc(hidden)]
#[cfg(feature = "remote-server")]
pub mod remote_server;

pub use backend::*;
pub use device::*;
pub use tensor::*;

extern crate alloc;

// Keep backend-free dispatch types opaque to downstream crates. An actually empty
// enum makes every API accepting/returning a tensor appear unreachable there.
// The private field prevents construction without leaking uninhabitedness.
#[cfg(not(backend_enabled))]
#[doc(hidden)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NoBackend {
    never: core::convert::Infallible,
}

#[cfg(not(backend_enabled))]
impl NoBackend {
    pub(crate) fn unreachable(&self) -> ! {
        match self.never {}
    }
}

/// Backends and devices used.
pub mod backends {
    #[cfg(feature = "autodiff")]
    pub use burn_autodiff as autodiff;
    #[cfg(feature = "autodiff")]
    pub use burn_autodiff::Autodiff; // re-export for extensions

    /// The cubecl backend: CUDA, ROCm, Metal, Vulkan, WebGPU, wgpu and the CPU
    /// runtime are all this one type, and a tensor's device says which of them
    /// it runs on. The features still decide which runtimes are compiled in.
    #[cfg(cube_backend)]
    pub use burn_cubecl::Cube;

    #[cfg(feature = "flex")]
    pub use burn_flex as flex;
    #[cfg(feature = "flex")]
    pub use burn_flex::Flex;

    /// A backend that interprets Burn IR on an application-supplied device.
    #[cfg(feature = "external")]
    pub type External = burn_router::BackendRouter<burn_router::external::ExternalChannel>;

    /// Types for attaching an external backend.
    #[cfg(feature = "external")]
    pub mod external {
        pub use burn_ir::IrBackend;
        pub use burn_router::external::ExternalDeviceError;
    }

    #[cfg(feature = "remote")]
    pub use burn_remote::RemoteBackend as Remote;
    /// Router types used by the clients that `#[backend_extension]` generates.
    #[cfg(any(feature = "remote", feature = "shard"))]
    #[doc(hidden)]
    pub mod router_extension {
        pub use burn_router::{
            BackendRouter, CustomOpRegistry, HandlerSource, RouterChannel, RouterClient,
            RouterTensor,
        };
    }

    /// Public graph-capture API types.
    #[cfg(feature = "capture")]
    pub mod capture {
        pub use burn_capture::{
            CaptureBackend, CaptureError, CaptureScope, CaptureTensor, CapturedGraph,
            CompletedCaptureScope, IntoCaptureOutputs, TensorId,
        };
    }
    #[cfg(feature = "capture")]
    pub use burn_capture::CaptureBackend as Capture;

    #[cfg(feature = "shard")]
    pub use burn_shard::ShardBackend as ShardedCompute;
    #[cfg(feature = "shard")]
    pub use burn_shard::{ShardError, Sharding, ShardingError, Shards, ShardsError};
}

// Re-export devices

/// Backend devices.
pub mod devices {
    /// Wgpu initialization and interoperability types used by the device facade.
    #[cfg(feature = "wgpu")]
    pub mod wgpu {
        #[cfg(not(target_family = "wasm"))]
        pub use burn_cubecl::cubecl::wgpu::try_init_setup;
        pub use burn_cubecl::cubecl::wgpu::{
            AutoGraphicsApi, MemoryConfiguration, RuntimeOptions, WgpuBackend, WgpuDevice,
            WgpuInitError, WgpuSetup, try_init_device, try_init_setup_async, wgpu,
        };
    }

    #[cfg(feature = "cpu")]
    pub use burn_cubecl::cubecl::cpu::CpuDevice;
    #[cfg(feature = "cuda")]
    pub use burn_cubecl::cubecl::cuda::CudaDevice;
    #[cfg(feature = "rocm")]
    pub use burn_cubecl::cubecl::hip::AmdDevice as RocmDevice;
    #[cfg(feature = "metal")]
    pub use burn_cubecl::cubecl::metal::MetalDevice;
    #[cfg(feature = "wgpu")]
    pub use burn_cubecl::cubecl::wgpu::{
        AutoCompiler, AutoGraphicsApi, WgpuBackend, WgpuDevice, WgpuDeviceKind, init_setup_async,
    };

    /// The device every cubecl runtime shares; which runtime it names is a
    /// property of the value, not of its type, and [`RuntimeId`] is how that
    /// property is named.
    #[cfg(cube_backend)]
    pub use burn_cubecl::CubeDevice;
    #[cfg(cube_backend)]
    pub use burn_cubecl::cubecl::RuntimeId;
    #[cfg(feature = "flex")]
    pub use burn_flex::FlexDevice;

    #[cfg(feature = "remote")]
    pub use burn_remote::RemoteDevice;
    #[cfg(feature = "external")]
    pub use burn_router::external::ExternalDevice;

    #[cfg(feature = "shard")]
    pub use burn_shard::ShardedComputeDevice;
}

/// The sharded compute device's crate, for `burn::tensor::shard` to build on. Not a user path.
#[doc(hidden)]
#[cfg(feature = "shard")]
pub use burn_shard as __shard;

/// The remote backend's crate, for `burn::remote` and `burn::server` to build on. Not a user path.
#[doc(hidden)]
#[cfg(feature = "remote")]
pub use burn_remote as __remote;
