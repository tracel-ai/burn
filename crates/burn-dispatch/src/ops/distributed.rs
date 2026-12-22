#[cfg(any(cube_backend, feature = "remote"))]
use alloc::boxed::Box;
use alloc::vec::Vec;

use burn_backend::{
    distributed::{DistributedConfig, DistributedOps, DistributedParams, GradientCallback},
    tensor::FloatTensor,
};

#[cfg(any(cube_backend, feature = "remote"))]
use crate::DispatchTensor;
use crate::{Dispatch, DispatchDevice};

macro_rules! dispatch_distributed_devices_arms {
    (
        $device:expr,
        $devices:expr,
        |$inner_devices:ident| $body:expr;
        $([$Backend:ident, $cfg:meta]),*
    ) => {
        match $device {
            // Autodiff arm first
            #[cfg(feature = "autodiff")]
            $crate::DispatchDevice::Autodiff(inner) => {
                let inner_devices = $devices
                    .iter()
                    .map(|d| {
                         match &d {
                            #[cfg(feature = "autodiff")]
                            $crate::DispatchDevice::Autodiff(d_inner) => *d_inner.inner.clone(),
                            _ => unreachable!("All devices are expected to be of the same variant."),
                        }
                    })
                    .collect::<Vec<_>>();
                let inner_devices = inner_devices.as_slice();
                // Recursively dispatch on inner
                dispatch_distributed_devices_arms!(
                    @autodiff
                    &**inner,
                    &*inner_devices,
                    |$inner_devices| $body;
                    $([$Backend, $cfg]),*
                )
            },
            $(
                #[cfg($cfg)]
                $crate::DispatchDevice::$Backend(_) => {
                    type B = $crate::backends::$Backend;
                    let $inner_devices = $devices
                        .iter()
                        .map(|d| {
                            // In a build with only one dispatch variant compiled in, the
                            // pattern is irrefutable and the else clause is dead — which is
                            // the point: it only guards the multi-backend builds.
                            #[allow(irrefutable_let_patterns)]
                            let DispatchDevice::$Backend(dev) = d else {
                                unreachable!("All devices are expected to be of the same variant.")
                            };
                            dev.clone()
                        })
                        .collect::<Vec<_>>();
                    $body
                }
            )*
            #[allow(unreachable_patterns)]
            other => panic!("Distributed operations are not supported for device {other:?}"),
        }
    };
    (
        @autodiff
        $device:expr,
        $devices:expr,
        |$inner_devices:ident| $body:expr;
        $([$Backend:ident, $cfg:meta]),*
    ) => {
        match $device {
            $(
                #[cfg($cfg)]
                $crate::DispatchDevice::$Backend(_) => {
                    type B = $crate::backends::Autodiff<$crate::backends::$Backend>;
                    let $inner_devices = $devices
                        .iter()
                        .map(|d| {
                            // In a build with only one dispatch variant compiled in, the
                            // pattern is irrefutable and the else clause is dead — which is
                            // the point: it only guards the multi-backend builds.
                            #[allow(irrefutable_let_patterns)]
                            let DispatchDevice::$Backend(dev) = d else {
                                unreachable!("All devices are expected to be of the same variant.")
                            };
                            dev.clone()
                        })
                        .collect::<Vec<_>>();
                    $body
                }
            )*
            $crate::DispatchDevice::Autodiff(_) => panic!("Autodiff should not wrap an autodiff device."),
            #[allow(unreachable_patterns)]
            other => panic!("Distributed operations are not supported for device {other:?}"),
        }
    };
}

/// Submits a gradient for synchronization on the backend that owns it.
macro_rules! submit_gradient_sync_arms {
    ($tensor:expr, $params:expr, $complete:expr; $([$Backend:ident, $cfg:meta]),*) => {
        match $tensor.kind {
            #[cfg(feature = "autodiff")]
            $crate::DispatchTensorKind::Autodiff(_) => panic!("Distributed backward does not support nested autodiff"),
            $(
                #[cfg($cfg)]
                $crate::DispatchTensorKind::$Backend($crate::BackendTensor::Float(tensor)) => {
                    $crate::backends::$Backend::submit_gradient_sync(tensor, $params, Box::new(move |reduced| {
                        $complete(DispatchTensor {
                            kind: $crate::DispatchTensorKind::$Backend($crate::BackendTensor::Float(reduced)), autodiff: $tensor.autodiff
                        })
                    }))
                }
            )*
            #[allow(unreachable_patterns)]
            other => panic!("Distributed gradient sync is not supported for tensor kind {other:?}"),
        }
    };
}

macro_rules! sync_backend_arms {
    ($tensor:expr; $([$backend:ident, $cfg:meta]),*) => {
        match &$tensor.kind {
            #[cfg(feature = "autodiff")]
            crate::DispatchTensorKind::Autodiff(_) => panic!("Distributed backward does not support nested autodiff"),
            $(
                #[cfg($cfg)]
                crate::DispatchTensorKind::$backend(_) => core::any::TypeId::of::<crate::backends::$backend>(),
            )*
            #[allow(unreachable_patterns)]
            other => panic!("Cannot identify gradient backend for {other:?}"),
        }
    };
}

/// Dispatches an operation body based on the provided devices.
macro_rules! dispatch_distributed_devices {
    ($device:expr, $devices:expr, |$inner_devices:ident| $body:expr) => {
        distributed_backend_list!(
            dispatch_distributed_devices_arms,
            $device,
            $devices,
            |$inner_devices| $body
        )
    };
}

// In builds without a backend the catalog marks distributed, the dispatch arms are all cfg'd out,
// leaving only a diverging fallback, so the captured arguments go unused.
#[allow(unused_variables, unreachable_code)]
impl DistributedOps<Self> for Dispatch {
    fn start_communication_server(devices: &[DispatchDevice], config: DistributedConfig) {
        if !devices.is_empty() {
            let first = &devices[0];
            dispatch_distributed_devices!(first, devices, |inner_devices| {
                B::start_communication_server(&inner_devices, config)
            });
        }
    }

    fn close_communication_server(device: &DispatchDevice) {
        dispatch_device!(@distributed device, |device| {
            B::close_communication_server(device)
        })
    }

    fn gradient_sync_devices(device: &DispatchDevice) -> Vec<burn_backend::DeviceId> {
        dispatch_device!(@distributed device, |inner| {
            let mut members = B::gradient_sync_devices(inner);
            for member in &mut members {
                member.type_id = device.encode_type_id(member.type_id);
            }
            members
        })
    }

    fn register_sync_parameters(
        device: &DispatchDevice,
        sharded_param_ids: Vec<DistributedParams>,
    ) {
        dispatch_device!(@distributed device, |device| B::register_sync_parameters(
            device,
            sharded_param_ids,
        ))
    }

    fn submit_sync_collective(device: &DispatchDevice) {
        dispatch_device!(@distributed device, |device| B::submit_sync_collective(device))
    }

    fn gradient_sync_backend(tensor: &FloatTensor<Self>) -> core::any::TypeId {
        backend_list!(sync_backend_arms, tensor)
    }

    fn submit_gradient_sync(
        tensor: FloatTensor<Self>,
        params: DistributedParams,
        complete: GradientCallback<Self>,
    ) {
        distributed_backend_list!(submit_gradient_sync_arms, tensor, params, complete)
    }
}
