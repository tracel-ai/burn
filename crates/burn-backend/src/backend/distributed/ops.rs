use alloc::{boxed::Box, vec::Vec};

use crate::{
    Backend,
    distributed::{DistributedConfig, DistributedParams},
    tensor::FloatTensor,
};

#[cfg(feature = "std")]
use crate::distributed::{
    close_distributed_sync_server, get_distributed_sync_client, start_distributed_sync_server,
};

/// Receives the reduced gradient, or the submitted value when no reduction is scheduled.
pub type GradientCallback<B> = Box<dyn FnOnce(FloatTensor<B>) + Send>;

// TODO : The following functions should be moved in the `burn-autodiff` crate. The difficulty is in not discriminating between
// the dispatch backend and its inner dispatched backend when calling the communication server API. This implementation makes
// it easy by implementing `DistributedOps` for `DispatchBackend`.
// The functions in question :
// * `start_communication_server`
// * `close_communication_server`
// * `register_sync_parameters`
// * `submit_sync_collective`
// * `submit_gradient_sync`

/// Gradient synchronization across the devices of distributed data parallel training.
pub trait DistributedOps<B: Backend> {
    /// Start the communication server used to orchestrate tensor syncing between devices.
    ///
    /// # Arguments
    ///
    /// * `devices` - The devices to orchestrate.
    fn start_communication_server(devices: &[B::Device], config: DistributedConfig) {
        #[cfg(feature = "std")]
        start_distributed_sync_server::<B>(devices, config);
        #[cfg(not(feature = "std"))]
        let _ = (devices, config);
    }

    /// Close the communication server used to orchestrate syncing between devices.
    ///
    /// # Arguments
    ///
    /// * `device` - A device on the backend.
    fn close_communication_server(_device: &B::Device) {
        #[cfg(feature = "std")]
        close_distributed_sync_server::<B>();
    }

    /// Devices in the gradient synchronization group for this backend, in its device ID space.
    /// An empty group leaves the backward's gradients local.
    fn gradient_sync_devices(_device: &B::Device) -> Vec<crate::DeviceId> {
        #[cfg(feature = "std")]
        if let Some(client) = get_distributed_sync_client::<B>() {
            return client.devices().to_vec();
        }
        Vec::new()
    }

    /// Register the parameters that will require gradient synchronization for the upcoming backward pass.
    ///
    /// This must be called before the backward pass on each device so the gradient sync server
    /// can coordinate collective operations across all devices.
    ///
    /// # Arguments
    ///
    /// * `device` - The device calling the initialization.
    /// * `distributed_params` - A list of [`DistributedParams`] of the tensors to sync.
    fn register_sync_parameters(device: &B::Device, distributed_params: Vec<DistributedParams>) {
        #[cfg(feature = "std")]
        if let Some(sync_client) = get_distributed_sync_client::<B>() {
            sync_client.register_sync_parameters(device.clone(), distributed_params);
        };
        #[cfg(not(feature = "std"))]
        let _ = (device, distributed_params);
    }

    /// Tell the gradient sync server that this device has submitted all its gradients, and wait
    /// until every gradient is reduced.
    ///
    /// # Arguments
    ///
    /// * `device` - The device on which to sync.
    fn submit_sync_collective(device: &B::Device) {
        #[cfg(feature = "std")]
        if let Some(sync_client) = get_distributed_sync_client::<B>() {
            sync_client.submit_sync_collective(device.clone());
        };
        #[cfg(not(feature = "std"))]
        let _ = device;
    }

    /// Identifies the concrete backend that owns the tensor's gradient synchronization server.
    ///
    /// # Panics
    ///
    /// Nested autodiff gradients cannot participate in distributed backward.
    fn gradient_sync_backend(_tensor: &FloatTensor<B>) -> core::any::TypeId {
        core::any::TypeId::of::<B>()
    }

    /// Queues an owned gradient and delivers its reduced value to the callback.
    /// With no active server or a gradient outside the group, the callback receives the input.
    /// For a participating backward, each queued callback must finish before the loss device's
    /// `submit_sync_collective` returns. Callbacks must return without waiting for the collective.
    fn submit_gradient_sync(
        tensor: FloatTensor<B>,
        distributed_params: DistributedParams,
        complete: GradientCallback<B>,
    ) {
        #[cfg(feature = "std")]
        if let Some(client) = get_distributed_sync_client::<B>() {
            client.submit_gradient_sync(tensor, distributed_params, complete);
            return;
        }
        #[cfg(not(feature = "std"))]
        let _ = distributed_params;
        complete(tensor)
    }
}
