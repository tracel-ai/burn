use alloc::vec::Vec;
use burn_backend::tensor::FloatTensor;
use burn_backend::{
    Backend,
    distributed::{DistributedConfig, DistributedOps, DistributedParams, GradientCallback},
};

use crate::{Autodiff, checkpoint::strategy::CheckpointStrategy};

impl<B: Backend, C: CheckpointStrategy> DistributedOps<Self> for Autodiff<B, C> {
    fn start_communication_server(devices: &[B::Device], config: DistributedConfig) {
        B::start_communication_server(devices, config);
    }

    fn close_communication_server(device: &B::Device) {
        B::close_communication_server(device);
    }

    fn gradient_sync_devices(device: &B::Device) -> Vec<burn_backend::DeviceId> {
        B::gradient_sync_devices(device)
    }

    fn register_sync_parameters(device: &B::Device, distributed_params: Vec<DistributedParams>) {
        B::register_sync_parameters(device, distributed_params);
    }

    fn submit_sync_collective(device: &B::Device) {
        B::submit_sync_collective(device);
    }

    fn gradient_sync_backend(_tensor: &FloatTensor<Self>) -> core::any::TypeId {
        panic!("Distributed backward does not support nested autodiff")
    }

    fn submit_gradient_sync(
        _tensor: FloatTensor<Self>,
        _params: DistributedParams,
        _complete: GradientCallback<Self>,
    ) {
        panic!("Distributed backward does not support nested autodiff")
    }
}
