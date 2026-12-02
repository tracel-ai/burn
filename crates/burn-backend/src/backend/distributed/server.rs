use std::collections::{HashMap, HashSet};

use crate::{Backend, TensorMetadata};
use crate::{
    DeviceId, DeviceOps,
    tensor::{Device, FloatTensor},
};

use crate::distributed::{
    DistributedConfig, DistributedParamId, DistributedParams, GradientCallback,
    client::DistributedSyncMessage,
};

type GradientQueue<B> = Vec<(FloatTensor<B>, GradientCallback<B>)>;

pub(crate) struct DistributedSyncServer<B: Backend> {
    config: DistributedConfig,
    all_reduce_ops_queue: HashMap<DistributedParamId, GradientQueue<B>>,
    param_required_map: HashMap<DistributedParamId, usize>,
    devices: Vec<DeviceId>,
    devices_registered: usize,
    /// The backwards waiting to be released, one per member of `devices`, which may repeat one.
    callbacks: Vec<oneshot::Sender<()>>,
    /// The devices outside the group already warned that their gradients are not synced.
    warned_outsiders: HashSet<DeviceId>,
}

impl<B: Backend> DistributedSyncServer<B> {
    /// Create a new gradient sync server instance.
    pub(crate) fn new(devices: &[Device<B>], config: DistributedConfig) -> Self {
        Self {
            config,
            all_reduce_ops_queue: HashMap::default(),
            param_required_map: HashMap::default(),
            devices: devices.iter().map(DeviceOps::id).collect(),
            devices_registered: 0,
            callbacks: Vec::new(),
            warned_outsiders: HashSet::default(),
        }
    }

    /// Process message from client.
    pub(crate) fn process_message(&mut self, msg: DistributedSyncMessage<B>) {
        match msg {
            DistributedSyncMessage::RegisterSyncParameters((device, params)) => {
                self.register_sync_params(device, params)
            }
            DistributedSyncMessage::TensorSync((loss_device, tensor, params, complete)) => {
                self.register_tensor(loss_device, tensor, params, complete)
            }
            DistributedSyncMessage::CollectiveSync((device, callback)) => {
                self.collective_sync(device, callback)
            }
        }
    }

    /// Called at the start of the backward process. Lets the device announce what parameters are nodes in the autodiff graph and how many times they are required.
    fn register_sync_params(&mut self, device: Device<B>, sharded_params: Vec<DistributedParams>) {
        if !self.is_member(&device) {
            if self.warned_outsiders.insert(device.id()) {
                log::warn!(
                    "{device:?} is outside the DDP group, so the gradients of its distributed \
                     parameters are not synchronized"
                );
            }
            return;
        }
        sharded_params.iter().for_each(|params| {
            *self.param_required_map.entry(params.param_id).or_insert(0) += 1;
        });
        self.devices_registered += 1;
    }

    /// Called on registration of a gradient. Calls the all_reduce operation for any parameter that is no longer required in the autodiff graph.
    fn register_tensor(
        &mut self,
        loss_device: Device<B>,
        tensor: FloatTensor<B>,
        sharded_params: DistributedParams,
        complete: GradientCallback<B>,
    ) {
        if !self.is_member(&loss_device) || !self.is_member(&tensor.device()) {
            complete(tensor);
            return;
        }
        let op_queue = self
            .all_reduce_ops_queue
            .entry(sharded_params.param_id)
            .or_insert(vec![]);
        op_queue.push((tensor, complete));
        self.launch_ops();
    }

    fn collective_sync(&mut self, device: Device<B>, callback: oneshot::Sender<()>) {
        if !self.is_member(&device) {
            let _ = callback.send(());
            return;
        }
        self.callbacks.push(callback);
        if self.callbacks.len() == self.devices.len() {
            // All member submissions precede their barrier messages. A parameter can live
            // outside the group even when its loss participates, so only in-group tensors reduce.
            for (_, queue) in self.all_reduce_ops_queue.drain() {
                Self::reduce(queue, self.config.all_reduce_op);
            }
            self.devices_registered = 0;
            self.param_required_map.clear();
            for callback in self.callbacks.drain(..) {
                let _ = callback.send(());
            }
        }
    }

    /// Whether `device` is in the group. Another device's backward syncs nothing here: none of
    /// its gradients are queued, so it is released at once.
    fn is_member(&self, device: &Device<B>) -> bool {
        self.devices.contains(&device.id())
    }

    fn reduce(queue: GradientQueue<B>, op: crate::distributed::ReduceOperation) {
        let (tensors, completions): (Vec<_>, Vec<_>) = queue.into_iter().unzip();
        let reduced = B::float_all_reduce(tensors, op);
        assert_eq!(
            completions.len(),
            reduced.len(),
            "All-reduce must return one gradient per input"
        );
        for (complete, gradient) in completions.into_iter().zip(reduced) {
            complete(gradient);
        }
    }

    fn launch_ops(&mut self) {
        if self.devices_registered == self.devices.len() {
            for (param_id, num_tensors) in self.param_required_map.clone() {
                if self
                    .all_reduce_ops_queue
                    .get(&param_id)
                    .is_some_and(|queue| queue.len() == num_tensors)
                {
                    let queue = self.all_reduce_ops_queue.remove(&param_id).unwrap();
                    Self::reduce(queue, self.config.all_reduce_op);
                    self.param_required_map.remove(&param_id).unwrap();
                }
            }
        }
    }
}
