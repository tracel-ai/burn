use std::{sync::mpsc::Sender, thread::spawn};

use crate::tensor::Device;
use crate::{Backend, DeviceId, DeviceOps};
use std::sync::Arc;

use crate::distributed::{
    DistributedConfig, DistributedParams, GradientCallback, server::DistributedSyncServer,
};

pub(crate) enum ActionMessage<B: Backend> {
    Message(DistributedSyncMessage<B>),
    Close(),
}

pub(crate) enum DistributedSyncMessage<B: Backend> {
    RegisterSyncParameters((Device<B>, Vec<DistributedParams>)),
    TensorSync(
        (
            crate::tensor::FloatTensor<B>,
            DistributedParams,
            GradientCallback<B>,
        ),
    ),
    CollectiveSync((Device<B>, oneshot::Sender<()>)),
}

#[derive(Clone)]
pub struct DistributedSyncClient<B: Backend> {
    sender: Sender<ActionMessage<B>>,
    devices: Arc<[DeviceId]>,
}

impl<B: Backend> DistributedSyncClient<B> {
    pub(crate) fn new(devices: &[Device<B>], config: DistributedConfig) -> Self {
        let (tx, rx) = std::sync::mpsc::channel();

        let devices: Arc<[DeviceId]> = devices.iter().map(DeviceOps::id).collect();
        let mut server = DistributedSyncServer::new(devices.clone(), config);
        spawn(move || {
            while let ActionMessage::Message(msg) =
                rx.recv().expect("Gradient sync server disconnected.")
            {
                server.process_message(msg)
            }
        });
        Self {
            sender: tx,
            devices,
        }
    }

    pub(crate) fn devices(&self) -> &[DeviceId] {
        &self.devices
    }

    pub fn register_sync_parameters(
        &self,
        device: Device<B>,
        sharded_params: Vec<DistributedParams>,
    ) {
        self.sender
            .send(ActionMessage::Message(
                DistributedSyncMessage::RegisterSyncParameters((device, sharded_params)),
            ))
            .unwrap();
    }

    pub fn submit_gradient_sync(
        &self,
        tensor: crate::tensor::FloatTensor<B>,
        params: DistributedParams,
        complete: GradientCallback<B>,
    ) {
        self.sender
            .send(ActionMessage::Message(DistributedSyncMessage::TensorSync(
                (tensor, params, complete),
            )))
            .unwrap();
    }

    pub fn submit_sync_collective(&self, device: Device<B>) {
        let (tx, rx) = oneshot::channel();

        self.sender
            .send(ActionMessage::Message(
                DistributedSyncMessage::CollectiveSync((device.clone(), tx)),
            ))
            .unwrap();

        rx.recv().expect("Can receive callback");
    }

    pub(crate) fn close(&self) {
        // A server that died has nothing left to close.
        let _ = self.sender.send(ActionMessage::Close());
    }
}
