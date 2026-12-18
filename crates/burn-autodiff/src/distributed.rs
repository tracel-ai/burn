use std::sync::{Arc, Mutex};

use crate::{collections::HashMap, grads::DistributedRegistration};
use burn_backend::{
    Backend, DeviceId, DeviceOps, TensorPrimitive, distributed::DistributedParams,
    tensor::FloatTensor,
};
use burn_std::container::TensorContainer;

use crate::{NodeId, grads::GradID};

type ReducedGradients<B> = Vec<(GradID, FloatTensor<B>)>;

/// Submits sync operations on gradient registrations.
pub(crate) struct DistributedGradientRegistration<B: Backend> {
    n_required_map: HashMap<NodeId, usize>,
    sharded_parameters_map: HashMap<NodeId, DistributedParams>,
    device: B::Device,
    submitted: usize,
    reduced: Arc<Mutex<ReducedGradients<B>>>,
}

impl<B: Backend> DistributedGradientRegistration<B> {
    /// Creates a new registration and immediately registers the distributed parameters
    /// with the sync server so it can coordinate gradient reductions across devices.
    pub(crate) fn new(
        n_required_map: HashMap<NodeId, usize>,
        parameters: HashMap<NodeId, (DeviceId, DistributedParams)>,
        device: B::Device,
    ) -> Option<Self> {
        let members = B::gradient_sync_devices(&device);
        if members.is_empty() {
            return None;
        }
        if !members.contains(&device.id()) {
            // Preserve the server's once-per-device warning for backwards outside the group.
            B::register_sync_parameters(&device, Vec::new());
            return None;
        }
        let sharded_parameters_map: HashMap<_, _> = parameters
            .into_iter()
            .filter(|(_, (device, _))| members.contains(device))
            .map(|(id, (_, params))| (id, params))
            .collect();
        // A member with no eligible parameters still counts toward the round.
        B::register_sync_parameters(&device, sharded_parameters_map.values().cloned().collect());

        Some(Self {
            n_required_map,
            sharded_parameters_map,
            submitted: 0,
            reduced: Default::default(),
            device,
        })
    }
}

impl<B: Backend> DistributedRegistration for DistributedGradientRegistration<B> {
    fn on_register(&mut self, id: &NodeId, container: &mut TensorContainer<GradID>) {
        if let Some(sharded_params) = self.sharded_parameters_map.get(id) {
            let n_required = self.n_required_map.get_mut(id).unwrap();
            *n_required -= 1;

            if *n_required == 0 {
                let gradient = container
                    .remove::<TensorPrimitive<B>>(&id.value)
                    .unwrap()
                    .tensor();
                let reduced = self.reduced.clone();
                let id = id.value;
                self.submitted += 1;
                B::submit_gradient_sync(
                    gradient,
                    sharded_params.clone(),
                    Box::new(move |gradient| {
                        reduced.lock().unwrap().push((id, gradient));
                    }),
                );
            }
        }
    }

    fn finish(self: Box<Self>, container: &mut TensorContainer<GradID>) {
        B::submit_sync_collective(&self.device);
        let reduced = core::mem::take(&mut *self.reduced.lock().unwrap());
        assert_eq!(
            reduced.len(),
            self.submitted,
            "Distributed backward ended before all submitted gradients were returned"
        );
        for (id, gradient) in reduced {
            container.register::<TensorPrimitive<B>>(id, TensorPrimitive::Float(gradient));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn_backend::{TensorData, ops::FloatTensorOps};
    use burn_flex::{Flex, FlexDevice};

    #[test]
    fn final_registration_moves_gradient_until_collective_finishes() {
        let id = NodeId::new();
        let params = DistributedParams {
            param_id: Default::default(),
        };
        let mut registration = Box::new(DistributedGradientRegistration::<Flex> {
            n_required_map: HashMap::from([(id, 1)]),
            sharded_parameters_map: HashMap::from([(id, params)]),
            device: FlexDevice,
            submitted: 0,
            reduced: Default::default(),
        });
        let mut container = TensorContainer::new();
        let data = TensorData::from([2.0f32, 3.0]);
        let gradient = Flex::float_from_data(data.clone(), &FlexDevice);
        container.register(id.value, TensorPrimitive::<Flex>::Float(gradient));

        registration.on_register(&id, &mut container);
        assert!(container.is_empty());
        registration.finish(&mut container);

        let gradient = container
            .remove::<TensorPrimitive<Flex>>(&id.value)
            .unwrap();
        let result = burn_backend::read_sync(Flex::float_into_data(gradient.tensor())).unwrap();
        result.assert_eq(&data, true);
    }
}
