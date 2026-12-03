use std::sync::{Arc, Mutex};

use crate::{collections::HashMap, grads::DistributedRegistration};
use burn_backend::{Backend, TensorPrimitive, distributed::DistributedParams, tensor::FloatTensor};
use burn_std::container::TensorContainer;

use crate::{NodeId, grads::GradID};

type ReducedGradients<B> = Vec<(GradID, FloatTensor<B>)>;

/// Submits sync operations on gradient registrations.
pub(crate) struct DistributedGradientRegistration<B: Backend> {
    n_required_map: HashMap<NodeId, usize>,
    sharded_parameters_map: HashMap<NodeId, DistributedParams>,
    device: B::Device,
    reduced: Arc<Mutex<ReducedGradients<B>>>,
}

impl<B: Backend> DistributedGradientRegistration<B> {
    /// Creates a new registration and immediately registers the distributed parameters
    /// with the sync server so it can coordinate gradient reductions across devices.
    pub(crate) fn new(
        n_required_map: HashMap<NodeId, usize>,
        sharded_parameters_map: HashMap<NodeId, DistributedParams>,
        device: B::Device,
    ) -> Self {
        // For DDP, we register the distributed parameters of the tensors' nodes used in the graph and the number of times they
        // appear as nodes to know when to launch gradients reducing.
        if !sharded_parameters_map.is_empty() {
            B::register_sync_parameters(
                &device,
                sharded_parameters_map.values().cloned().collect(),
            );
        }

        Self {
            n_required_map,
            sharded_parameters_map,
            reduced: Default::default(),
            device,
        }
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
        for (id, gradient) in self.reduced.lock().unwrap().drain(..) {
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
        let mut registration = Box::new(DistributedGradientRegistration::<Flex>::new(
            HashMap::from([(id, 1)]),
            HashMap::from([(id, params)]),
            FlexDevice,
        ));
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
