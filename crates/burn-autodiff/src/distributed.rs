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
                    .get::<TensorPrimitive<B>>(&id.value)
                    .unwrap()
                    .tensor();
                let reduced = self.reduced.clone();
                let id = id.value;
                B::submit_gradient_sync(
                    &self.device,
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
    use burn_backend::{TensorData, distributed::DistributedParamId, ops::FloatTensorOps};
    use burn_flex::{Flex, FlexDevice};

    #[test]
    fn distributed_leaf_receives_backward_seed() {
        let x = crate::tensor::AutodiffTensor::<Flex>::new(Flex::float_from_data(
            TensorData::from([2.0f32]),
            &FlexDevice,
        ))
        .require_grad()
        .grad_distributed(DistributedParamId::new());
        let grads = x.clone().backward();
        let grad = x.grad(&grads).unwrap();
        burn_backend::read_sync(Flex::float_into_data(grad))
            .unwrap()
            .assert_eq(&TensorData::from([1.0f32]), false);
    }
}
