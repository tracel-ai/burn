use crate::{checkpoint::base::Checkpointer, grads::Gradients, graph::Parent};
use alloc::boxed::Box;

use burn_backend::distributed::DistributedParams;

#[cfg(feature = "std")]
#[derive(Debug, PartialEq, Eq, Copy, Clone)]
pub struct DistributedBackend {
    primitive: core::any::TypeId,
    server: core::any::TypeId,
}

#[cfg(feature = "std")]
impl DistributedBackend {
    pub fn for_tensor<B: burn_backend::Backend>(
        tensor: &burn_backend::tensor::FloatTensor<B>,
    ) -> Self {
        Self {
            primitive: core::any::TypeId::of::<B>(),
            server: B::gradient_sync_backend(tensor),
        }
    }
}

/// Backward step for reverse mode autodiff.
pub trait Step: Send + core::fmt::Debug {
    /// Executes the step and consumes it.
    fn step(self: Box<Self>, grads: &mut Gradients, checkpointer: &mut Checkpointer);
    /// Depth of the operation relative to the first node added to a graph.
    fn depth(&self) -> usize;
    /// The parents of the node associated to the step.
    fn parents(&self) -> &[Parent];

    /// Returns the [`DistributedParams`] of the node's tensor associated to the step.
    ///
    /// Defaults to `None`; steps that carry distributed parameters override this.
    #[cfg_attr(
        not(feature = "std"),
        allow(dead_code, reason = "distributed backward requires std")
    )]
    fn distributed_params(&self) -> Option<DistributedParams> {
        None
    }

    /// Backend and device owning this step's distributed parameter, when present.
    #[cfg(feature = "std")]
    fn distributed_location(&self) -> Option<(DistributedBackend, burn_backend::DeviceId)> {
        None
    }
}

pub type StepBoxed = Box<dyn Step>;
