use super::{DynOptimizer, DynState, dispatch_rank};
use crate::LearningRate;
use alloc::string::String;
use burn_core::{
    module::ParamId,
    tensor::{Tensor, kind::BridgeTensor},
};

/// One member of a [`GroupUpdate`](crate::GroupUpdate).
///
/// # Assumptions
///
/// Update each entry once with [`Self::step`] or [`Self::replace`]. Use
/// [`Self::take`] to move out the inputs before replacing them.
///
/// # Guarantees
///
/// The ID, path, rank and learning rate stay attached to this entry throughout
/// the update. Taking the tensors and state moves them without cloning.
pub struct GroupParameter {
    id: ParamId,
    path: String,
    rank: usize,
    lr: LearningRate,
    tensor: Option<BridgeTensor>,
    grad: Option<BridgeTensor>,
    state: Option<DynState>,
}

impl GroupParameter {
    /// Stable key used to associate gradients and checkpoints.
    pub fn id(&self) -> ParamId {
        self.id
    }

    /// Module path used for group matching.
    pub fn path(&self) -> &str {
        &self.path
    }

    /// Rank shared by the weight, gradient and optimizer state.
    pub fn rank(&self) -> usize {
        self.rank
    }

    /// Effective learning rate after applying the module's rate policy.
    pub fn lr(&self) -> LearningRate {
        self.lr
    }

    /// Borrow the weight on the update device, outside autodiff.
    ///
    /// # Panics
    ///
    /// Panics between [`Self::take`] and [`Self::replace`].
    pub fn tensor(&self) -> &BridgeTensor {
        self.tensor.as_ref().expect("Parameter was taken")
    }

    /// Borrow the clipped gradient.
    ///
    /// # Panics
    ///
    /// Panics after the gradient has been consumed.
    pub fn grad(&self) -> &BridgeTensor {
        self.grad.as_ref().expect("Gradient was consumed")
    }

    /// View the gradient as a vector for reductions across different ranks.
    ///
    /// # Panics
    ///
    /// Panics after the gradient has been consumed or for a rank above eight.
    pub fn flat_grad(&self) -> Tensor<1> {
        let grad = self.grad();
        dispatch_rank!(self.rank, D => {
            Tensor::<D>::from_bridge(grad.clone()).reshape([grad.shape().num_elements()])
        })
    }

    /// Borrow the current optimizer statistics, if present.
    pub fn state(&self) -> Option<&DynState> {
        self.state.as_ref()
    }

    /// Move out the weight, gradient and state for a custom update.
    ///
    /// # Panics
    ///
    /// Panics after the gradient has been consumed.
    pub fn take(&mut self) -> (BridgeTensor, BridgeTensor, Option<DynState>) {
        let grad = self.grad.take().expect("Gradient was consumed");
        let tensor = self.tensor.take().expect("Parameter was taken");
        (tensor, grad, self.state.take())
    }

    /// Install an updated weight and its matching statistics.
    ///
    /// # Panics
    ///
    /// Panics if the rank of the weight or state changes.
    pub fn replace(&mut self, tensor: BridgeTensor, state: Option<DynState>) {
        assert_eq!(self.rank, tensor.rank(), "Parameter rank changed");
        assert!(
            state.as_ref().is_none_or(|state| state.rank() == self.rank),
            "Optimizer state rank changed"
        );
        self.tensor = Some(tensor);
        self.grad = None;
        self.state = state;
    }

    /// Delegate to a single-parameter update using this member's learning rate.
    ///
    /// # Panics
    ///
    /// Panics after the gradient has been consumed or if the rank changes.
    pub fn step(&mut self, optimizer: &dyn DynOptimizer) {
        let (tensor, grad, state) = self.take();
        let (tensor, state) = optimizer.step_dyn(self.rank, self.lr, tensor, grad, state);
        self.replace(tensor, state);
    }
}

impl GroupParameter {
    pub(crate) fn new<const D: usize>(
        id: ParamId,
        path: String,
        lr: LearningRate,
        tensor: Tensor<D>,
        grad: Tensor<D>,
        state: Option<DynState>,
    ) -> Self {
        Self {
            id,
            path,
            rank: D,
            lr,
            tensor: Some(tensor.into_bridge()),
            grad: Some(grad.into_bridge()),
            state,
        }
    }

    pub(crate) fn into_result(self) -> (ParamId, String, BridgeTensor, Option<DynState>) {
        assert!(
            self.grad.is_none(),
            "Group optimizer skipped parameter {}",
            self.id
        );
        let tensor = self
            .tensor
            .expect("Group optimizer must replace a taken weight");
        (self.id, self.path, tensor, self.state)
    }
}
