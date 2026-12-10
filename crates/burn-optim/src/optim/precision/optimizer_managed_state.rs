use crate::{Optimizer, OptimizerStateStorage};
use burn_core::tensor::{Device, FloatDType};
use serde::{Deserialize, Serialize};

/// Keep the state produced by [`Optimizer::step`] in the optimizer's own representation.
/// The optimizer handles any decoding during its step and moves its state with [`Optimizer::to_device`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OptimizerManagedState;

impl<O: Optimizer> OptimizerStateStorage<O> for OptimizerManagedState {
    type Stored<const D: usize> = O::State<D>;

    const PRESERVES_NATIVE_STATE: bool = true;

    fn store<const D: usize>(&self, state: O::State<D>) -> Self::Stored<D> {
        state
    }

    fn restore<const D: usize>(&self, stored: Self::Stored<D>, _: FloatDType) -> O::State<D> {
        stored
    }

    fn to_device<const D: usize>(stored: Self::Stored<D>, device: &Device) -> Self::Stored<D> {
        O::to_device::<D>(stored, device)
    }
}
