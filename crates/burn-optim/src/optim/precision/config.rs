use super::{DirectWeights, FullMasterWeights, WeightStorage, optimizer::PrecisionOptimizer};
use crate::{Optimizer, OptimizerStateStorage};
use burn_core::tensor::FloatDType;
use serde::{Deserialize, Serialize};

/// Arithmetic and statistics storage for a per-parameter optimizer.
/// The update device must support the selected representations.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OptimizerPrecision<S = FloatDType> {
    compute: FloatDType,
    storage: S,
}

impl OptimizerPrecision {
    /// Evaluate the equation and retain its statistics in `compute`.
    pub const fn new(compute: FloatDType) -> Self {
        Self {
            compute,
            storage: compute,
        }
    }
}

impl<S> OptimizerPrecision<S> {
    /// Choose how to retain statistics between steps. A [`FloatDType`] casts all floating-point
    /// statistics to one dtype. A [`QuantScheme`](burn_core::tensor::quantization::QuantScheme)
    /// quantizes them on device. Use [`crate::MappedStorage`] for path-based tensor formats.
    /// [`crate::AdamMomentStorage`] composes statistic codecs for Adam and AdamW.
    /// An [`OptimizerStateStorage`] can supply its own checkpoint record and decoder.
    pub fn with_state_storage<T>(self, storage: T) -> OptimizerPrecision<T> {
        OptimizerPrecision {
            compute: self.compute,
            storage,
        }
    }

    /// Start each update from the model parameter. Round the result back to its original dtype.
    /// Use [`ModuleOptimizer::warm_start`](crate::ModuleOptimizer::warm_start) to import matching
    /// statistics from a policy that retains auxiliary weights and continue from the model.
    pub fn wrap<O>(self, optimizer: O) -> impl Optimizer
    where
        O: Optimizer,
        S: OptimizerStateStorage<O>,
    {
        self.wrap_with_weight_storage(optimizer, DirectWeights)
    }

    /// Accumulate updates in the compute dtype. When the model has a different dtype,
    /// retain the unrounded parameter on device and in the optimizer checkpoint.
    /// Reset the optimizer state when replacing weights outside the optimizer.
    pub fn wrap_with_master_weights<O>(self, optimizer: O) -> impl Optimizer
    where
        O: Optimizer,
        S: OptimizerStateStorage<O>,
    {
        self.wrap_with_weight_storage(optimizer, FullMasterWeights)
    }

    /// Choose how the optimizer reconstructs a weight and stores its unrounded update.
    /// Checked checkpoint loads require a compatible auxiliary record when one is present.
    pub fn wrap_with_weight_storage<O, W>(self, optimizer: O, weights: W) -> impl Optimizer
    where
        O: Optimizer,
        S: OptimizerStateStorage<O>,
        W: WeightStorage,
    {
        PrecisionOptimizer::new(optimizer, self.compute, self.storage, weights)
    }
}
