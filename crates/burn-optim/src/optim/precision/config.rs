use super::{DirectWeights, FullMasterWeights, WeightStorage, optimizer::PrecisionOptimizer};
use crate::{Optimizer, OptimizerStateStorage};
use burn_core::tensor::FloatDType;
use serde::{Deserialize, Serialize};

/// Arithmetic, statistic storage, and weight storage for a per-parameter optimizer.
/// The update device must support the selected representations.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OptimizerPrecision<S = FloatDType, W = DirectWeights> {
    compute: FloatDType,
    storage: S,
    weights: W,
}

impl OptimizerPrecision {
    /// Evaluate updates and store statistics in `compute`. Each update reads the model weight
    /// and writes the result back in the model dtype.
    pub const fn new(compute: FloatDType) -> Self {
        Self {
            compute,
            storage: compute,
            weights: DirectWeights,
        }
    }
}

impl<S, W> OptimizerPrecision<S, W> {
    /// Choose how to retain statistics between steps. A [`FloatDType`] casts all floating-point
    /// statistics to one dtype. A [`QuantScheme`](burn_core::tensor::quantization::QuantScheme)
    /// quantizes them on device. Use [`crate::MappedStorage`] for path-based tensor formats.
    /// [`crate::AdamMomentStorage`] composes statistic codecs for Adam and AdamW.
    /// Use [`crate::OptimizerManagedState`] when the optimizer manages its own state representation.
    /// An [`OptimizerStateStorage`] can supply its own checkpoint record and decoder.
    pub fn with_state_storage<T>(self, storage: T) -> OptimizerPrecision<T, W> {
        OptimizerPrecision {
            compute: self.compute,
            storage,
            weights: self.weights,
        }
    }

    /// Keep a copy of each weight in the compute dtype when it differs from the model dtype.
    /// Small updates accumulate in that copy across steps. Reset the optimizer state if you
    /// replace the model weights independently of the optimizer checkpoint.
    pub fn with_master_weights(self) -> OptimizerPrecision<S, FullMasterWeights> {
        self.with_weight_storage(FullMasterWeights)
    }

    /// Choose how to store weights between updates. Checked checkpoint loads require a
    /// compatible auxiliary record when one is present.
    pub fn with_weight_storage<T: WeightStorage>(self, weights: T) -> OptimizerPrecision<S, T> {
        OptimizerPrecision {
            compute: self.compute,
            storage: self.storage,
            weights,
        }
    }

    pub(crate) fn apply_to<O>(self, optimizer: O) -> impl Optimizer
    where
        O: Optimizer,
        S: OptimizerStateStorage<O>,
        W: WeightStorage,
    {
        PrecisionOptimizer::new(optimizer, self.compute, self.storage, self.weights)
    }
}
