use crate::{MappableOptimizer, Optimizer, OptimizerStateMapper, RecordState, StatePath};
use burn_core::tensor::{Device, FloatDType, Tensor, quantization::QuantScheme};

/// Representation of one parameter's optimizer statistics between updates.
///
/// The stored record owns all data needed to decode it, including per-block scales or other
/// auxiliary tensors. Its record schema determines checkpoint compatibility. Use the same
/// storage implementation to resume a checkpoint with a custom schema. Reserve the
/// top-level record name `__precision` for the precision wrapper. Use [`RecordState`]'s
/// derive or [`crate::StateSource::restore_tensor`] to restore leaves in their stored dtypes.
pub trait OptimizerStateStorage<O: Optimizer>: Clone + Send + Sync + 'static {
    /// Checkpointable representation for a parameter of rank `D`. An empty record resumes as `None`.
    type Stored<const D: usize>: Clone + RecordState;

    /// Whether the optimizer's own checkpoint reader also applies to these statistics.
    /// Storage policies with their own decoder read tensors in their recorded representation.
    const PRESERVES_NATIVE_STATE: bool = false;

    /// Encode statistics on the update device after the equation produces the parameter update.
    fn store<const D: usize>(&self, state: O::State<D>) -> Self::Stored<D>;

    /// Restore the state expected by the optimizer for an update in `compute`.
    fn restore<const D: usize>(&self, stored: Self::Stored<D>, compute: FloatDType) -> O::State<D>;

    /// Move the entire encoded record, including auxiliary data, to the update device.
    fn to_device<const D: usize>(stored: Self::Stored<D>, device: &Device) -> Self::Stored<D>;
}

/// Store each tensor leaf using a mapper. Its result must decode with a cast to the
/// compute dtype, as ordinary floating-point and native quantized tensors do.
/// For a format with a custom decoder, implement [`StatisticCodec`](crate::StatisticCodec)
/// or [`OptimizerStateStorage`].
#[derive(Clone, Copy, Debug)]
pub struct MappedStorage<M>(pub M);

// Only explicitly selected formats use casting as their decoder.
trait CastStorage: Clone + Send + Sync + 'static {
    fn mapper(&self) -> &impl OptimizerStateMapper;
}

impl CastStorage for FloatDType {
    fn mapper(&self) -> &impl OptimizerStateMapper {
        self
    }
}

impl CastStorage for QuantScheme {
    fn mapper(&self) -> &impl OptimizerStateMapper {
        self
    }
}

impl<M: OptimizerStateMapper + Clone + Send + Sync + 'static> CastStorage for MappedStorage<M> {
    fn mapper(&self) -> &impl OptimizerStateMapper {
        &self.0
    }
}

impl<O: MappableOptimizer, S: CastStorage> OptimizerStateStorage<O> for S {
    type Stored<const D: usize> = O::State<D>;

    fn store<const D: usize>(&self, state: O::State<D>) -> Self::Stored<D> {
        O::map_state(state, self.mapper())
    }

    fn restore<const D: usize>(&self, stored: Self::Stored<D>, compute: FloatDType) -> O::State<D> {
        O::map_state(stored, &compute)
    }

    fn to_device<const D: usize>(stored: Self::Stored<D>, device: &Device) -> Self::Stored<D> {
        O::to_device::<D>(stored, device)
    }
}

impl OptimizerStateMapper for FloatDType {
    fn map<const D: usize>(&self, tensor: Tensor<D>, _: &StatePath<'_>) -> Tensor<D> {
        tensor.cast(*self)
    }
}

impl OptimizerStateMapper for QuantScheme {
    fn map<const D: usize>(&self, tensor: Tensor<D>, _: &StatePath<'_>) -> Tensor<D> {
        crate::StatisticCodec::encode(self, tensor)
    }
}
