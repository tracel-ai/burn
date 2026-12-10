use crate::{OptimizerStateMapper, RecordState};
use burn_core::tensor::{Bool, Device, Float, Int, Tensor};

/// State whose tensor leaves can be transformed, including nested and optional components.
/// Implementations visit every tensor exactly once and preserve scalar bookkeeping.
pub trait StateMappable: RecordState + Clone {
    /// Move all tensor leaves to the device, preserving their stored representations.
    fn to_device(self, device: &Device) -> Self {
        super::device_mapper::move_state(self, device)
    }

    /// Apply a mapper to each tensor leaf while preserving the structure of the state.
    fn map_tensors<M: OptimizerStateMapper>(self, mapper: &M) -> Self;
}

impl StateMappable for () {
    fn map_tensors<M: OptimizerStateMapper>(self, _mapper: &M) -> Self {}
}

macro_rules! impl_mappable_tensor {
    ($kind:ty, $method:ident) => {
        impl<const D: usize> StateMappable for Tensor<D, $kind> {
            fn map_tensors<M: OptimizerStateMapper>(self, mapper: &M) -> Self {
                mapper.$method(self)
            }
        }
    };
}

impl_mappable_tensor!(Float, map);
impl_mappable_tensor!(Int, map_int);
impl_mappable_tensor!(Bool, map_bool);

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::{vec, vec::Vec};
    use burn::tensor::{Device, Tensor};
    use burn_core as burn;

    #[test]
    fn dtype_storage_preserves_non_float_leaves() {
        use burn::tensor::{Bool, FloatDType, Int};

        #[derive(Clone, RecordState, crate::StateMappable)]
        struct MixedState {
            moments: Vec<Tensor<1>>,
            counts: Tensor<1, Int>,
            mask: Option<Tensor<1, Bool>>,
        }

        let device = Device::default();
        let tensor = Tensor::<1>::from_floats([1.0], &device);
        let state = MixedState {
            moments: vec![tensor.clone(), tensor],
            counts: Tensor::from_ints([7], &device),
            mask: Some(Tensor::from_data([true], &device)),
        };
        let counts = state.counts.to_data();
        let mask = state.mask.as_ref().unwrap().to_data();
        let mapped = state.map_tensors(&FloatDType::BF16);
        let dtypes: Vec<_> = mapped.moments.iter().map(Tensor::dtype).collect();
        assert_eq!(dtypes, [burn::tensor::DType::BF16; 2]);
        assert_eq!(mapped.counts.to_data(), counts);
        assert_eq!(mapped.mask.unwrap().to_data(), mask);
    }
}
