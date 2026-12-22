use super::move_state;
use crate::optim::{adam::AdamRecord, adamw::AdamWRecord};
use crate::{
    Adam, AdamState, AdamW, AdamWState, AdaptiveMomentumState, MomentRecord, OptimizerStateStorage,
    StatisticCodec,
};
use burn_core::tensor::{Device, FloatDType};
use serde::{Deserialize, Serialize};

/// Storage policy for the moments shared by [`Adam`] and [`AdamW`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdamMomentStorage<First, Second, Maximum = Second> {
    first: First,
    second: Second,
    maximum: Maximum,
}

impl<First, Second: Clone> AdamMomentStorage<First, Second> {
    /// Choose codecs for the first and second moments. AMSGrad's running maximum uses
    /// the second-moment codec unless overridden with [`Self::with_maximum`].
    pub fn new(first: First, second: Second) -> Self {
        Self {
            first,
            maximum: second.clone(),
            second,
        }
    }
}

impl<First, Second, Maximum> AdamMomentStorage<First, Second, Maximum> {
    /// Choose a separate codec for AMSGrad's running maximum.
    pub fn with_maximum<M>(self, maximum: M) -> AdamMomentStorage<First, Second, M> {
        AdamMomentStorage {
            first: self.first,
            second: self.second,
            maximum,
        }
    }
}

impl<F: StatisticCodec, S: StatisticCodec, M: StatisticCodec> AdamMomentStorage<F, S, M> {
    /// Encode the moments with their selected codecs, preserving the step counter.
    pub fn encode<const D: usize>(
        &self,
        state: AdaptiveMomentumState<D>,
    ) -> MomentRecord<F::Encoded<D>, S::Encoded<D>, M::Encoded<D>> {
        state.map(
            |value| self.first.encode(value),
            |value| self.second.encode(value),
            |value| self.maximum.encode(value),
        )
    }

    /// Restore the moments in the requested compute dtype.
    pub fn decode<const D: usize>(
        &self,
        stored: MomentRecord<F::Encoded<D>, S::Encoded<D>, M::Encoded<D>>,
        compute: FloatDType,
    ) -> AdaptiveMomentumState<D> {
        stored.map(
            |value| self.first.decode(value, compute),
            |value| self.second.decode(value, compute),
            |value| self.maximum.decode(value, compute),
        )
    }
}

macro_rules! impl_adam_storage {
    ($optim:ty, $state:ident, $record:ident) => {
        impl<F: StatisticCodec, S: StatisticCodec, M: StatisticCodec> OptimizerStateStorage<$optim>
            for AdamMomentStorage<F, S, M>
        {
            type Stored<const D: usize> =
                $record<MomentRecord<F::Encoded<D>, S::Encoded<D>, M::Encoded<D>>>;

            fn store<const D: usize>(&self, state: $state<D>) -> Self::Stored<D> {
                $record::new(self.encode(state.momentum))
            }

            fn restore<const D: usize>(
                &self,
                stored: Self::Stored<D>,
                compute: FloatDType,
            ) -> $state<D> {
                $state::new(self.decode(stored.momentum, compute))
            }

            fn to_device<const D: usize>(
                stored: Self::Stored<D>,
                device: &Device,
            ) -> Self::Stored<D> {
                move_state(stored, device)
            }
        }
    };
}
impl_adam_storage!(Adam, AdamState, AdamRecord);
impl_adam_storage!(AdamW, AdamWState, AdamWRecord);
