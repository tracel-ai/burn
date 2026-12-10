use super::move_state;
use crate::optim::adagrad::AdaGradRecord;
use crate::{
    AccumulatorRecord, AdaGrad, AdaGradState, LrDecayState, OptimizerStateStorage, StatisticCodec,
};
use burn_core::tensor::{Device, FloatDType};
use serde::{Deserialize, Serialize};

/// Storage policy for an accumulated sum of squares and its update counter.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AccumulatorStorage<C> {
    codec: C,
}

impl<C> AccumulatorStorage<C> {
    /// Choose the statistic codec for the sum of squares. The counter retains its integer value.
    pub fn new(codec: C) -> Self {
        Self { codec }
    }
}

impl<C: StatisticCodec> AccumulatorStorage<C> {
    /// Encode the sum of squares and retain its step counter.
    pub fn encode<const D: usize>(
        &self,
        state: LrDecayState<D>,
    ) -> AccumulatorRecord<C::Encoded<D>> {
        state.map(|sum| self.codec.encode(sum))
    }

    /// Restore the sum of squares in the requested compute dtype.
    pub fn decode<const D: usize>(
        &self,
        stored: AccumulatorRecord<C::Encoded<D>>,
        compute: FloatDType,
    ) -> LrDecayState<D> {
        stored.map(|sum| self.codec.decode(sum, compute))
    }
}

impl<C: StatisticCodec> OptimizerStateStorage<AdaGrad> for AccumulatorStorage<C> {
    type Stored<const D: usize> = AdaGradRecord<AccumulatorRecord<C::Encoded<D>>>;

    fn store<const D: usize>(&self, state: AdaGradState<D>) -> Self::Stored<D> {
        AdaGradRecord::new(self.encode(state.lr_decay))
    }

    fn restore<const D: usize>(
        &self,
        stored: Self::Stored<D>,
        compute: FloatDType,
    ) -> AdaGradState<D> {
        AdaGradState::new(self.decode(stored.lr_decay, compute))
    }

    fn to_device<const D: usize>(stored: Self::Stored<D>, device: &Device) -> Self::Stored<D> {
        move_state(stored, device)
    }
}
