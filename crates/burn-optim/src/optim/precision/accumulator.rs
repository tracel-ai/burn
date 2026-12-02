use super::{ComponentEncoder, move_state};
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

impl<const D: usize, C: StatisticCodec> ComponentEncoder<LrDecayState<D>>
    for AccumulatorStorage<C>
{
    type Encoded = AccumulatorRecord<C::Encoded<D>>;

    fn encode(&self, state: LrDecayState<D>) -> Self::Encoded {
        state.map(|sum| self.codec.encode(sum))
    }

    fn decode(&self, stored: Self::Encoded, compute: FloatDType) -> LrDecayState<D> {
        stored.map(|sum| self.codec.decode(sum, compute))
    }
}

impl<C: StatisticCodec> OptimizerStateStorage<AdaGrad> for AccumulatorStorage<C> {
    type Stored<const D: usize> =
        AdaGradRecord<<Self as ComponentEncoder<LrDecayState<D>>>::Encoded>;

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
