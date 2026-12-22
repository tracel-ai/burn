use super::{candidate, floor, key::create_key};
use crate::{
    CubeTuneId,
    kernel::conv::{ConvRaceKey, ConvTunables, race},
    tensor::CubeTensor,
    tune::{Autotune, HasDestination, Predictor},
};
use burn_backend::ops::ConvOptions;
use cubecl::{
    client::Client,
    std::tensor::TensorHandle,
    tune::{LocalTuner, local_tuner},
};

/// What one weight gradient race call hands every candidate: the operands and the dense gradient
/// they all write.
///
/// # Assumptions
///
/// - `input` and `out_grad` have their channels and their spatial positions contiguous, and share
///   one float dtype.
/// - `weight_grad` is dense, channels last, of the weight's shape and not zeroed.
/// - Every candidate overwrites all of `weight_grad` and reads none of it, so a candidate that
///   fails can be followed by another on the same `weight_grad`, and one that runs again while
///   measured writes the same values.
#[derive(Clone)]
pub(crate) struct ConvWeightCall<const N: usize> {
    pub input: CubeTensor,
    pub out_grad: CubeTensor,
    pub weight_grad: CubeTensor,
    pub options: ConvOptions<N>,
}

impl<const N: usize> HasDestination for ConvWeightCall<N> {
    fn client(&self) -> Client {
        self.input.client.clone()
    }

    fn destination(&self) -> TensorHandle {
        self.weight_grad.clone().into()
    }

    fn with_destination(self, destination: TensorHandle) -> Self {
        let weight_grad = CubeTensor {
            handle: destination.handle,
            ..self.weight_grad
        };
        Self {
            weight_grad,
            ..self
        }
    }
}

static TUNER: LocalTuner<ConvRaceKey, CubeTuneId> = local_tuner!("conv-weight");

/// Writes the weight gradient `call` states into `call.weight_grad` through its fastest
/// candidate, measuring first where no winner is settled for its key.
pub(crate) fn conv_weight_race<const N: usize>(call: ConvWeightCall<N>) {
    let device = call.input.device.clone();
    race(&TUNER, &device, call, candidates::<N>);
}

fn candidates<const N: usize>(predictor: Predictor) -> ConvTunables<ConvWeightCall<N>> {
    let autotune = candidate::register_candidates(Autotune::new(create_key::<N>), &predictor);
    floor::register(autotune).finish()
}
