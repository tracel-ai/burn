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

/// What one data gradient race call hands every candidate: the operands and the dense gradient
/// they all write.
///
/// # Assumptions
///
/// - `out_grad` has its channels and its spatial positions contiguous, and `weights` its channels
///   contiguous; they share one float dtype.
/// - `in_grad` is dense, channels last, of the input's shape and not zeroed.
/// - Every candidate overwrites all of `in_grad` and reads none of it, so a candidate that fails
///   can be followed by another on the same `in_grad`, and one that runs again while measured
///   writes the same values.
#[derive(Clone)]
pub(crate) struct ConvDataCall<const N: usize> {
    pub out_grad: CubeTensor,
    pub weights: CubeTensor,
    pub in_grad: CubeTensor,
    pub options: ConvOptions<N>,
}

impl<const N: usize> HasDestination for ConvDataCall<N> {
    fn client(&self) -> Client {
        self.out_grad.client.clone()
    }

    fn destination(&self) -> TensorHandle {
        self.in_grad.clone().into()
    }

    fn with_destination(self, destination: TensorHandle) -> Self {
        let in_grad = CubeTensor {
            handle: destination.handle,
            ..self.in_grad
        };
        Self { in_grad, ..self }
    }
}

static TUNER: LocalTuner<ConvRaceKey, CubeTuneId> = local_tuner!("conv-data");

/// Writes the data gradient `call` states into `call.in_grad` through its fastest candidate,
/// measuring first where no winner is settled for its key.
pub(crate) fn conv_data_race<const N: usize>(call: ConvDataCall<N>) {
    let device = call.out_grad.device.clone();
    race(&TUNER, &device, call, candidates::<N>);
}

fn candidates<const N: usize>(predictor: Predictor) -> ConvTunables<ConvDataCall<N>> {
    let autotune = candidate::register_candidates(Autotune::new(create_key::<N>), &predictor);
    floor::register(autotune).finish()
}
