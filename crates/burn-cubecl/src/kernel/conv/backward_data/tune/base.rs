use super::{candidate, floor, key::create_key};
use crate::{
    CubeTuneId,
    kernel::conv::{ConvIdentity, ConvProduct, ConvRaceKey},
    tensor::CubeTensor,
    tune::{Autotune, Predictor},
};
use burn_backend::ops::ConvOptions;
use cubecl::tune::{LocalTuner, TunableSet, local_tuner};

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
    pub(super) out_grad: CubeTensor,
    pub(super) weights: CubeTensor,
    pub(super) in_grad: CubeTensor,
    pub(super) options: ConvOptions<N>,
}

impl<const N: usize> ConvDataCall<N> {
    pub(crate) fn new(
        out_grad: CubeTensor,
        weights: CubeTensor,
        in_grad: CubeTensor,
        options: ConvOptions<N>,
    ) -> Self {
        Self {
            out_grad,
            weights,
            in_grad,
            options,
        }
    }

    /// Runs `launch` on the call, handing back the gradient it wrote.
    pub(super) fn produce(
        self,
        launch: impl FnOnce(Self) -> Result<(), String>,
    ) -> Result<ConvProduct, String> {
        let in_grad = self.in_grad.clone();
        ConvProduct::produce(in_grad, || launch(self))
    }
}

type ConvTunables<const N: usize> =
    TunableSet<ConvRaceKey, ConvDataCall<N>, ConvProduct, ConvIdentity>;

pub(super) type ConvCandidates<const N: usize> =
    Autotune<ConvRaceKey, ConvDataCall<N>, ConvProduct, ConvIdentity>;

static TUNER: LocalTuner<ConvRaceKey, CubeTuneId> = local_tuner!("conv-data");

/// Writes the data gradient `call` states into `call.in_grad` through its fastest candidate,
/// measuring first where no winner is settled for its key.
pub(crate) fn conv_data_race<const N: usize>(call: ConvDataCall<N>) {
    let client = call.out_grad.client.clone();
    let tune_id = CubeTuneId::new(&client, &call.out_grad.device);
    let predictor = Predictor::on_device(&client);
    let tunables = TUNER.init(&tune_id, move || candidates::<N>(predictor.clone()));
    TUNER.execute(&tune_id, &client, tunables, call);
}

fn candidates<const N: usize>(predictor: Predictor) -> ConvTunables<N> {
    let autotune = candidate::register(Autotune::new(create_key::<N>), &predictor);
    floor::register(autotune).finish()
}
