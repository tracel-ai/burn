use super::{candidate, floor, key::create_key};
use crate::{
    CubeTuneId,
    kernel::conv::{ConvIdentity, ConvProduct, ConvRaceKey},
    tensor::CubeTensor,
    tune::{Autotune, Predictor},
};
use burn_backend::ops::ConvOptions;
use cubecl::tune::{LocalTuner, TunableSet, local_tuner};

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
    pub(super) input: CubeTensor,
    pub(super) out_grad: CubeTensor,
    pub(super) weight_grad: CubeTensor,
    pub(super) options: ConvOptions<N>,
}

impl<const N: usize> ConvWeightCall<N> {
    pub(crate) fn new(
        input: CubeTensor,
        out_grad: CubeTensor,
        weight_grad: CubeTensor,
        options: ConvOptions<N>,
    ) -> Self {
        Self {
            input,
            out_grad,
            weight_grad,
            options,
        }
    }

    /// Runs `launch` on the call, handing back the gradient it wrote.
    pub(super) fn produce(
        self,
        launch: impl FnOnce(Self) -> Result<(), String>,
    ) -> Result<ConvProduct, String> {
        let weight_grad = self.weight_grad.clone();
        ConvProduct::produce(weight_grad, || launch(self))
    }
}

type ConvTunables<const N: usize> =
    TunableSet<ConvRaceKey, ConvWeightCall<N>, ConvProduct, ConvIdentity>;

pub(super) type ConvCandidates<const N: usize> =
    Autotune<ConvRaceKey, ConvWeightCall<N>, ConvProduct, ConvIdentity>;

static TUNER: LocalTuner<ConvRaceKey, CubeTuneId> = local_tuner!("conv-weight");

/// Writes the weight gradient `call` states into `call.weight_grad` through its fastest
/// candidate, measuring first where no winner is settled for its key.
pub(crate) fn conv_weight_race<const N: usize>(call: ConvWeightCall<N>) {
    let client = call.input.client.clone();
    let tune_id = CubeTuneId::new(&client, &call.input.device);
    let predictor = Predictor::on_device(&client);
    let tunables = TUNER.init(&tune_id, move || candidates::<N>(predictor.clone()));
    TUNER.execute(&tune_id, &client, tunables, call);
}

fn candidates<const N: usize>(predictor: Predictor) -> ConvTunables<N> {
    let autotune = candidate::register(Autotune::new(create_key::<N>), &predictor);
    floor::register(autotune).finish()
}
