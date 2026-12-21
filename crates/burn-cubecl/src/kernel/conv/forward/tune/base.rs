use super::{candidate, floor, key::create_key};
use crate::{
    CubeTuneId,
    kernel::conv::{ConvCandidates, ConvProduct, ConvRaceKey, ConvTunables, race},
    tensor::CubeTensor,
    tune::{Autotune, Predictor},
};
use burn_backend::ops::ConvOptions;
use cubecl::tune::{LocalTuner, local_tuner};

/// What one forward race call hands every candidate: the operands and the dense output they all
/// write.
///
/// # Assumptions
///
/// - `input` and `weight` have their channels contiguous.
/// - `out` is dense, channels last, of the convolution's output shape and not zeroed.
/// - Every candidate overwrites all of `out` and reads none of it, so a candidate that fails can
///   be followed by another on the same `out`, and one that runs again while measured writes the
///   same values.
#[derive(Clone)]
pub(crate) struct ConvForwardCall<const N: usize> {
    pub input: CubeTensor,
    pub weight: CubeTensor,
    pub bias: Option<CubeTensor>,
    pub options: ConvOptions<N>,
    pub out: CubeTensor,
}

impl<const N: usize> ConvForwardCall<N> {
    /// Runs `launch` on the call, handing back the output it wrote.
    pub fn produce(
        self,
        launch: impl FnOnce(Self) -> Result<(), String>,
    ) -> Result<ConvProduct, String> {
        let out = self.out.clone();
        ConvProduct::produce(out, || launch(self))
    }
}

static TUNER: LocalTuner<ConvRaceKey, CubeTuneId> = local_tuner!("conv-forward");

/// Writes the convolution `call` states into `call.out` through its fastest candidate, measuring
/// first where no winner is settled for its key.
pub(crate) fn conv_forward_race<const N: usize>(call: ConvForwardCall<N>) {
    let input = call.input.clone();
    race(&TUNER, &input, call, candidates::<N>);
}

fn candidates<const N: usize>(predictor: Predictor) -> ConvTunables<ConvForwardCall<N>> {
    let autotune = candidate::register_candidates(Autotune::new(create_key::<N>), &predictor);
    floor::register(autotune).finish()
}
