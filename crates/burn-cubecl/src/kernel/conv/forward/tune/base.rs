use super::{candidate, floor, key::create_key};
use crate::{
    CubeTuneId,
    kernel::conv::ConvForwardKey,
    tensor::CubeTensor,
    tune::{Autotune, CandidateIdentity, Predictor},
};
use burn_backend::ops::ConvOptions;
use cubecl::{
    client::Client,
    tune::{AutotuneOutput, LocalTuner, TunableSet, local_tuner},
};
use cubek::convolution::kernels::tiled::CubeStagedConvSettings;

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
    pub(super) fn produce(
        self,
        launch: impl FnOnce(Self) -> Result<(), String>,
    ) -> Result<ConvProduct, String> {
        let product = ConvProduct {
            client: self.input.client.clone(),
            out: self.out.clone(),
        };
        launch(self)?;
        Ok(product)
    }
}

/// What a candidate of the race hands back: the output it wrote, and the client it lives on,
/// which the autotune checks read two candidates' outputs through.
#[derive(Clone)]
pub(super) struct ConvProduct {
    /// Read only by the autotune checks.
    #[cfg_attr(not(feature = "autotune-checks"), allow(dead_code))]
    client: Client,
    #[cfg_attr(not(feature = "autotune-checks"), allow(dead_code))]
    out: CubeTensor,
}

impl AutotuneOutput for ConvProduct {
    #[cfg(feature = "autotune-checks")]
    fn check_equivalence(&self, other: Self) -> Result<(), String> {
        crate::tune::check_equivalent(&self.client, self.out.clone().into(), other.out.into())
    }
}

/// What a candidate of the race is identified by: a tile setting, or any other kernel by name.
pub(super) type ConvIdentity = CandidateIdentity<CubeStagedConvSettings>;

type ConvTunables<const N: usize> =
    TunableSet<ConvForwardKey, ConvForwardCall<N>, ConvProduct, ConvIdentity>;

pub(super) type ConvCandidates<const N: usize> =
    Autotune<ConvForwardKey, ConvForwardCall<N>, ConvProduct, ConvIdentity>;

static TUNER: LocalTuner<ConvForwardKey, CubeTuneId> = local_tuner!("conv-forward");

/// Writes the convolution `call` states into `call.out` through its fastest candidate, measuring
/// first where no winner is settled for its key.
pub(crate) fn conv_race<const N: usize>(call: ConvForwardCall<N>) {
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
