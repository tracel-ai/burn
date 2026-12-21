use super::{candidate, floor, key::create_key};
#[cfg(feature = "autotune-checks")]
use crate::ops::numeric::fill_device_dtype;
use crate::{
    CubeTuneId,
    kernel::conv::ConvForwardKey,
    tensor::CubeTensor,
    tune::{Autotune, CandidateIdentity, Predictor},
};
#[cfg(feature = "autotune-checks")]
use burn_backend::cubecl::dtype_to_storage_type;
use burn_backend::ops::ConvOptions;
#[cfg(feature = "autotune-checks")]
use cubecl::prelude::InputScalar;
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
        let client = self.input.client.clone();
        let out = self.out.clone();
        #[cfg(feature = "autotune-checks")]
        poison(&out);
        launch(self)?;
        Ok(ConvProduct {
            client,
            out: settled(out),
        })
    }
}

/// Fills `out` with NaN so that a candidate that writes nothing is not handed the values of the
/// candidate before it, which the checks would read as agreement.
#[cfg(feature = "autotune-checks")]
fn poison(out: &CubeTensor) {
    let nan = InputScalar::new(f32::NAN, dtype_to_storage_type(out.dtype));
    fill_device_dtype(out.clone(), nan);
}

/// `out` as the candidate that just ran left it. Every candidate writes the one shared `out`, and
/// the checks compare after all have run, so each product holds its own copy.
#[cfg(feature = "autotune-checks")]
fn settled(out: CubeTensor) -> CubeTensor {
    let bytes = out
        .client
        .read_one(out.handle.clone())
        .expect("the output reads back");
    CubeTensor {
        handle: out.client.create(bytes),
        ..out
    }
}

#[cfg(not(feature = "autotune-checks"))]
fn settled(out: CubeTensor) -> CubeTensor {
    out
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
