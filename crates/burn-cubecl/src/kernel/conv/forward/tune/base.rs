use super::{candidate, floor, key::create_key};
use crate::{
    CubeTuneId,
    kernel::conv::ConvForwardKey,
    tensor::CubeTensor,
    tune::{Autotune, CandidateIdentity, CheckedOutput, HasDestination, Predictor},
};
use burn_backend::ops::ConvOptions;
use cubecl::{
    client::Client,
    std::tensor::TensorHandle,
    tune::{LocalTuner, TunableSet, local_tuner},
};
use cubek::convolution::kernels::tiled::CubeStagedConvSettings;

/// What one forward race call hands every candidate: the operands and the dense output they all
/// write.
///
/// # Assumptions
///
/// - `input` and `weight` have their channels contiguous.
/// - `out` is dense, channels last, of the convolution's output shape and not zeroed.
/// - Every candidate overwrites all of its output and reads none of it, so a candidate that fails
///   can be followed by another, and one that runs again while measured writes the same values.
#[derive(Clone)]
pub(crate) struct ConvForwardCall<const N: usize> {
    pub input: CubeTensor,
    pub weight: CubeTensor,
    pub bias: Option<CubeTensor>,
    pub options: ConvOptions<N>,
    pub out: CubeTensor,
}

impl<const N: usize> ConvForwardCall<N> {
    /// Runs `launch` on the call writing a buffer of its own, handing back that buffer.
    pub(super) fn produce(
        self,
        launch: impl FnOnce(Self) -> Result<(), String>,
    ) -> Result<CheckedOutput, String> {
        let (call, product) = CheckedOutput::swapped(self);
        launch(call)?;
        Ok(product)
    }
}

impl<const N: usize> HasDestination for ConvForwardCall<N> {
    fn client(&self) -> Client {
        self.input.client.clone()
    }

    fn destination(&self) -> TensorHandle {
        self.out.clone().into()
    }

    fn with_destination(self, destination: TensorHandle) -> Self {
        let out = CubeTensor {
            handle: destination.handle,
            ..self.out
        };
        Self { out, ..self }
    }
}

/// What a candidate of the race is identified by: a tile setting, or any other kernel by name.
pub(super) type ConvIdentity = CandidateIdentity<CubeStagedConvSettings>;

type ConvTunables<const N: usize> =
    TunableSet<ConvForwardKey, ConvForwardCall<N>, CheckedOutput, ConvIdentity>;

pub(super) type ConvCandidates<const N: usize> =
    Autotune<ConvForwardKey, ConvForwardCall<N>, CheckedOutput, ConvIdentity>;

static TUNER: LocalTuner<ConvForwardKey, CubeTuneId> = local_tuner!("conv-forward");

/// Writes the convolution `call` states into `call.out` through its fastest candidate, measuring
/// first where no winner is settled for its key.
pub(crate) fn conv_race<const N: usize>(call: ConvForwardCall<N>) {
    let client = call.input.client.clone();
    let tune_id = CubeTuneId::new(&client, &call.input.device);
    let predictor = Predictor::on_device(&client);
    let tunables = TUNER.init(&tune_id, move || candidates::<N>(predictor.clone()));
    let out = call.destination();
    let product = TUNER.execute(&tune_id, &client, tunables, call);
    product.deliver(&out);
}

fn candidates<const N: usize>(predictor: Predictor) -> ConvTunables<N> {
    let autotune = candidate::register(Autotune::new(create_key::<N>), &predictor);
    floor::register(autotune).finish()
}
