//! The weight gradient's one autotune race: the tile settings and the other weight gradient
//! kernels compete for a key, every candidate writing into the dense gradient the caller
//! allocated once.

use super::{
    candidate::{KernelCandidate, kernels, launch_tile},
    floor::launch_floor,
};
use crate::{
    CubeTuneId,
    kernel::conv::{
        ConvKey,
        tile::{TileCandidate, conv_key},
    },
    tensor::CubeTensor,
    tune::{Autotune, CandidateIdentity, GroupPriority, Identity, Predictor},
};
use burn_backend::ops::ConvOptions;
use cubecl::client::Client;
use cubecl::std::tensor::TensorHandle;
use cubecl::tune::{AutotuneOutput, LocalTuner, TunableSet, local_tuner};
use cubek::convolution::{
    components::ConvolutionOperation, kernels::tiled::CubeStagedConvSettings,
};

/// What one weight gradient race call hands every candidate: the operands and the gradient they
/// all write.
///
/// # Assumptions
///
/// `input` and `out_grad` are channels-last with their channels and spatial positions contiguous,
/// and share one float dtype. `weight_grad` is dense, channels-last, of the weight's shape and
/// holds no value a candidate reads. Every candidate overwrites all of it, so one that failed can
/// be followed by another.
#[derive(Clone)]
pub(crate) struct ConvWeightCall<const N: usize> {
    pub input: CubeTensor,
    pub out_grad: CubeTensor,
    pub weight_grad: CubeTensor,
    pub options: ConvOptions<N>,
}

/// What a candidate hands back: the gradient it wrote, and the client it lives on, which the
/// autotune checks read two candidates' gradients through.
#[derive(Clone)]
pub(super) struct ConvProduct {
    #[cfg_attr(not(feature = "autotune-checks"), allow(dead_code))]
    pub client: Client,
    #[cfg_attr(not(feature = "autotune-checks"), allow(dead_code))]
    pub handle: TensorHandle,
}

impl ConvProduct {
    pub(super) fn of<const N: usize>(call: &ConvWeightCall<N>) -> Self {
        Self {
            client: call.weight_grad.client.clone(),
            handle: call.weight_grad.clone().into(),
        }
    }
}

impl AutotuneOutput for ConvProduct {
    #[cfg(feature = "autotune-checks")]
    fn check_equivalence(&self, other: Self) -> Result<(), String> {
        crate::tune::check_equivalent(&self.client, self.handle.clone(), other.handle)
    }
}

/// What a candidate of the race is identified by: a tile setting, or any other kernel by name.
pub(super) type ConvIdentity = CandidateIdentity<CubeStagedConvSettings>;

static TUNER: LocalTuner<ConvKey, CubeTuneId> = local_tuner!("conv-weight");

/// Writes the weight gradient `call` states into `call.weight_grad` through its fastest
/// candidate, measuring first where no winner is settled for its key.
pub(crate) fn wgrad_race<const N: usize>(call: ConvWeightCall<N>) {
    let client = call.input.client.clone();
    let tune_id = CubeTuneId::new(&client, &call.input.device);
    let predictor = Predictor::on_device(&client);
    let tunables = TUNER.init(&tune_id, move || candidates::<N>(predictor.clone()));
    TUNER.execute(&tune_id, &client, tunables, call);
}

type Tunables<const N: usize> = TunableSet<ConvKey, ConvWeightCall<N>, ConvProduct, ConvIdentity>;

fn candidates<const N: usize>(predictor: Predictor) -> Tunables<N> {
    let hw = predictor.hardware().clone();
    let tiles = TileCandidate::list(&predictor, ConvolutionOperation::BackwardWeight);
    let mut autotune = Autotune::new(create_key::<N>);
    let group = autotune.group("conv", GroupPriority::DEFAULT);
    autotune
        .identified(&group, tiles, ConvIdentity::new, launch_tile::<N>)
        .prioritized(&group, kernels(&hw), |kernel: &KernelCandidate, call| {
            kernel.launch::<N>(call)
        })
        .floor(ConvIdentity::named("wgrad_direct_floor", launch_floor::<N>))
        .finish()
}

fn create_key<const N: usize>(call: &ConvWeightCall<N>) -> ConvKey {
    let ConvWeightCall {
        input,
        out_grad,
        weight_grad,
        options,
    } = call;
    let out_channels = weight_grad.meta.shape()[0];
    conv_key(
        input,
        weight_grad,
        out_grad,
        out_channels,
        options.groups,
        options,
    )
}
