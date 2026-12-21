use super::{ConvIdentity, ConvKernel, ConvProduct, ConvRaceKey, KernelCandidate};
use crate::{
    CubeTuneId,
    kernel::conv::TileCandidate,
    tensor::CubeTensor,
    tune::{Autotune, GroupPriority, Predictor},
};
use cubecl::tune::{LocalTuner, TunableSet};
use cubek::convolution::components::ConvolutionOperation;

pub(crate) type ConvCandidates<I> = Autotune<ConvRaceKey, I, ConvProduct, ConvIdentity>;

pub(crate) type ConvTunables<I> = TunableSet<ConvRaceKey, I, ConvProduct, ConvIdentity>;

/// Adds the tile settings of `operation` and `kernels` to `autotune` as one group.
pub(crate) fn register<I, K>(
    mut autotune: ConvCandidates<I>,
    predictor: &Predictor,
    operation: ConvolutionOperation,
    kernels: Vec<KernelCandidate<K>>,
    launch_tile: fn(&TileCandidate, I) -> Result<ConvProduct, String>,
    launch_kernel: fn(&KernelCandidate<K>, I) -> Result<ConvProduct, String>,
) -> ConvCandidates<I>
where
    I: Clone + Send + Sync + 'static,
    K: ConvKernel,
{
    let tiles = TileCandidate::list(predictor, operation);
    let group = autotune.group("conv", GroupPriority::DEFAULT);
    autotune
        .identified(&group, tiles, ConvIdentity::new, launch_tile)
        .prioritized(&group, kernels, launch_kernel)
}

/// Runs `call` through `tuner`'s fastest candidate for its key, measuring first where no winner is
/// settled; `input` names the device.
pub(crate) fn race<I>(
    tuner: &'static LocalTuner<ConvRaceKey, CubeTuneId>,
    input: &CubeTensor,
    call: I,
    tunables: fn(Predictor) -> ConvTunables<I>,
) where
    I: Clone + Send + Sync + 'static,
{
    let client = input.client.clone();
    let tune_id = CubeTuneId::new(&client, &input.device);
    let predictor = Predictor::on_device(&client);
    let set = tuner.init(&tune_id, move || tunables(predictor.clone()));
    tuner.execute(&tune_id, &client, set, call);
}
