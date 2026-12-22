use super::{ConvKernel, ConvRaceKey, KernelCandidate};
use crate::{
    CubeDevice, CubeTuneId,
    kernel::conv::TileCandidate,
    tune::{Autotune, CandidateIdentity, CheckedOutput, GroupPriority, HasDestination, Predictor},
};
use cubecl::tune::{LocalTuner, TunableSet, TuneGroup};
use cubek::convolution::{
    components::ConvolutionOperation, kernels::tiled::CubeStagedConvSettings,
};

/// What a candidate of a race is identified by: a tile setting, or any other kernel by name.
pub(crate) type ConvIdentity = CandidateIdentity<CubeStagedConvSettings>;

pub(crate) type ConvCandidates<I> = Autotune<ConvRaceKey, I, CheckedOutput, ConvIdentity>;

pub(crate) type ConvTunables<I> = TunableSet<ConvRaceKey, I, CheckedOutput, ConvIdentity>;

/// The one group a race's candidates are tried in.
pub(crate) fn conv_group<I>(autotune: &mut ConvCandidates<I>) -> TuneGroup<ConvRaceKey>
where
    I: Clone + Send + Sync + 'static,
{
    autotune.group("conv", GroupPriority::DEFAULT)
}

/// Adds the tile settings of `operation` and `kernels` to `group` of `autotune`.
pub(crate) fn register<I, K>(
    autotune: ConvCandidates<I>,
    group: &TuneGroup<ConvRaceKey>,
    predictor: &Predictor,
    operation: ConvolutionOperation,
    kernels: Vec<KernelCandidate<K>>,
    launch_tile: fn(&TileCandidate, I) -> Result<CheckedOutput, String>,
    launch_kernel: fn(&KernelCandidate<K>, I) -> Result<CheckedOutput, String>,
) -> ConvCandidates<I>
where
    I: Clone + Send + Sync + 'static,
    K: ConvKernel,
{
    let tiles = TileCandidate::list(predictor, operation);
    autotune
        .identified(group, tiles, ConvIdentity::new, launch_tile)
        .prioritized(group, kernels, launch_kernel)
}

/// Runs `call` through `tuner`'s fastest candidate for its key, measuring first where no winner is
/// settled, and delivers its product to the call's destination; `device` is the one its buffers
/// are on.
pub(crate) fn race<I>(
    tuner: &'static LocalTuner<ConvRaceKey, CubeTuneId>,
    device: &CubeDevice,
    call: I,
    tunables: fn(Predictor) -> ConvTunables<I>,
) where
    I: HasDestination + Clone + Send + Sync + 'static,
{
    let client = call.client();
    let tune_id = CubeTuneId::new(&client, device);
    let predictor = Predictor::on_device(&client);
    let set = tuner.init(&tune_id, move || tunables(predictor.clone()));
    let out = call.destination();
    let product = tuner.execute(&tune_id, &client, set, call);
    product.deliver(&out);
}
