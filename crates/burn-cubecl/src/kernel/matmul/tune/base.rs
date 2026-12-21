use super::{block_scaled, few_rows, few_rows_block_scaled, many_rows};
use crate::tune::{Autotune, CandidateIdentity, GroupPriority, Predictor};
use cubecl::CubeTuneId;
#[cfg(any(feature = "fusion", test))]
use cubecl::Device;
use cubecl::client::Client;
use cubecl::ir::ElemType;
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::launch::Decline;
use cubecl::tile::layout::ElemAlignment;
use cubecl::tune::{AutotuneOutput, LocalTuner, TunableSet, local_tuner};
use cubek::matmul::Matmul;
use cubek::matmul::kernels::tensor::{PlainTensor, StoredTensor};
use cubek::matmul::kernels::{
    MatmulKey, MatmulRace, MatmulReading, MatmulRoutineSettings, MatmulTensors, MatmulWorkspace,
    OperandLayout, OperandMetadata, TensorDequantizer,
};
use cubek::microkernel::matmul::{MatmulDestination, MatmulRowsKind};
use cubek::std::matmul_dimensions::{K, M, N};
use cubek::std::tune_key::LineAlignment;
use cubek::std::{Hardware, config::MatmulConfig};
use std::sync::Arc;

/// Inputs to one matmul autotune launch.
#[derive(Clone)]
pub struct MatmulTuneCall {
    /// Device hardware capabilities.
    pub hw: Hardware,
    /// Compute client owning the operand buffers.
    pub client: Client,
    /// Autotuner device identity.
    pub tune_id: CubeTuneId,
    /// Left-hand operand tensor.
    pub lhs: StoredTensor,
    /// Right-hand operand tensor.
    pub rhs: StoredTensor,
    /// Output element type.
    pub out: ElemType,
    /// Output destination buffer handle.
    pub destination: TensorHandle,
    /// Framework fallback dequantizer for schemes not streamed directly.
    pub dequantizer: Arc<dyn TensorDequantizer + Send + Sync>,
    /// Optional caller-owned scratch workspace for last-arrival launches.
    pub workspace: Option<MatmulWorkspace>,
}

impl MatmulTuneCall {
    fn reading(&self) -> MatmulReading {
        MatmulReading::from_config(
            MatmulConfig::get(),
            [&self.lhs, &self.rhs].map(|input| (input.kind(), input.logical_elem())),
        )
    }

    /// Builds the autotune key for this call.
    pub fn key(&self) -> MatmulKey {
        let lhs_meta = self.lhs.logical_meta([M, K]);
        let rhs_meta = self.rhs.logical_meta([K, N]);
        let out_plain = PlainTensor::from_handle(self.destination.clone());
        let out_align = LineAlignment::of(
            out_plain.elem_alignment(),
            ElemAlignment::at_start(out_plain.start_bytes(), out_plain.elem().size()),
        );
        MatmulKey::from_metadata(
            self.out,
            OperandMetadata {
                meta: &lhs_meta,
                kind: self.lhs.kind(),
                elem: self.lhs.logical_elem(),
                start_bytes: self.lhs.values().start_bytes(),
            },
            OperandMetadata {
                meta: &rhs_meta,
                kind: self.rhs.kind(),
                elem: self.rhs.logical_elem(),
                start_bytes: self.rhs.values().start_bytes(),
            },
            OperandLayout::Along(N),
            Some(out_align),
            out_plain.start_bytes(),
            MatmulDestination::Buffer,
            self.reading(),
            self.workspace.is_some() || Matmul::supports_workspace(&self.hw),
            None,
        )
    }

    /// Builds validated [`MatmulTensors`] writing into `self.destination`, attaching
    /// `self.workspace` when present.
    pub fn tensors(&self, rows_kind: MatmulRowsKind) -> Result<MatmulTensors, Decline> {
        let mut tensors = MatmulTensors::writing_into(
            &self.client,
            self.lhs.clone(),
            self.rhs.clone(),
            PlainTensor::from_handle(self.destination.clone()),
            rows_kind,
        )?
        .with_reading(self.reading());
        if let Some(workspace) = self.workspace.clone() {
            tensors = tensors.with_workspace(workspace);
        }
        Ok(tensors)
    }
}

/// Builds validated [`MatmulTensors`] for `settings`, lazily attaching a [`MatmulWorkspace`] only
/// when `call` provided none and `settings` is a workspace-backed routine admitting the problem.
pub(super) fn tensors_for_setting(
    call: &MatmulTuneCall,
    rows_kind: MatmulRowsKind,
    settings: MatmulRoutineSettings,
) -> Result<MatmulTensors, Decline> {
    let mut tensors = call.tensors(rows_kind)?;
    if tensors.workspace().is_none()
        && let Some(workspace) = MatmulWorkspace::allocate_for_setting(
            &call.client,
            &call.hw,
            &tensors.problem(),
            settings,
        )
    {
        tensors = tensors.with_workspace(workspace);
    }
    Ok(tensors)
}

/// The priority each autotune's routines ship at: a caller's to set, since which group a device
/// measures first is a deployment's call, and fixed for the process once an autotune is first
/// built. The block-scaled autotune races one kernel's settings in a group of its own; the few-rows
/// block-scaled one races at the few-rows priority.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MatmulAutotuneGroups {
    /// The few-rows autotune's.
    pub few_rows: GroupPriority,
    /// The many-rows autotune's.
    pub many_rows: GroupPriority,
}

impl Default for MatmulAutotuneGroups {
    fn default() -> Self {
        Self {
            few_rows: GroupPriority::DEFAULT,
            many_rows: GroupPriority::DEFAULT,
        }
    }
}

/// What a candidate of every autotune is identified by: a routine by its setting, which something
/// other than the tuner can launch again ([`fastest_routine`]), every other by its name.
pub(super) type RoutineIdentity = CandidateIdentity<MatmulRoutineSettings>;

/// Any autotune's candidates.
pub(super) type MatmulTunables =
    TunableSet<MatmulKey, MatmulTuneCall, MatmulProduct, RoutineIdentity>;

/// An autotune being built.
pub(super) type CandidateList = Autotune<MatmulKey, MatmulTuneCall, MatmulProduct, RoutineIdentity>;

/// What an autotune's candidate hands back: the product, and the client it lives on, which the
/// autotune checks read two candidates' products through.
#[derive(Clone)]
pub(super) struct MatmulProduct {
    /// Read only by the autotune checks.
    #[cfg_attr(not(feature = "autotune-checks"), allow(dead_code))]
    pub client: Client,
    pub handle: TensorHandle,
}

impl MatmulProduct {
    /// The product of the candidate that just launched into `handle`, a buffer of `client`.
    /// Every candidate writes the one shared destination and the checks compare after all have
    /// run, so under the checks the product holds a copy read back from the device, which syncs.
    ///
    /// # Errors
    ///
    /// Under the checks, where the destination does not read back.
    pub fn snapshot(client: Client, handle: TensorHandle) -> Result<Self, String> {
        #[cfg(feature = "autotune-checks")]
        let handle = {
            let bytes = client
                .read_one(handle.handle.clone())
                .map_err(|why| why.to_string())?;
            TensorHandle {
                handle: client.create(bytes),
                ..handle
            }
        };
        Ok(Self { client, handle })
    }
}

impl AutotuneOutput for MatmulProduct {
    #[cfg(feature = "autotune-checks")]
    fn check_equivalence(&self, other: Self) -> Result<(), String> {
        crate::tune::check_equivalent(&self.client, self.handle.clone(), other.handle)
    }
}

// A stored winner is read back under its table's name and its candidates' names (`autotunes.txt`).
// Table names carry a version suffix (`few-rows-v2`, `block-scaled-v2`) to separate cached entries
// across incompatible measurement or candidate layouts.
static FEW_ROWS_TUNER: LocalTuner<MatmulKey, CubeTuneId> = local_tuner!("few-rows-v2");
static MANY_ROWS_TUNER: LocalTuner<MatmulKey, CubeTuneId> = local_tuner!("many-rows");
static BLOCK_SCALED_TUNER: LocalTuner<MatmulKey, CubeTuneId> = local_tuner!("block-scaled-v2");
static FEW_ROWS_BLOCK_SCALED_TUNER: LocalTuner<MatmulKey, CubeTuneId> =
    local_tuner!("few-rows-block-scaled");

/// `call` through `race`'s fastest candidate, its groups at `groups`, measuring first where no
/// winner is settled for its key, writing into `call.destination`.
pub fn launch_tuned(
    race: MatmulRace,
    call: MatmulTuneCall,
    groups: MatmulAutotuneGroups,
) -> TensorHandle {
    let (tuner, tunables) = tunables(race, &call.client, &call.tune_id, groups);
    let destination = call.destination.clone();
    tuner.execute(&call.tune_id, &call.client, tunables, call.clone());
    destination
}

/// The routine, at its setting, `race` settled as the fastest for `key` on `client`'s `device`,
/// its groups at `groups`: `None` until the tuner has settled one for `key`, and where the winner
/// is no routine. What a caller that launches the routine itself, into a sink of its own, asks:
/// the fused matmul, or a custom operation that writes the product with an epilogue of its own.
///
/// # Guarantees
///
/// Reads the tuner and never races: a key no launch has settled yet answers `None`.
#[cfg(any(feature = "fusion", test))]
pub fn fastest_routine(
    race: MatmulRace,
    client: &Client,
    device: &Device,
    key: &MatmulKey,
    groups: MatmulAutotuneGroups,
) -> Option<MatmulRoutineSettings> {
    let tune_id = CubeTuneId::new(client, device);
    let (tuner, tunables) = tunables(race, client, &tune_id, groups);
    tuner.winner_identity(&tune_id, &tunables, key)?.routine()
}

/// `race`'s tuner and its candidates on `client`'s device, built on first touch.
///
/// The one place each set is built: a tuner caches a set per initializer type, so a second
/// `init` site would build a second set.
fn tunables(
    race: MatmulRace,
    client: &Client,
    tune_id: &CubeTuneId,
    groups: MatmulAutotuneGroups,
) -> (
    &'static LocalTuner<MatmulKey, CubeTuneId>,
    Arc<MatmulTunables>,
) {
    let predictor = Predictor::on_device(client);
    let (tuner, candidates): (_, fn(Predictor, MatmulAutotuneGroups) -> MatmulTunables) = match race
    {
        MatmulRace::FewRows => (&FEW_ROWS_TUNER, few_rows::candidates),
        MatmulRace::ManyRows => (&MANY_ROWS_TUNER, many_rows::candidates),
        MatmulRace::BlockScaled => (&BLOCK_SCALED_TUNER, block_scaled::candidates),
        MatmulRace::FewRowsBlockScaled => (
            &FEW_ROWS_BLOCK_SCALED_TUNER,
            few_rows_block_scaled::candidates,
        ),
    };
    let tunables = tuner.init(tune_id, move || candidates(predictor.clone(), groups));
    (tuner, tunables)
}

/// An autotune measured on the call itself, its candidates keyed as the call keys them.
pub(super) fn candidate_list() -> CandidateList {
    CandidateList::new(MatmulTuneCall::key)
}
