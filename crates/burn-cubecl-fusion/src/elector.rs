//! The routines the backend's unfused autotunes elected, as a fused operation reads them
//! ([`RoutineElector`]).
//!
//! The autotunes of cubek's routines are the backend's, which depends on this crate, so a fused
//! operation cannot reach their tuners; the backend installs an elector that reads them instead.

use cubecl::{Device, client::Client};
use cubek::matmul::kernels::plan::MatmulCall;
use cubek::matmul::kernels::select::MatmulAutotune;
use cubek::matmul::kernels::{MatmulRoutineSettings, MatmulStrategy};
use cubek::reduce::kernels::{ReduceCandidate, ReduceKey, RowPipelineKey, RowPipelineStrategy};
use std::sync::OnceLock;

/// The elector the backend installed ([`ElectorRegistry::install`] / [`RoutineElector::install`]).
static ELECTOR: OnceLock<&'static dyn RoutineElector> = OnceLock::new();

/// Unified routine election request passed to [`RoutineElector::elect`].
pub enum RoutineElectionRequest<'a> {
    /// Request the elected matmul routine for `call` under `autotune`.
    Matmul {
        autotune: MatmulAutotune,
        call: &'a MatmulCall,
    },
    /// Request the elected reduce candidate for `key` on `(client, device)`.
    Reduce {
        client: &'a Client,
        device: &'a Device,
        key: &'a ReduceKey,
    },
    /// Request the elected row-pipeline strategy for `key` on `(client, device)`.
    RowPipeline {
        client: &'a Client,
        device: &'a Device,
        key: &'a RowPipelineKey,
    },
}

/// Unified elected operation strategy returned by [`RoutineElector::elect`].
#[derive(Debug, Clone)]
pub enum ElectedStrategy {
    /// Elected tiled matmul strategy.
    Matmul(MatmulStrategy),
    /// Elected reduce candidate.
    Reduce(ReduceCandidate),
    /// Elected co-partitioned row-pipeline strategy.
    RowPipeline(RowPipelineStrategy),
}

/// Process-wide registry latching the backend's [`RoutineElector`].
pub struct ElectorRegistry;

impl ElectorRegistry {
    /// Install `elector` for the rest of the process. The first call latches; subsequent calls
    /// are no-ops.
    pub fn install(elector: &'static dyn RoutineElector) {
        let _ = ELECTOR.set(elector);
    }

    /// Query the installed elector for `request`, or `None` if no elector is installed or no
    /// autotune winner has settled.
    pub fn elect(request: &RoutineElectionRequest<'_>) -> Option<ElectedStrategy> {
        ELECTOR.get()?.elect(request)
    }
}

/// Reads which routine the backend's unfused autotune elected for a problem, so a fused operation
/// launches the routine the unfused one settled.
///
/// # Guarantees
///
/// Where no elector is installed, no routine is elected for any problem, and every fused
/// operation that launches an elected routine runs its fallback instead.
pub trait RoutineElector: Send + Sync {
    /// The reduce routine, at its setting, the unfused reduce's autotune elected for the
    /// reductions `key` describes on `client`'s `device`: `None` where no round in this process
    /// has settled the key, or the floor won it.
    fn elect_reduce(
        &self,
        client: &Client,
        device: &Device,
        key: &ReduceKey,
    ) -> Option<ReduceCandidate>;

    /// The matmul routine, at its setting, the unfused matmul's `autotune` race elected for
    /// `call`'s key on its device: `None` where no round in this process has settled the key, or
    /// the winner is no routine of cubek's alone (the floor, a candidate decoding its inputs
    /// first).
    fn elect_matmul(
        &self,
        autotune: MatmulAutotune,
        call: &MatmulCall,
    ) -> Option<MatmulRoutineSettings>;

    /// Unified election entry point delegating to the per-family queries by default.
    fn elect(&self, request: &RoutineElectionRequest<'_>) -> Option<ElectedStrategy> {
        match request {
            RoutineElectionRequest::Matmul { autotune, call } => self
                .elect_matmul(*autotune, call)
                .map(|settings| ElectedStrategy::Matmul(MatmulStrategy::Routine(settings))),
            RoutineElectionRequest::Reduce {
                client,
                device,
                key,
            } => self
                .elect_reduce(client, device, key)
                .map(ElectedStrategy::Reduce),
            RoutineElectionRequest::RowPipeline { .. } => {
                Some(ElectedStrategy::RowPipeline(RowPipelineStrategy::Auto))
            }
        }
    }

    /// Make this the elector every fused operation reads, for the rest of the process. The first
    /// install holds; a later one changes nothing.
    fn install(&'static self)
    where
        Self: Sized,
    {
        ElectorRegistry::install(self);
    }
}

/// The reduce routine the installed elector reads as elected for `key`
/// ([`RoutineElector::elect_reduce`]), or `None` where none is installed.
pub(crate) fn elected_reduce(
    client: &Client,
    device: &Device,
    key: &ReduceKey,
) -> Option<ReduceCandidate> {
    ELECTOR.get()?.elect_reduce(client, device, key)
}

/// The matmul routine the installed elector reads as elected for `call` on `autotune`
/// ([`RoutineElector::elect_matmul`]), or `None` where none is installed.
pub(crate) fn elected_matmul(
    autotune: MatmulAutotune,
    call: &MatmulCall,
) -> Option<MatmulRoutineSettings> {
    ELECTOR.get()?.elect_matmul(autotune, call)
}
