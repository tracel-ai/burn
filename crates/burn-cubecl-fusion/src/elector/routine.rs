//! Backend routine election interface ([`RoutineElector`]).

use super::InstalledElector;
use cubecl::{Device, client::Client};
use cubek::matmul::{MatmulKey, MatmulRace, MatmulRoutineSettings};
use cubek::reduce::{ReduceCandidate, ReduceKey};

/// Reads which routine the backend's unfused autotune elected for a problem, so a fused operation
/// launches the routine the unfused one settled.
///
/// # Assumptions
///
/// - `client` belongs to `device` on every call.
///
/// # Guarantees
///
/// - Where no elector is installed, no routine is elected for any problem, and every fused
///   operation that launches an elected routine runs its fallback instead.
/// - Only the first [`install`](Self::install) call in a process takes effect; later calls leave
///   the installed elector unchanged.
pub trait RoutineElector: Send + Sync {
    /// Returns the reduce routine elected by the unfused reduce autotune for `key` on `client`'s
    /// `device`.
    ///
    /// # Guarantees
    ///
    /// Returns `None` where no round in this process has settled `key`, or where the floor won it.
    fn elect_reduce(
        &self,
        client: &Client,
        device: &Device,
        key: &ReduceKey,
    ) -> Option<ReduceCandidate>;

    /// Returns the matmul routine elected by the unfused matmul `race` for `key` on `client`'s
    /// `device`.
    ///
    /// # Guarantees
    ///
    /// Returns `None` where no round in this process has settled `key`, or where the winner is not
    /// a standalone routine (such as the decoded floor).
    fn elect_matmul(
        &self,
        race: MatmulRace,
        client: &Client,
        device: &Device,
        key: &MatmulKey,
    ) -> Option<MatmulRoutineSettings>;

    /// Installs this elector for every fused operation in the process.
    ///
    /// # Guarantees
    ///
    /// The first install holds for the lifetime of the process; any subsequent install is a no-op.
    fn install(&'static self)
    where
        Self: Sized,
    {
        InstalledElector::global().install(self);
    }
}
