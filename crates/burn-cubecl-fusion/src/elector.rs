//! Unified routine elector reading `cubek-compose` autotune winners installed by the backend.

use cubecl::{Device, client::Client};
use cubek::compose::{CompositionKey, PlanSettings};
use std::sync::OnceLock;

static ELECTOR: OnceLock<&'static dyn RoutineElector> = OnceLock::new();

/// Reads which [`PlanSettings`] the backend's autotuner elected for a [`CompositionKey`].
pub trait RoutineElector: Send + Sync {
    /// Elected [`PlanSettings`] for `key` on `client`'s `device`, or `None` if unsettled.
    fn elect(
        &self,
        client: &Client,
        device: &Device,
        key: &CompositionKey<()>,
    ) -> Option<PlanSettings>;

    /// Install this elector globally for the rest of the process.
    fn install(&'static self)
    where
        Self: Sized,
    {
        let _ = ELECTOR.set(self);
    }
}

/// Look up the elected [`PlanSettings`] for `key`, or `None` when no elector is installed.
#[allow(dead_code)]
pub(crate) fn elected(
    client: &Client,
    device: &Device,
    key: &CompositionKey<()>,
) -> Option<PlanSettings> {
    ELECTOR.get()?.elect(client, device, key)
}
