//! What every cubecl-backed autotune table shares, decided in one place: the roofline bounds a
//! level settles for, and how far down its candidates a round goes ([`Patience::for_level`]).

use alloc::{sync::Arc, vec::Vec};
use core::time::Duration;
use cubecl::{
    config::{CubeClRuntimeConfig, RuntimeConfig, autotune::AutotuneLevel},
    tune::{
        AutotuneKey, BoundReach, Bounds, BoundsGenerator, OrderedSettings, Patience, Thresholds,
        TunableSet, TuneGroup, TuneInputs,
    },
};

/// The priority the candidates of a [`raced_group`] sit at: one level, so a round over them is
/// their order of registration.
pub const RACED_PRIORITY: i8 = 0;

/// How far Burn's ordered groups race. The CI budget limits successful measurements per group,
/// while candidates that reject the problem leave room for others. CI disables the persistent
/// cache so winners chosen under the budget are used only by the current process.
/// `minimum_candidates` is the number of successful candidates the group needs to retain.
pub fn autotune_patience(minimum_candidates: usize) -> Option<Patience> {
    let ci_budget: Option<usize> = {
        #[cfg(feature = "std")]
        {
            std::env::var("BURN_CI_AUTOTUNE_CANDIDATES")
                .ok()
                .and_then(|value| value.parse().ok())
                .filter(|&limit| limit > 0)
        }
        #[cfg(not(feature = "std"))]
        {
            None
        }
    };

    if let Some(limit) = ci_budget {
        return Some(Patience {
            min_measured_count: limit.max(minimum_candidates),
            max_miss_count: 0,
            wait_for_priority_drop: false,
        });
    }

    Patience::for_level(&CubeClRuntimeConfig::get().autotune.level)
}

/// The group a table built on a [`TunableSet`] directly races its candidates in: one group at
/// one priority, its members measured in the order they are added, with [`autotune_patience`]
/// read when the group is built.
/// A member joins it at [`RACED_PRIORITY`].
pub fn raced_group<K: AutotuneKey>(name: &str) -> TuneGroup<K> {
    TuneGroup::ordered(
        name,
        |_key| RACED_PRIORITY,
        OrderedSettings {
            // Fused matmul and reduction register their unfused fallback first.
            patience: autotune_patience(2),
            bound_reach: BoundReach::Batch,
        },
    )
}

/// Registers `bounds`, which states a problem's roofline, on `set`, so a round ends at the first
/// candidate that runs close enough to peak, unless autotune is configured for
/// [`AutotuneLevel::Full`].
///
/// At `Full` no generator is registered at all, so the tuner reports no bounds instead of an empty
/// set of them: logs and records then say bounds were off. The level is read again on every tune,
/// so a level changed through [`RuntimeConfig::set`] after the tuner was built still applies,
/// except that a tuner built at `Full` holds no generator to apply it to.
pub fn with_roofline_bounds<K, I, Out, F>(
    set: TunableSet<K, I, Out>,
    bounds: F,
) -> TunableSet<K, I, Out>
where
    K: AutotuneKey,
    I: TuneInputs,
    Out: 'static,
    F: for<'a> Fn(&K, &I::At<'a>, Thresholds) -> Bounds + Send + Sync + 'static,
{
    if configured_thresholds().is_none() {
        return set;
    }

    set.with_bounds(Arc::new(AtConfiguredLevel(bounds)))
}

/// The fractions of peak the configured autotune settles for, or `None` at `Full`.
fn configured_thresholds() -> Option<Thresholds> {
    let config = CubeClRuntimeConfig::get();

    match &config.autotune.level {
        AutotuneLevel::Full => None,
        _ => Some(Thresholds::for_config(&config.autotune)),
    }
}

struct AtConfiguredLevel<F>(F);

impl<K, I, F> BoundsGenerator<K, I> for AtConfiguredLevel<F>
where
    K: 'static,
    I: TuneInputs,
    F: for<'a> Fn(&K, &I::At<'a>, Thresholds) -> Bounds + Send + Sync + 'static,
{
    fn generate<'a>(&self, key: &K, inputs: &I::At<'a>) -> Bounds {
        match configured_thresholds() {
            Some(thresholds) => (self.0)(key, inputs, thresholds),
            // The level was switched to `Full` after the tuner was built.
            None => Bounds {
                bounds: Vec::new(),
                launch_overhead: Duration::ZERO,
            },
        }
    }
}
