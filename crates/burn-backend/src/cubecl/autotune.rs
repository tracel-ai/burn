//! What every cubecl-backed autotune table shares, decided in one place: how its groups are built
//! ([`ordered_group`]), the roofline bounds a level settles for, and how far down its candidates a
//! round goes ([`Patience::for_level`]).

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

/// The group a table built on a [`TunableSet`] directly races its candidates in: one group at
/// one priority, its members measured in the order they are added, with the patience the
/// configured level gives every table ([`Patience::for_level`]), read when the group is built.
/// A member joins it at [`RACED_PRIORITY`].
///
/// # Guarantees
///
/// - The group's priority is [`RACED_PRIORITY`] for every key.
/// - Its patience is the one [`Patience::for_level`] gives the autotune level configured when the
///   group is built: a level set later leaves it unchanged.
pub fn raced_group<K: AutotuneKey>(name: &str) -> TuneGroup<K> {
    ordered_group(
        name,
        RACED_PRIORITY,
        Patience::for_level(&CubeClRuntimeConfig::get().autotune.level),
        BoundReach::Batch,
    )
}

/// The group `name`, whose candidates one round measures in the order of their priorities, best
/// first.
///
/// `patience` says when cubecl stops measuring them, and `reach` what a candidate confirmed under
/// the bounds' time limit ends, each in the passes its own doc names ([`Patience`],
/// [`BoundReach`]): the fixed-count pass, for one, ignores the patience.
///
/// # Guarantees
///
/// - The group's priority is `priority` for every key.
/// - Its candidates are ordered, not cut off ([`TuneGroup::ordered`]): every one at a
///   non-negative priority is in the group's one round.
/// - It reads no configuration: the group carries `patience` and `reach` as given, where
///   [`raced_group`] reads the configured level.
pub fn ordered_group<K: AutotuneKey>(
    name: &str,
    priority: i8,
    patience: Option<Patience>,
    reach: BoundReach,
) -> TuneGroup<K> {
    TuneGroup::ordered(
        name,
        move |_key| priority,
        OrderedSettings {
            patience,
            bound_reach: reach,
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
///
/// # Guarantees
///
/// - Configured for `Full` when called, it returns `set` with no bounds generator added.
/// - Configured for any other level, it adds one generator to `set`, which reads the
///   configuration again on every tune: it states `bounds` at the [`Thresholds`] configured then,
///   and an empty set of bounds once the level is `Full`.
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

    set.with_bounds(Arc::new(ConfiguredBoundsGenerator(bounds)))
}

/// The fractions of peak the configured autotune settles for, or `None` at `Full`.
fn configured_thresholds() -> Option<Thresholds> {
    let config = CubeClRuntimeConfig::get();

    match &config.autotune.level {
        AutotuneLevel::Full => None,
        _ => Some(Thresholds::for_config(&config.autotune)),
    }
}

struct ConfiguredBoundsGenerator<F>(F);

impl<K, I, F> BoundsGenerator<K, I> for ConfiguredBoundsGenerator<F>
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
