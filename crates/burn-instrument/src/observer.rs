#[cfg(feature = "instrument")]
use alloc::boxed::Box;
#[cfg(feature = "instrument")]
use burn_autodiff::scope::ScopeCapturer;

use crate::Bounds;

/// What a measured run does with the components it enters.
///
/// Implemented by whoever is measuring; the seam knows nothing about reports, devices or
/// kernels. The component side of what a runtime's launch observer is to its kernels.
///
/// A callback must not install or end a `ComponentObservation` on its thread, nor call an
/// annotated method: the thread's observer slot is borrowed while it runs.
// Neither `Send` nor `Sync`: an observer lives in the slot of the thread that installed it and is
// never shared, so requiring either would force interior mutability on implementors that do not
// need it.
pub trait ComponentObserver {
    /// A component was entered, at the path formed by every tag still open.
    fn enter(&self, declared: Declaration<'_>);
    /// The most recently entered component was left.
    fn exit(&self);
    /// Whether the components entered evaluate their bounds for this observer. A bounds function
    /// may read values back, so an observer of a run it times says no, taking the floors from a
    /// pricing run of its own.
    fn prices(&self) -> bool {
        true
    }
    /// Whether the components entered evaluate their bounds at the lead's share (see
    /// [`pricing_lead`]): what an observer of a pricing run of a sharded compute device's lead
    /// asks for.
    fn prices_lead(&self) -> bool {
        false
    }
}

/// An observer shared with whoever reads it once the run is over, installed as the observer
/// itself.
#[cfg(feature = "std")]
impl<O: ComponentObserver + ?Sized> ComponentObserver for std::sync::Arc<O> {
    fn enter(&self, declared: Declaration<'_>) {
        (**self).enter(declared);
    }
    fn exit(&self) {
        (**self).exit();
    }
    fn prices(&self) -> bool {
        (**self).prices()
    }
    fn prices_lead(&self) -> bool {
        (**self).prices_lead()
    }
}

/// What one entry of a component declares about itself.
///
/// A struct rather than a parameter list: [`label`](Self::label) and [`site`](Self::site) are
/// both strings, and a call that swapped them would compile.
#[derive(Clone, Copy, Debug)]
pub struct Declaration<'a> {
    /// What the component is called.
    ///
    /// Components merge on this alone among siblings, so a stack of identical layers is one component
    /// entered once per layer rather than a subtree per layer.
    pub label: &'a str,
    /// Which of several executions served this entry, where that is chosen at call time.
    ///
    /// Not part of the component's identity: a component that routed two ways is still one
    /// component, with a histogram of variants.
    pub variant: Option<&'a str>,
    /// Where this entry is written: the module and the function, as
    /// `my_model::attention::forward`.
    ///
    /// Not part of the component's identity either. Two entry points merged under one label is what a
    /// reader wants for a stack, and also how a component comes to hold two different jobs, so a
    /// report can name a component's sites without undoing the merge. Two types in one module with a
    /// method of the same name share a site.
    pub site: &'static str,
    /// The floor for running this entry alone, where the component declares one. `None` is a
    /// component that is timed and not scored.
    pub bounds: Option<Bounds>,
}

#[cfg(feature = "instrument")]
std::thread_local! {
    /// Whether this thread is observed, kept apart from the observer so the unobserved path is
    /// one read rather than a borrow.
    ///
    /// Per thread, not process-wide: an observer belongs to the thread that installed it, and a
    /// global flag would let one thread arm the annotations of another holding no observer, or
    /// let a run ending on one thread stop the observation of a run still going on another.
    static OBSERVED: core::cell::Cell<bool> = const { core::cell::Cell::new(false) };
    static OBSERVER: core::cell::RefCell<Option<Box<dyn ComponentObserver>>> =
        const { core::cell::RefCell::new(None) };
    /// Whether the bounds being evaluated on this thread price the lead's share.
    static PRICING_LEAD: core::cell::Cell<bool> = const { core::cell::Cell::new(false) };
    /// Whether those bounds have asked [`pricing_lead`] since the share was set.
    static LEAD_ASKED: core::cell::Cell<bool> = const { core::cell::Cell::new(false) };
    /// Whether the bounds of the entry about to be made passed [`LeadPricing::priced`].
    static LEAD_FLOOR: core::cell::Cell<bool> = const { core::cell::Cell::new(false) };
    /// Whether the backward bounds of the entry about to be made passed
    /// [`LeadPricing::priced_backward`].
    static LEAD_BACKWARD_FLOOR: core::cell::Cell<bool> = const { core::cell::Cell::new(false) };
}

/// Whether the bounds being evaluated price the lead's share: the work of the first member of a
/// sharded compute device, whose times and peaks a report reads such a run by.
///
/// On a sharded compute device of several members, the instrument prices a run twice, for the
/// device and for the lead. [`tensor_dims`](crate::tensor_dims) and
/// [`tensor_bytes`](crate::tensor_bytes) answer for the share being priced, so one declaration
/// prices both; a floor that cannot price the lead's share of what it was handed returns `None`
/// where this is `true`.
///
/// # Guarantees
///
/// `false` everywhere but in a component's `bounds` evaluated in the lead's pricing run, and
/// inside [`price_at_lead`]. A lead floor is kept only where its evaluation asked this, itself or
/// through [`tensor_dims`](crate::tensor_dims): one that never asked priced the device, not the
/// lead. [`tensor_bytes`](crate::tensor_bytes) answers without asking, since a floor written for
/// one device reads its bytes through it and its shapes whole.
pub fn pricing_lead() -> bool {
    let pricing = lead_share_priced();
    #[cfg(feature = "instrument")]
    LEAD_ASKED.with(|asked| asked.set(asked.get() || pricing));
    pricing
}

/// Whether the lead's share is being priced, read without asking [`pricing_lead`].
pub(crate) fn lead_share_priced() -> bool {
    #[cfg(feature = "instrument")]
    return PRICING_LEAD.with(core::cell::Cell::get);
    #[cfg(not(feature = "instrument"))]
    false
}

/// Whether the entry being made has a lead floor, which only the next entry may claim.
fn take_lead_floor() -> bool {
    #[cfg(feature = "instrument")]
    return LEAD_FLOOR.with(|floor| floor.replace(false));
    #[cfg(not(feature = "instrument"))]
    false
}

/// Whether the entry being made has a lead floor for its backward, which only the next entry may
/// claim.
fn take_lead_backward_floor() -> bool {
    #[cfg(feature = "instrument")]
    return LEAD_BACKWARD_FLOOR.with(|floor| floor.replace(false));
    #[cfg(not(feature = "instrument"))]
    false
}

/// What `price` returns with the lead's share priced, as a component's bounds are in the lead's
/// pricing run of a sharded compute device: how a floor's share at the lead is read outside an
/// instrumented run, as a test of it does.
#[cfg(feature = "instrument")]
pub fn price_at_lead<T>(price: impl FnOnce() -> T) -> T {
    let _lead = Observing.price_lead();
    price()
}

/// The lead's share, priced on this thread until the guard drops, which restores the pricing it
/// was made inside. See [`pricing_lead`].
#[doc(hidden)]
#[must_use = "the lead's share is priced only while this guard lives"]
pub struct LeadPricing {
    /// Whether the share was priced, and asked for, when this guard was made.
    #[cfg(feature = "instrument")]
    enclosing: (bool, bool),
    _thread: core::marker::PhantomData<*const ()>,
}

impl LeadPricing {
    /// `bounds`, where their evaluation asked [`pricing_lead`], as the floor of the next entry.
    pub fn priced(self, bounds: Option<Bounds>) -> Option<Bounds> {
        #[cfg(feature = "instrument")]
        return self.priced_as(bounds, &LEAD_FLOOR);
        #[cfg(not(feature = "instrument"))]
        return bounds.and(None);
    }

    /// `bounds`, where their evaluation asked [`pricing_lead`], as the floor of the next entry's
    /// backward.
    pub fn priced_backward(self, bounds: Option<Bounds>) -> Option<Bounds> {
        #[cfg(feature = "instrument")]
        return self.priced_as(bounds, &LEAD_BACKWARD_FLOOR);
        #[cfg(not(feature = "instrument"))]
        return bounds.and(None);
    }
}

#[cfg(feature = "instrument")]
impl LeadPricing {
    /// `bounds`, where their evaluation asked [`pricing_lead`], marked in `floor` as kept.
    fn priced_as(
        self,
        bounds: Option<Bounds>,
        floor: &'static std::thread::LocalKey<core::cell::Cell<bool>>,
    ) -> Option<Bounds> {
        let asked = LEAD_ASKED.with(core::cell::Cell::get);
        floor.with(|floor| floor.set(asked));
        bounds.filter(|_| asked)
    }
}

#[cfg(feature = "instrument")]
impl Drop for LeadPricing {
    fn drop(&mut self) {
        let (pricing, asked) = self.enclosing;
        PRICING_LEAD.with(|lead| lead.set(pricing));
        LEAD_ASKED.with(|inner| inner.set(asked || inner.get()));
    }
}

/// The observation of this thread, or `None` when nothing observes it.
///
/// Called on every entry of an annotated method, so the unobserved path is a single
/// thread-local read.
#[inline]
pub fn observing() -> Option<Observing> {
    #[cfg(feature = "instrument")]
    return OBSERVED.with(core::cell::Cell::get).then_some(Observing);
    #[cfg(not(feature = "instrument"))]
    return None;
}

/// A scoped change to component observation on **this thread**.
///
/// Installs an observer or suspends observation until the guard drops, restoring the previous
/// observer even if the scope unwinds. Other threads' component observation is unaffected.
/// Without the `instrument` feature, the guard is inert and observers cannot be installed.
///
/// Neither `Send` nor `Sync`: it restores the slot of the thread that made it, and dropped on
/// another thread it would stop observing one that holds no observer.
#[must_use = "the previous observation is restored as soon as this guard is dropped"]
pub struct ComponentObservation {
    /// The observer this one replaced, put back on drop.
    #[cfg(feature = "instrument")]
    replaced: Option<Box<dyn ComponentObserver>>,
    _thread: core::marker::PhantomData<*const ()>,
}

#[cfg(feature = "instrument")]
impl ComponentObservation {
    /// Install `observer` for this thread.
    ///
    /// An observation started inside another replaces it until its guard drops, and the outer
    /// observer then sees the components again: each guard puts back what it replaced, so guards
    /// drop in the reverse order they were made, as scopes drop them.
    ///
    /// From then on, every backward run on any thread enters each of its steps at the path of the
    /// component its operation was recorded in.
    pub fn new(observer: Box<dyn ComponentObserver>) -> Self {
        crate::backward::ComponentScopeCapturer.install();
        Self::replace(Some(observer))
    }

    /// `None` suspends observation until the guard restores it, including on unwind.
    fn replace(observer: Option<Box<dyn ComponentObserver>>) -> Self {
        let enabled = observer.is_some();
        let replaced = OBSERVER.with(|slot| slot.replace(observer));
        OBSERVED.with(|observed| observed.set(enabled));
        Self {
            replaced,
            _thread: core::marker::PhantomData,
        }
    }
}

#[cfg(feature = "instrument")]
impl Drop for ComponentObservation {
    fn drop(&mut self) {
        let replaced = self.replaced.take();
        OBSERVED.with(|observed| observed.set(replaced.is_some()));
        // Dropped outside the slot's borrow, so an observer whose drop touches the slot does not
        // find it borrowed.
        let ended = OBSERVER.with(|slot| slot.replace(replaced));
        drop(ended);
    }
}

/// The observation of this thread, handed to an annotated method by [`observing`].
#[derive(Clone, Copy, Debug)]
pub struct Observing;

impl Observing {
    /// Open a tag for the component being entered. It closes when the returned guard drops, so
    /// an early return cannot leave one open.
    ///
    /// In the lead's pricing run of a sharded compute device, `declared` keeps its bounds only
    /// where `#[compute]` priced them at the lead's share: an entry made by hand has no lead floor.
    #[inline]
    pub fn enter(self, declared: Declaration<'_>) -> Tag {
        self.enter_keeping(declared, |observer, bounds| {
            let kept = bounds.filter(|_| take_lead_floor() || !observer.prices_lead());
            (kept, kept.map(Bounds::backward))
        })
    }

    /// Open a tag for the component being entered, as [`enter`](Self::enter) does, with
    /// `backward` as the bounds of its backward rather than [`Bounds::backward`] of its own.
    ///
    /// In the lead's pricing run of a sharded compute device, `backward` is kept only where
    /// `#[compute]` priced it at the lead's share.
    #[inline]
    pub fn enter_with_backward(self, declared: Declaration<'_>, backward: Option<Bounds>) -> Tag {
        self.enter_keeping(declared, |observer, bounds| {
            let lead = observer.prices_lead();
            let kept = bounds.filter(|_| take_lead_floor() || !lead);
            (
                kept,
                backward.filter(|_| take_lead_backward_floor() || !lead),
            )
        })
    }

    /// Whether the component being entered should evaluate its bounds. See
    /// [`ComponentObserver::prices`].
    #[inline]
    pub fn prices(self) -> bool {
        let mut prices = false;
        Self::with_observer(|observer| prices = observer.prices());
        prices
    }

    /// Whether the component being entered evaluates its bounds at the lead's share. See
    /// [`ComponentObserver::prices_lead`].
    #[inline]
    pub fn prices_lead(self) -> bool {
        let mut prices = false;
        Self::with_observer(|observer| prices = observer.prices_lead());
        prices
    }

    /// Price the lead's share until the guard drops, while a component's bounds are evaluated in
    /// the lead's pricing run. See [`pricing_lead`].
    #[doc(hidden)]
    #[inline]
    pub fn price_lead(self) -> LeadPricing {
        LeadPricing {
            #[cfg(feature = "instrument")]
            enclosing: (
                PRICING_LEAD.with(|lead| lead.replace(true)),
                LEAD_ASKED.with(|asked| asked.replace(false)),
            ),
            _thread: core::marker::PhantomData,
        }
    }

    /// Suspend observation while a bounds expression runs, so its annotated helpers
    /// do not become entries of the model. Dropping the guard restores observation.
    #[doc(hidden)]
    #[inline]
    pub fn suspend(self) -> ComponentObservation {
        #[cfg(feature = "instrument")]
        return ComponentObservation::replace(None);
        #[cfg(not(feature = "instrument"))]
        ComponentObservation {
            _thread: core::marker::PhantomData,
        }
    }
}

impl Observing {
    /// Opens a tag for `declared` with its bounds kept as they are, the lead's share already
    /// priced where the lead is: a backward's bounds, declared by its forward. Its own backward,
    /// a backward of a backward, has no bounds.
    #[cfg(feature = "instrument")]
    pub(crate) fn enter_priced(self, declared: Declaration<'_>) -> Tag {
        self.enter_keeping(declared, |_, bounds| (bounds, None))
    }

    /// Opens a tag for `declared`, with the bounds `kept` keeps of the declared ones for the
    /// observer, and the bounds of its backward.
    fn enter_keeping(
        self,
        declared: Declaration<'_>,
        kept: impl FnOnce(&dyn ComponentObserver, Option<Bounds>) -> (Option<Bounds>, Option<Bounds>),
    ) -> Tag {
        #[cfg(feature = "instrument")]
        let mut opened = false;
        Self::with_observer(|observer| {
            #[cfg_attr(not(feature = "instrument"), allow(unused_variables))]
            let (bounds, backward) = kept(observer, declared.bounds);
            observer.enter(Declaration { bounds, ..declared });
            // After the observer, so an observer that panics leaves no component open.
            #[cfg(feature = "instrument")]
            {
                crate::open::open(&declared, backward);
                opened = true;
            }
        });
        Tag {
            #[cfg(feature = "instrument")]
            opened,
            _thread: core::marker::PhantomData,
        }
    }

    #[cfg_attr(not(feature = "instrument"), allow(unused_variables))]
    fn with_observer(call: impl FnOnce(&dyn ComponentObserver)) {
        #[cfg(feature = "instrument")]
        OBSERVER.with(|slot| {
            if let Some(observer) = slot.borrow().as_ref() {
                call(observer.as_ref());
            }
        });
    }
}

/// An open component tag. Closes on drop.
///
/// Neither `Send` nor `Sync`, like the guard that installs an observer: it closes the component on the
/// observer of the thread that drops it, which has to be the thread that opened it.
#[must_use = "a tag closes as soon as it is dropped, so it has to outlive the body"]
pub struct Tag {
    /// Whether entering it opened a component on this thread, which dropping it closes.
    #[cfg(feature = "instrument")]
    opened: bool,
    _thread: core::marker::PhantomData<*const ()>,
}

impl Drop for Tag {
    fn drop(&mut self) {
        #[cfg(feature = "instrument")]
        if self.opened {
            crate::open::close_innermost();
        }
        Observing::with_observer(|observer| observer.exit());
    }
}

#[cfg(all(test, feature = "instrument"))]
mod tests {
    use super::*;
    use crate::observed::installed;

    /// A thread no observer was installed on is not observed, so annotated methods take the one-read
    /// path.
    #[test]
    fn nothing_is_observed_until_an_observer_is_installed() {
        assert!(observing().is_none());
    }

    /// A failed bounds calculation must not disable observation for subsequent components.
    #[test]
    fn observation_is_restored_after_bounds_panic() {
        let (seen, _observation) = installed();
        let failed = std::panic::catch_unwind(|| {
            let _suspended = observing().unwrap().suspend();
            panic!("bounds failed");
        });
        assert!(failed.is_err());

        drop(
            observing()
                .expect("observation restored")
                .enter(Declaration {
                    label: "after panic",
                    variant: None,
                    site: "test::forward",
                    bounds: None,
                }),
        );
        assert_eq!(seen.events(), ["+after panic:-:-", "-"]);
    }

    /// A tag closes when its guard drops, so children close before their parent and an early return
    /// cannot leave one open.
    #[test]
    fn a_tag_closes_when_its_guard_drops() {
        let (seen, _observation) = installed();

        let observing = observing().expect("installed above");
        {
            let _outer = observing.enter(Declaration {
                label: "attention",
                variant: Some("flash"),
                site: "test::attend",
                bounds: Some(Bounds {
                    read: 6,
                    write: 2,
                    flops: 2,
                }),
            });
            let _inner = observing.enter(Declaration {
                label: "qkv",
                variant: None,
                site: "test::project",
                bounds: None,
            });
        }

        assert_eq!(
            seen.events(),
            ["+attention:flash:8", "+qkv:-:-", "-", "-"],
            "children close before their parent"
        );
    }

    /// Dropping the observation stops observing the thread, so a run that panicked cannot leave it
    /// observed by an observer nobody holds.
    #[test]
    fn dropping_the_guard_stops_observing() {
        {
            let (_seen, _observation) = installed();
            assert!(observing().is_some());
        }
        assert!(
            observing().is_none(),
            "a run that panicked must not leave the thread observed"
        );
    }

    /// An observation inside another hands the thread back to the outer one when it ends, so the
    /// outer observer still sees the tags it opened close.
    #[test]
    fn a_nested_observation_hands_the_thread_back_to_the_outer_one() {
        let declared = |label| Declaration {
            label,
            variant: None,
            site: "test::forward",
            bounds: None,
        };
        let (outer, _observation) = installed();
        let block = observing()
            .expect("installed above")
            .enter(declared("block"));
        {
            let (inner, _observation) = installed();
            drop(
                observing()
                    .expect("installed above")
                    .enter(declared("probe")),
            );
            assert_eq!(inner.events(), ["+probe:-:-", "-"]);
        }
        drop(block);

        assert_eq!(
            outer.events(),
            ["+block:-:-", "-"],
            "the outer observer sees the components again once the inner one ends, so its open tag closes on it"
        );
        assert!(
            observing().is_some(),
            "and the thread is still observed by it"
        );
    }

    /// An observation belongs to its thread: one starting or ending elsewhere neither observes this
    /// thread nor stops its own observation.
    #[test]
    fn an_observation_on_another_thread_neither_starts_nor_stops_this_one() {
        let (mine, _observation) = installed();

        std::thread::spawn(|| {
            assert!(
                observing().is_none(),
                "another thread's observation is not this one's"
            );
            let (_theirs, _observation) = installed();
        })
        .join()
        .expect("the other thread ran");

        let observing =
            observing().expect("an observation that ended elsewhere must not stop this one");
        drop(observing.enter(Declaration {
            label: "attention",
            variant: None,
            site: "test::attend",
            bounds: None,
        }));
        assert_eq!(mine.events(), ["+attention:-:-", "-"]);
    }
}
