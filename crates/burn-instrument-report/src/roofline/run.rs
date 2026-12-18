//! The roofline applied to a run: what each component is held to, and how those floors add
//! up the tree.

use std::collections::HashSet;
use std::time::Duration;

use burn_instrument::{
    Bounds, Breakdown, Component, ComponentPath, FusedElsewhere, FusedShare, Peaks,
};

use super::{Floor, Score};
use crate::reading::{HeldBounds, TimeReading};

/// The roofline of one run: every component held against its device's peaks — its floor and
/// its score — and the floors of the ladder's two rungs below it.
pub(crate) struct Roofline<'a> {
    /// The run's peaks, with any impossible reading dropped.
    peaks: Peaks,
    /// What the work no floor prices stands at.
    reading: TimeReading,
    /// Which declared bounds each component is held to.
    held_bounds: HeldBounds,
    /// The components whose work ran in a fused kernel recorded elsewhere: all of it, and their
    /// floors are set aside, or part of it, and they are not scored. See
    /// [`fused_elsewhere`](Self::fused_elsewhere).
    fused_elsewhere: FusedElsewhere<'a>,
}

impl<'a> Roofline<'a> {
    pub(crate) fn new(breakdown: &'a Breakdown, peaks: Peaks, reading: TimeReading) -> Self {
        Self {
            peaks,
            reading,
            held_bounds: HeldBounds::new(breakdown, reading),
            fused_elsewhere: match reading {
                TimeReading::Lead => breakdown.fused_elsewhere_on_lead(),
                TimeReading::InPlace
                | TimeReading::ApportionedOnto { .. }
                | TimeReading::Serialized => breakdown.fused_elsewhere(),
            },
        }
    }

    /// The peaks the run is scored against, with any impossible reading dropped.
    pub(crate) fn peaks(&self) -> &Peaks {
        &self.peaks
    }

    /// Which declared bounds each component is held to.
    pub(crate) fn held_bounds(&self) -> HeldBounds {
        self.held_bounds
    }

    /// The components whose work ran in a fused kernel recorded elsewhere — on a
    /// component above them, or outside every component.
    ///
    /// One whose work [all](FusedShare::All) ran there ran nothing, so it has no time to
    /// score and its declared floor is set aside: the work it declared is in the kernel that
    /// carried it out, which stands at what it took on the component that holds it. Counting
    /// the floor as well would price that work twice.
    ///
    /// One whose work [partly](FusedShare::Part) ran there keeps its floor, which the ladder
    /// counts in place of the kernel, but has no score: its time is only the part it ran
    /// itself, and its floor's percentage of that is no reading of anything.
    pub(crate) fn fused_elsewhere(&self) -> &FusedElsewhere<'a> {
        &self.fused_elsewhere
    }

    /// This component's floor and the wall that sets it, when it declared bounds, at the lead for
    /// all its work ([`HeldBounds::of_all_its_work`]), and the device was probed — whatever it
    /// measured. See [`Floor`].
    pub(crate) fn floor_of(&self, component: &Component) -> Option<Floor> {
        (self.held_bounds.of_all_its_work(component))
            .then(|| Floor::new(self.priced(component)?, &self.peaks))
            .flatten()
    }

    /// Score one component against its binding wall, over its apportioned share of
    /// the clean run.
    ///
    /// `None` where nothing under the component was timed: a percentage over
    /// zero measured time is not a percentage. `None` too where part of its
    /// work was timed elsewhere. See [`fused_elsewhere`](Self::fused_elsewhere).
    pub(crate) fn score_of(&self, component: &Component) -> Option<Score> {
        let measured = self.reading.apportioned(component);
        let partly_fused = self.fused_elsewhere.share(component) == Some(FusedShare::Part);
        let whole = self.held_bounds.of_all_its_work(component);
        (!measured.is_zero() && !partly_fused && whole)
            .then(|| Score::new(self.priced(component)?, measured, &self.peaks))
            .flatten()
    }

    /// Whether anything under `component` is priced — whether, that is, its own
    /// floor has parts to be read against.
    ///
    /// The question [`deepest_floor`](Self::deepest_floor) descends on and the
    /// worklist ranks on, asked once so the two cannot disagree about which
    /// components are composites.
    pub(crate) fn composite(&self, component: &Component) -> bool {
        component
            .children
            .iter()
            .any(|child| self.held_bounds.bounds(child).is_some() || self.composite(child))
    }

    /// The floor of the finest-grained declarations under `component` — every
    /// component at its own roof, taken as deep as the tree prices one.
    ///
    /// Falls back to the component's own floor where nothing below declares one, and
    /// to its measured time where nothing does at all: a component nobody
    /// priced cannot be claimed back, so it counts at what it cost.
    pub(crate) fn deepest_floor(&self, component: &Component) -> Duration {
        if self.composite(component) {
            return self.parts_floor(component, Self::deepest_floor);
        }
        self.own_floor(component)
            .unwrap_or(self.reading.apportioned(component))
    }

    /// The floor of the outermost priced components under `component` — each at
    /// its own floor, which assumes perfect fusion inside it.
    ///
    /// Descends through a component that declares none, so an unpriced root
    /// — the model itself — does not hide the priced components under it and
    /// leave the fusion rung equal to the kernel one. What such a component
    /// launched itself stands at what the device spent on it, as in
    /// [`deepest_floor`](Self::deepest_floor).
    pub(crate) fn outermost_floor(&self, component: &Component) -> Duration {
        if let Some(floor) = self.own_floor(component) {
            return floor;
        }
        match self.composite(component) {
            true => self.parts_floor(component, Self::outermost_floor),
            false => self.reading.apportioned(component),
        }
    }

    /// A composite's floor read through its parts: each child at `child_floor`, and what
    /// `component` launched itself that no part prices.
    ///
    /// Whatever the children did not account for is this component's own work, and no
    /// declaration prices it — so it stands, at what the device spent on it.
    fn parts_floor(
        &self,
        component: &Component,
        child_floor: fn(&Self, &Component) -> Duration,
    ) -> Duration {
        component
            .children
            .iter()
            .map(|child| child_floor(self, child))
            .sum::<Duration>()
            + self.reading.apportion(self.unpriced_kernel_time(component))
    }

    /// This component's own floor, the ladder's: over the entries that declared one, a lower
    /// bound even where [`floor_of`](Self::floor_of) withholds it.
    fn own_floor(&self, component: &Component) -> Option<Duration> {
        Floor::new(self.priced(component)?, &self.peaks).map(|floor| floor.time)
    }

    /// What `component` is held to, unless its work all ran elsewhere. See
    /// [`fused_elsewhere`](Self::fused_elsewhere).
    fn priced(&self, component: &Component) -> Option<Bounds> {
        match self.fused_elsewhere.share(component) {
            Some(FusedShare::All) => None,
            Some(FusedShare::Part) | None => self.held(component),
        }
    }

    /// What `component` is held to: its declared bounds, inheriting the arithmetic
    /// of its parts when its own declared arithmetic is zero.
    ///
    /// Fusion removes traffic, never arithmetic, so a composite that prices
    /// only the traffic it must move — the whole model does, rather than
    /// restate every operator's formula — still has every multiply-add beneath
    /// it to do. Everything a component is scored against goes through here, so its
    /// floor and its percentage cannot be of two different bounds.
    fn held(&self, component: &Component) -> Option<Bounds> {
        let own = self.held_bounds.bounds(component)?;
        let (flops, fp4_flops) = match (
            own.total_flops() == 0,
            self.held_bounds.parts_bounds(component),
        ) {
            (true, Some(parts)) => (parts.flops, parts.fp4_flops),
            _ => (own.flops, own.fp4_flops),
        };
        Some(Bounds {
            flops,
            fp4_flops,
            ..own
        })
    }

    /// Device time in `component`'s own kernels that no declaration beneath it
    /// prices — what a rung counts at measured time because nothing else
    /// counts it.
    ///
    /// A kernel that fused components' work is recorded on their closest
    /// common parent, and where every component it names is still priced —
    /// it ran kernels of its own besides — the rung already counts that work
    /// at their floors: counting the kernel's time as well would price the
    /// same work twice and lift the rung above the run. Where any of them is
    /// not, the kernel stands at what it took, like the rest of this
    /// component's own work. A component whose work all ran in it is not:
    /// its floor is set aside, so the kernel is what counts its work. And a
    /// kernel that also carried this component's own work stands at what it
    /// took whatever it names, since no floor below prices that part of it.
    fn unpriced_kernel_time(&self, component: &Component) -> Duration {
        let priced: HashSet<ComponentPath> = component
            .descendants()
            .into_iter()
            .filter(|(_, below)| self.priced(below).is_some())
            .map(|(path, _)| path)
            .collect();
        component
            .kernels
            .iter()
            .filter(|kernel| {
                kernel.fuses.is_empty()
                    || kernel.fuses_own
                    || !kernel.fuses.iter().all(|path| priced.contains(path))
            })
            .map(|kernel| self.reading.kernel_time(kernel))
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use burn_instrument::{Bounds, Breakdown, Component, ComputePeak, Peaks, Unplaced};
    use burn_tensor::FloatDType;

    use super::*;
    use crate::roofline::Bound;

    fn test_component(label: &str, bounds: Bounds, children: Vec<Component>) -> Component {
        Component {
            label: label.into(),
            variants: Vec::new(),
            sites: Vec::new(),
            bounds: Some(bounds),
            lead_bounds: None,
            lead_entries: 0,
            entries: 1,
            children,
            kernels: Vec::new(),
            own_wait: Duration::ZERO,
        }
    }

    fn test_breakdown(tree: Vec<Component>) -> Breakdown {
        Breakdown {
            tree,
            untagged: Vec::new(),
            end_of_run: Vec::new(),
            outside_wait: Duration::ZERO,
            host_timed: false,
            timed_alone: false,
            unplaced: Unplaced::default(),
            unfused: false,
            per_member: None,
            reshardings: Vec::new(),
        }
    }

    fn test_peaks() -> Peaks {
        Peaks {
            copy_bytes_per_s: Some(1000.0e9),
            flops: Some(ComputePeak {
                per_s: 200.0e12,
                dtype: FloatDType::BF16,
            }),
            block_scaled_fp4_flops_per_s: Some(1600.0e12),
            ..Peaks::default()
        }
    }

    #[test]
    fn a_composite_without_own_arithmetic_inherits_its_parts_fp4_flops() {
        let child = test_component(
            "fp4 linear",
            Bounds {
                read: 1_000,
                write: 1_000,
                flops: 0,
                fp4_flops: 1_600_000_000_000,
            },
            Vec::new(),
        );
        let parent = test_component(
            "model",
            Bounds {
                read: 1_000,
                write: 1_000,
                flops: 0,
                fp4_flops: 0,
            },
            vec![child],
        );
        let breakdown = test_breakdown(vec![parent]);
        let roofline = Roofline::new(&breakdown, test_peaks(), TimeReading::InPlace);
        let floor = roofline
            .floor_of(&breakdown.tree[0])
            .expect("the composite declared bounds");
        assert_eq!(floor.bound, Bound::Flops);
        assert!(
            (floor.time.as_secs_f64() - 0.001).abs() < 1e-9,
            "{:?}",
            floor.time
        );
    }

    #[test]
    fn a_composite_declaring_its_own_arithmetic_does_not_double_count_child_fp4_flops() {
        let child = test_component(
            "fp4 linear",
            Bounds {
                read: 1_000,
                write: 1_000,
                flops: 0,
                fp4_flops: 1_600_000_000_000,
            },
            Vec::new(),
        );
        let parent = test_component(
            "block",
            Bounds {
                read: 1_000,
                write: 1_000,
                flops: 200_000_000_000,
                fp4_flops: 0,
            },
            vec![child],
        );
        let breakdown = test_breakdown(vec![parent]);
        let roofline = Roofline::new(&breakdown, test_peaks(), TimeReading::InPlace);
        let floor = roofline
            .floor_of(&breakdown.tree[0])
            .expect("the composite declared bounds");
        // Own 200 GFLOP at 200 TFLOP/s = 1 ms, NOT 1 ms + 1 ms from child's fp4_flops.
        assert_eq!(floor.bound, Bound::Flops);
        assert!(
            (floor.time.as_secs_f64() - 0.001).abs() < 1e-9,
            "{:?}",
            floor.time
        );
    }
}
