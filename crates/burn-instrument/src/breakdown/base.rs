//! What an instrumented run leaves behind: the components it entered, the
//! kernels each launched, and what the instrument itself can say about how
//! far those numbers are to be trusted.

use std::collections::HashMap;
use std::time::Duration;

use burn_tensor::ReshardingTally;
use serde::{Deserialize, Serialize};

use crate::Bounds;
use crate::component_path::ComponentPath;

use super::{FusedElsewhere, FusedShare};

/// One instrumented run, broken down by component.
///
/// What [`Instrument::breakdown`] returns: data only, so a breakdown
/// recorded from a run and one written out in a test are the same kind of
/// value.
///
#[cfg_attr(
    feature = "cubecl",
    doc = "[`Instrument::breakdown`]: crate::Instrument::breakdown"
)]
#[cfg_attr(not(feature = "cubecl"), doc = concat!("[`Instrument::breakdown`]: ", concat!("https://docs.rs/burn-instrument/", env!("CARGO_PKG_VERSION"), "/burn_instrument/struct.Instrument.html#method.breakdown")))]
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Breakdown {
    /// The components the instrumented run entered.
    pub tree: Vec<Component>,
    /// Kernels the run launched under no component at all, and fused kernels
    /// that carried out work from outside every component or across two roots,
    /// named for the components they did carry out (see [`Kernel::fuses`]).
    pub untagged: Vec<Kernel>,
    /// Kernels the sync ending the run ran: fused work the last components
    /// left queued, which no op after them was there to seal. See
    /// [`Instrument::breakdown`].
    ///
    #[cfg_attr(
        feature = "cubecl",
        doc = "[`Instrument::breakdown`]: crate::Instrument::breakdown"
    )]
    #[cfg_attr(not(feature = "cubecl"), doc = concat!("[`Instrument::breakdown`]: ", concat!("https://docs.rs/burn-instrument/", env!("CARGO_PKG_VERSION"), "/burn_instrument/struct.Instrument.html#method.breakdown")))]
    pub end_of_run: Vec<Kernel>,
    /// How long the device waited on the host before the untagged kernels
    /// and the end of the run's — the idle time no component is charged with. See
    /// [`Component::own_wait`].
    // Stored as `waited_outside`, the key version 1 files carry.
    #[serde(rename = "waited_outside", with = "super::nanoseconds")]
    pub outside_wait: Duration,
    /// Whether any launch was timed on the host rather than the device.
    ///
    /// wgpu budgets its timestamp query sets and falls back to a host timer
    /// when they run out, and a host timing is wall around a blocking submit —
    /// submission and sync included, so a run with one reads several times
    /// its device time.
    pub host_timed: bool,
    /// Whether any launch was timed alone — read back as it launched, or by a
    /// host timer — so the kernels ran one at a time and their sum is not a
    /// pipelined run's device time.
    ///
    /// Decides how the components are read: in place, a component's milliseconds are its
    /// kernels' own and the clean run splits into device and host; alone, the
    /// device times are only good as proportions and are apportioned onto the
    /// clean run instead.
    pub timed_alone: bool,
    /// Kernel time that reached the recorder under a different component from the
    /// launch it timed, or a timing that came back empty, so no component
    /// could account for it.
    ///
    /// Each timing is kept beside the component that counted its launch and read
    /// back once the run is over, so this is zero unless a runtime hands one
    /// over somewhere else. Reported rather than assumed, because
    /// [`total_time`](Self::total_time) is the denominator of every apportioned
    /// millisecond in a report.
    pub unplaced: Unplaced,
    /// Whether the instrumented run ran without fusion — no fusion linked, or a
    /// device whose ops do not go through it.
    ///
    /// Each graph has its own way of being read wrong, and the breakdown says
    /// which one ran. Unfused, it is a graph production does not run: what a
    /// fused kernel would do across two components is charged to each of them.
    /// Fused, it is production's graph, and a kernel that carried out several
    /// components' work is charged to their closest common parent, or outside
    /// every component where they share none — so a component whose work all
    /// fused reads zero, and the kernel that did it is listed elsewhere.
    pub unfused: bool,
    /// What each member of a sharded compute device did over the run, and what its collectives
    /// cost each member; or, for an `Instrument::for_devices` run, each distinct device it was
    /// given, in the order each first appears.
    /// `None` for a device of one, whose figures are the rest of the breakdown's. A sharded
    /// compute device whose members are one device has one lane.
    ///
    /// A sharded compute device's members run at once, so the components' times sum every
    /// member's kernels and are no one device's time: the slowest member's is what the run's wall
    /// holds. Devices that run in turn, as a model split by layers runs them, add up instead.
    ///
    /// Partial where [`timed_alone`](Self::timed_alone) is set: launches ran one at a time.
    pub per_member: Option<PerMember>,
    /// On a sharded compute device, the operations that asked for an input in another sharding,
    /// one that sends part of it between members: what most of [`PerMember::collectives`]
    /// carry out. One entry per operation and pair of shardings, in the order each was first
    /// seen on the device; empty on any other device, and without this crate's `shard` feature.
    pub reshardings: Vec<ReshardingTally>,
}

impl Breakdown {
    /// Every kernel of the run: the ones under a component, then the
    /// untagged ones and the ones the end of the run ran.
    pub fn kernels(&self) -> impl Iterator<Item = &Kernel> {
        self.tree
            .iter()
            .flat_map(Component::walk)
            .flat_map(|(_, component)| &component.kernels)
            .chain(&self.untagged)
            .chain(&self.end_of_run)
    }

    /// The kernels that launched and measured no time at all.
    ///
    /// A launch the device ran took some time, so a zero is a timing the
    /// instrument lost rather than a fast kernel — and every component it sits under,
    /// every share and the device total are short by it. Distinct from
    /// [`unplaced`](Self::unplaced), which is time that arrived with no component to
    /// go to: this is a component whose time never arrived.
    pub fn untimed(&self) -> impl Iterator<Item = &Kernel> {
        self.kernels()
            .filter(|kernel| kernel.launches > 0 && kernel.total.is_zero())
    }

    /// What the device spent on this run: every kernel, summed.
    pub fn total_time(&self) -> Duration {
        self.kernels().map(|kernel| kernel.total).sum()
    }

    /// How long the device waited on the host across the instrumented run,
    /// between every pair of kernels: what [`Component::own_wait`] is apportioned
    /// by.
    pub fn total_wait(&self) -> Duration {
        self.tree
            .iter()
            .map(Component::total_wait)
            .sum::<Duration>()
            + self.outside_wait
    }

    /// The components whose work ran in a fused kernel recorded elsewhere: named by a
    /// kernel on a component above them or outside every component, or holding one
    /// that is.
    ///
    /// [`All`](FusedShare::All) of it where no kernel is under the component — a
    /// component between the kernel and the ones it names did no work of its own
    /// either. Such a component ran nothing, so its floor is the kernel's that carried
    /// its work, and a report sets the component's own aside.
    ///
    /// [`Part`](FusedShare::Part) of it where the component ran kernels besides: a
    /// stack of layers whose first layer's projection ran alone and whose others fused
    /// with the residual add is one component, holding one launch and named by the
    /// fused kernel for the rest. Its time is only what it ran itself, and its floor
    /// prices every entry, so a report does not score the one against the other.
    ///
    /// Asked of the kernels rather than inferred from a zero: a component that
    /// registered no device work — views and reshapes — also has no kernel, and
    /// its zero is its time; and a component whose own kernels lost their timings
    /// also reads zero, though it ran them.
    pub fn fused_elsewhere(&self) -> FusedElsewhere<'_> {
        self.fused_where(|_| true)
    }

    /// [`fused_elsewhere`](Self::fused_elsewhere) as the lead of a sharded compute device ran it,
    /// counting only the kernels with time on its lane: another member can fuse work the lead runs
    /// on its own, as where only the first member adds a bias.
    pub fn fused_elsewhere_on_lead(&self) -> FusedElsewhere<'_> {
        self.fused_where(|kernel| kernel.members.first().is_some_and(|lead| !lead.is_zero()))
    }

    /// Every component of the run, depth-first, each with its path from the root: what
    /// tells two same-named components apart, and what a comparison keys a component of one
    /// run against another by.
    pub fn components(&self) -> Vec<(ComponentPath, &Component)> {
        let mut out = Vec::new();
        for root in &self.tree {
            let at = ComponentPath::new([root.label.as_str()]);
            out.push((at.clone(), root));
            root.descend(&at, &mut out);
        }
        out
    }
}

impl Breakdown {
    /// See [`fused_elsewhere`](Self::fused_elsewhere), counting only the kernels that `ran`.
    fn fused_where(&self, ran: impl Fn(&Kernel) -> bool) -> FusedElsewhere<'_> {
        /// Whether `kernel` carried out work at `path` or below it.
        fn names(kernel: &Kernel, path: &ComponentPath) -> bool {
            kernel.fuses.iter().any(|fused| fused.starts_with(path))
        }
        let components = self.components();
        let by_path: HashMap<&ComponentPath, &Component> = components
            .iter()
            .map(|(path, component)| (path, *component))
            .collect();
        components
            .iter()
            .filter_map(|(path, component)| {
                let ran_nothing = component
                    .walk()
                    .iter()
                    .all(|(_, component)| !component.kernels.iter().any(&ran));
                // An ancestor's kernels name `component` by the labels between the
                // two: a bare label would also match a same-named component under
                // another branch of the same ancestor, and a mixed stack's dense and
                // sparse `down` are both `down`.
                let labels: Vec<&str> = path.labels().collect();
                let named_above = (1..labels.len()).any(|depth| {
                    let ancestor = by_path
                        .get(&ComponentPath::new(labels[..depth].iter().copied()))
                        .expect("every prefix of a component's path is a component");
                    let below = ComponentPath::new(labels[depth..].iter().copied());
                    (ancestor.kernels.iter()).any(|kernel| ran(kernel) && names(kernel, &below))
                });
                // Outside every component, a kernel names a component by its path
                // from the root.
                let named_outside = self
                    .untagged
                    .iter()
                    .chain(&self.end_of_run)
                    .any(|kernel| ran(kernel) && names(kernel, path));
                let share = match ran_nothing {
                    true => FusedShare::All,
                    false => FusedShare::Part,
                };
                (named_above || named_outside).then_some((*component, share))
            })
            .collect()
    }
}

/// One kernel a component launched: what it is called, how many times it ran,
/// and what the device spent on it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Kernel {
    /// The name the kernel gives itself, in full — shortened for display only,
    /// so two kernels that abbreviate alike are still counted apart.
    pub name: String,
    /// Launches, across every entry of the component.
    pub launches: usize,
    /// Device time across those launches.
    #[serde(with = "super::nanoseconds")]
    pub total: Duration,
    /// The part of [`total`](Self::total) that ran on each timing lane of a sharded compute
    /// device, indexed as [`PerMember::members`], up to the last lane it ran on. Empty on a device
    /// of one.
    #[serde(with = "super::nanoseconds::each")]
    pub members: Vec<Duration>,
    /// The launches whose timing each lane holds, indexed as [`members`](Self::members).
    pub member_launches: Vec<usize>,
    /// The components below the component it is recorded on whose work it carried
    /// out, in first-seen order, each by its path from that component — or from the
    /// root, for a kernel outside every component.
    ///
    /// A fused kernel is recorded on the closest common parent of the
    /// components whose work it did, and that component's own work is its by
    /// placement, so a kernel on a parent naming one child did the child's
    /// work and the parent's. Empty for a kernel that did one component's work
    /// on that component.
    pub fuses: Vec<ComponentPath>,
    /// Whether, besides the components [`fuses`](Self::fuses) names, it carried out
    /// work the component it is recorded on registered itself — a residual add fused
    /// with its child's. That work is priced by no component below, so the kernel
    /// stands at what it took even where every component it names is priced.
    pub fuses_own: bool,
}

/// Which execution served some of a component's entries, and how many.
///
/// A component is merged on its **label**, which is its identity; the variant says
/// which of several executions ran under it. So `attention core ×9` staying one
/// component while eight entries took the tile kernel and one took tensor ops is the
/// intended reading — the alternative, a component per execution, would be two components
/// whose times a reader has to add back together to get the component's.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Variant {
    /// What the execution calls itself.
    pub name: String,
    /// Entries it served, across the whole run.
    pub entries: usize,
}

/// One component as the instrumented run recorded it: what it declared, and what it took.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Component {
    /// What the component is called — its label, or its type.
    pub label: String,
    /// Which executions served its entries, in first-seen order. Empty for a
    /// component that declares no variant, which is most of them.
    pub variants: Vec<Variant>,
    /// The call sites this component was entered from, in first-seen order.
    ///
    /// One for almost every component. More than one is a **merge**: two entries
    /// written in different places landed on one label, and the component now holds
    /// the sum of both. That is what a reader wants for a stack of layers and is also
    /// how a component comes to hold two different jobs, so the merge stands and a
    /// report names the sites, which is what points at a split when there is
    /// one to make.
    ///
    /// A site is a *function*: one entered many times is one site, so this sees
    /// two entry points and not two roles.
    pub sites: Vec<String>,
    /// The sum of what every entry declared it should cost at best, or `None`
    /// when the component declares none.
    ///
    /// Summed rather than checked for agreement because a component is legally
    /// entered at several shapes in one run: chunked prefill runs a full chunk
    /// and a padded tail, and both are real work the component has to account for.
    #[serde(deserialize_with = "Option::deserialize")]
    pub bounds: Option<Bounds>,
    /// The sum of what every entry declared the lead of a sharded compute device should cost at
    /// best, summed as [`bounds`](Self::bounds) is. `None` when the component declares none, which
    /// on a sharded compute device leaves it unscored.
    #[serde(deserialize_with = "Option::deserialize")]
    pub lead_bounds: Option<Bounds>,
    /// How many entries declared a [`lead_bounds`](Self::lead_bounds). Fewer than
    /// [`entries`](Self::entries) leaves it a floor of part of the component's time.
    pub lead_entries: usize,
    /// How many times the run entered it.
    pub entries: usize,
    /// The components it entered, in first-seen order.
    pub children: Vec<Component>,
    /// The kernels recorded on this component, in first-seen order: its own work, and
    /// fused kernels that carried out several of its descendants' work, which
    /// land on their closest common parent (see [`Kernel::fuses`]).
    ///
    /// A component with children of its own can still launch kernels directly
    /// — the reshapes and residual adds between them — and those are exactly
    /// the work no child accounts for.
    pub kernels: Vec<Kernel>,
    /// How long the device sat idle, in the instrumented run, before the
    /// [`kernels`](Self::kernels) recorded on this component — waiting on the
    /// host to issue them.
    ///
    /// Idle time is charged to the kernel that ended it: that launch is what
    /// the device was waiting for. It is the instrumented run's, whose host also
    /// records every launch, so as an absolute it includes the instrumentation;
    /// as a share of every gap it says which components the device waited on,
    /// which is what a clean run's host time is split by.
    // Stored as `waited`, the key version 1 files carry.
    #[serde(rename = "waited", with = "super::nanoseconds")]
    pub own_wait: Duration,
}

impl Component {
    /// Every component below this one, depth-first, each with its path from here —
    /// the form a kernel on this component names it by in [`Kernel::fuses`].
    ///
    /// Not [`walk`](Self::walk), which yields a depth and not a path: two components
    /// at one depth under different parents can share a label, and telling those
    /// apart is the whole reason a kernel records a path.
    pub fn descendants(&self) -> Vec<(ComponentPath, &Component)> {
        let mut out = Vec::new();
        self.descend(&ComponentPath::default(), &mut out);
        out
    }

    /// The components below this one, which sits at `at`, onto `out`. See
    /// [`descendants`](Self::descendants).
    fn descend<'a>(&'a self, at: &ComponentPath, out: &mut Vec<(ComponentPath, &'a Component)>) {
        for child in &self.children {
            let path = at.child(&child.label);
            out.push((path.clone(), child));
            child.descend(&path, out);
        }
    }

    /// How long the device waited on the host before every kernel under this
    /// component, its children's included. See [`own_wait`](Self::own_wait).
    pub fn total_wait(&self) -> Duration {
        self.own_wait
            + self
                .children
                .iter()
                .map(|child| child.total_wait())
                .sum::<Duration>()
    }

    /// Device time in the [`kernels`](Self::kernels) recorded on this
    /// component: its own work, and fused kernels that carried out its
    /// descendants' work together.
    pub fn own_time(&self) -> Duration {
        self.kernels.iter().map(|kernel| kernel.total).sum()
    }

    /// Device time in every kernel under this component, its children's
    /// included.
    ///
    /// **This is the only time a component has.** Nothing drains at its
    /// boundaries, so a clock around its host call would measure how fast the
    /// host registered ops, not what the device spent. The kernels are what the
    /// device actually ran, and their sum across a run comes out within a few
    /// percent of the clean run's wall time, which is the cross-check that says
    /// so.
    ///
    /// Zero for a component whose work all fused with another's: the kernel
    /// that did both is on their closest common parent, and counted there.
    pub fn total_time(&self) -> Duration {
        self.own_time()
            + self
                .children
                .iter()
                .map(|child| child.total_time())
                .sum::<Duration>()
    }

    /// The sum of this component's children's bounds, which is what it would
    /// cost with no fusion between them.
    ///
    /// A composite's own bounds assume perfect fusion *within itself* and so
    /// sits strictly below this. The gap is the intermediate traffic a perfect
    /// fuser would delete — the rung of the ladder that no faster kernel can
    /// recover.
    pub fn parts_bounds(&self) -> Option<Bounds> {
        summed(self.children.iter().filter_map(|child| child.bounds))
    }

    /// The sum of this component's children's lead bounds, as
    /// [`parts_bounds`](Self::parts_bounds) sums their bounds.
    pub fn lead_parts_bounds(&self) -> Option<Bounds> {
        summed(self.children.iter().filter_map(|child| child.lead_bounds))
    }

    /// Every component under and including this one, depth-first, with its depth.
    pub fn walk(&self) -> Vec<(usize, &Component)> {
        fn descend<'a>(
            component: &'a Component,
            depth: usize,
            out: &mut Vec<(usize, &'a Component)>,
        ) {
            out.push((depth, component));
            for child in &component.children {
                descend(child, depth + 1, out);
            }
        }
        let mut out = Vec::new();
        descend(self, 0, &mut out);
        out
    }
}

/// The sum of `parts`, or `None` when there are none.
fn summed(parts: impl Iterator<Item = Bounds>) -> Option<Bounds> {
    parts.reduce(|sum, part| sum + part)
}

/// What each member of a sharded compute device, or each device a run is timed across, did over
/// an instrumented run.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PerMember {
    /// Each timing lane, in the order of the first member on it. Members sharing a device share
    /// its lane, so the first lane is always the lead's. Every member is on exactly one lane.
    pub members: Vec<MemberTime>,
    /// Whether the members worked at once or in turn.
    pub schedule: MemberSchedule,
    /// The device time of kernels that ran on no member's device: credited to their components,
    /// on no member.
    #[serde(with = "super::nanoseconds")]
    pub off_members: Duration,
    /// The collectives the run issued, one entry per origin, operation, path and size, in the
    /// order each was first issued.
    pub collectives: Vec<CollectiveTime>,
}

/// How the members of a run shared its work, which decides what a component's time is.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum MemberSchedule {
    /// All at once, as a sharded compute device's do: the run took its busiest member's time.
    #[default]
    Concurrent,
    /// One after another, as a model split by layers across devices: the run took the sum of its
    /// members' times.
    Sequential,
}

/// What one member of a sharded compute device, or one device a run is timed across, did over an
/// instrumented run.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MemberTime {
    /// The members timed on this lane, in member order: more than one where members share a
    /// device. Lane 0 holds member 0.
    pub members: Vec<usize>,
    /// The device time of the kernels that ran on it.
    #[serde(with = "super::nanoseconds")]
    pub on_device: Duration,
    /// How long its device sat idle between them: waiting on the host, or on a collective.
    #[serde(with = "super::nanoseconds")]
    pub idle: Duration,
}

/// The collectives of one origin, operation, path and size over an instrumented run, and what
/// they cost each member of a sharded compute device.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CollectiveTime {
    /// Where the collectives were issued, kept apart as kernels are.
    pub origin: CollectiveOrigin,
    /// The operation as the runtime names it, such as `all_reduce`.
    pub operation: String,
    /// How they ran.
    pub path: CollectivePath,
    /// The size of one member's source, in bytes: the root's for a broadcast.
    pub bytes: u64,
    /// How many ran.
    pub count: usize,
    /// What they cost each timing lane, indexed as [`PerMember::members`].
    ///
    /// Only a native collective has parts, so an emulated or skipped one reads zero here: an
    /// emulated one's transfers and kernels are timed as kernels, and a skipped one ran nothing.
    pub members: Vec<CollectiveMemberTime>,
}

/// Where a collective was issued: the component open on the thread that issued it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum CollectiveOrigin {
    /// Under the component at this path from the root.
    Component(ComponentPath),
    /// With no component open.
    Untagged,
    /// During the sync that ends the run.
    EndOfRun,
}

/// How a collective ran.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum CollectivePath {
    /// Over the runtime's device transport, one part per member.
    Native {
        /// What runs the transport, such as `Nccl` or `Rccl`.
        transport: String,
    },
    /// As transfers and kernels, without a device transport.
    Emulated {
        /// Why the device transport does not run it.
        why: String,
    },
    /// Not at all: a skip guard held one of its devices.
    Skipped,
}

/// What a sharded compute device's collectives of one kind cost one member.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CollectiveMemberTime {
    /// The device time of its parts, each from when its inputs were written to when it ended,
    /// waiting for its peers included.
    #[serde(with = "super::nanoseconds")]
    pub part: Duration,
    /// How long its compute stream sat blocked on them: the share of their time no kernel hid.
    #[serde(with = "super::nanoseconds")]
    pub exposed: Duration,
}

/// Kernel time that could not be credited to a component — a timing that reached the
/// recorder under a different attribution from the launch it measured, or a
/// window that came back with no timing in it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Unplaced {
    /// How many timings had nowhere to go.
    pub timings: usize,
    /// What they came to.
    #[serde(with = "super::nanoseconds")]
    pub total: Duration,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A composite's parts move more than the whole, and must: the difference is the intermediate a
    /// perfect fuser never lands, which is the rung of the ladder only fusion recovers.
    #[test]
    fn a_composites_parts_are_summed_for_the_fusion_rung() {
        let component = Component {
            variants: Vec::new(),
            sites: Vec::new(),
            label: "feed-forward".into(),
            bounds: Some(Bounds {
                read: 75,
                write: 25,
                flops: 60,
                fp4_flops: 0,
            }),
            lead_bounds: None,
            lead_entries: 0,
            entries: 1,
            children: vec![
                Component {
                    variants: Vec::new(),
                    sites: Vec::new(),
                    label: "gate/up".into(),
                    bounds: Some(Bounds {
                        read: 60,
                        write: 20,
                        flops: 40,
                        fp4_flops: 0,
                    }),
                    lead_bounds: None,
                    lead_entries: 0,
                    entries: 1,
                    children: Vec::new(),
                    kernels: Vec::new(),
                    own_wait: Duration::ZERO,
                },
                Component {
                    variants: Vec::new(),
                    sites: Vec::new(),
                    label: "down".into(),
                    bounds: Some(Bounds {
                        read: 45,
                        write: 15,
                        flops: 20,
                        fp4_flops: 0,
                    }),
                    lead_bounds: None,
                    lead_entries: 0,
                    entries: 1,
                    children: Vec::new(),
                    kernels: Vec::new(),
                    own_wait: Duration::ZERO,
                },
            ],
            kernels: Vec::new(),
            own_wait: Duration::ZERO,
        };
        let parts = component
            .parts_bounds()
            .expect("both children declared one");
        assert_eq!(parts.bytes(), 140);
        let own = component.bounds.unwrap();
        assert!(own.moves_within(parts) && own.bytes() < parts.bytes());
    }

    /// A component is all fused elsewhere only when it ran no kernel of its own: one
    /// whose kernels lost their timings reads zero too, and setting its floor
    /// aside would hide the work it did. It is part fused, its time not the whole
    /// of its work.
    #[test]
    fn a_component_fused_elsewhere_ran_no_kernel_of_its_own() {
        let kernel = |name: &str, total: u64, fuses: &[&str]| Kernel {
            name: name.to_string(),
            launches: 1,
            total: Duration::from_nanos(total),
            fuses: fuses
                .iter()
                .map(|label| ComponentPath::new([*label]))
                .collect(),
            fuses_own: false,
            members: Vec::new(),
            member_launches: Vec::new(),
        };
        let leaf = |label: &str, kernels: Vec<Kernel>| Component {
            label: label.to_string(),
            variants: Vec::new(),
            sites: Vec::new(),
            bounds: None,
            lead_bounds: None,
            lead_entries: 0,
            entries: 1,
            children: Vec::new(),
            kernels,
            own_wait: Duration::ZERO,
        };
        let block = Component {
            children: vec![
                leaf("norm", Vec::new()),
                // Ran a kernel of its own whose timing was lost.
                leaf("query", vec![kernel("Matmul", 0, &[])]),
            ],
            kernels: vec![kernel("ElemwiseMatmul", 10, &["norm", "query"])],
            ..leaf("block", Vec::new())
        };
        let breakdown = Breakdown {
            tree: vec![block],
            untagged: Vec::new(),
            end_of_run: Vec::new(),
            outside_wait: Duration::ZERO,
            host_timed: false,
            timed_alone: false,
            unplaced: Unplaced::default(),
            unfused: false,
            per_member: None,
            reshardings: Vec::new(),
        };

        let fused_elsewhere = breakdown.fused_elsewhere();
        let fused: Vec<(&str, FusedShare)> = breakdown
            .components()
            .into_iter()
            .filter_map(|(_, component)| {
                fused_elsewhere
                    .share(component)
                    .map(|share| (component.label.as_str(), share))
            })
            .collect();
        assert_eq!(
            fused,
            [("norm", FusedShare::All), ("query", FusedShare::Part)]
        );
    }

    /// A component whose only work was a child's, fused into a kernel above
    /// it, ran nothing either: the kernel names the child by its path through
    /// it, and leaving it out would score its floor against no time at all.
    #[test]
    fn a_component_between_a_fused_kernel_and_what_it_names_is_fused_elsewhere() {
        let leaf = |label: &str| Component {
            label: label.to_string(),
            variants: Vec::new(),
            sites: Vec::new(),
            bounds: None,
            lead_bounds: None,
            lead_entries: 0,
            entries: 1,
            children: Vec::new(),
            kernels: Vec::new(),
            own_wait: Duration::ZERO,
        };
        let block = Component {
            children: vec![
                leaf("norm"),
                Component {
                    children: vec![leaf("query")],
                    ..leaf("attention")
                },
            ],
            kernels: vec![Kernel {
                name: "ElemwiseMatmul".to_string(),
                launches: 1,
                total: Duration::from_nanos(10),
                fuses: vec![
                    ComponentPath::new(["norm"]),
                    ComponentPath::new(["attention", "query"]),
                ],
                fuses_own: false,
                members: Vec::new(),
                member_launches: Vec::new(),
            }],
            ..leaf("block")
        };
        let breakdown = Breakdown {
            tree: vec![block],
            untagged: Vec::new(),
            end_of_run: Vec::new(),
            outside_wait: Duration::ZERO,
            host_timed: false,
            timed_alone: false,
            unplaced: Unplaced::default(),
            unfused: false,
            per_member: None,
            reshardings: Vec::new(),
        };

        let fused_elsewhere = breakdown.fused_elsewhere();
        let fused: Vec<&str> = breakdown
            .components()
            .into_iter()
            .filter(|(_, component)| fused_elsewhere.share(component) == Some(FusedShare::All))
            .map(|(_, component)| component.label.as_str())
            .collect();
        assert_eq!(fused, ["norm", "attention", "query"]);
    }

    /// The lead runs `norm` on its own and only the second member fuses it into the block's
    /// kernel, so on the lead `norm` is fused nowhere.
    #[test]
    fn work_another_member_fused_is_not_fused_on_the_lead() {
        let kernel = |name: &str, members: Vec<u64>, fuses: Vec<ComponentPath>| Kernel {
            name: name.to_string(),
            launches: members.len(),
            total: Duration::from_nanos(members.iter().sum()),
            fuses,
            fuses_own: false,
            member_launches: vec![1; members.len()],
            members: members.into_iter().map(Duration::from_nanos).collect(),
        };
        let leaf = |label: &str, kernels: Vec<Kernel>| Component {
            label: label.to_string(),
            variants: Vec::new(),
            sites: Vec::new(),
            bounds: None,
            lead_bounds: None,
            lead_entries: 0,
            entries: 1,
            children: Vec::new(),
            kernels,
            own_wait: Duration::ZERO,
        };
        let block = Component {
            children: vec![leaf("norm", vec![kernel("Norm", vec![100], Vec::new())])],
            kernels: vec![kernel(
                "ElemwiseMatmul",
                vec![0, 80],
                vec![ComponentPath::new(["norm"])],
            )],
            ..leaf("block", Vec::new())
        };
        let breakdown = Breakdown {
            tree: vec![block],
            untagged: Vec::new(),
            end_of_run: Vec::new(),
            outside_wait: Duration::ZERO,
            host_timed: false,
            timed_alone: false,
            unplaced: Unplaced::default(),
            unfused: false,
            per_member: None,
            reshardings: Vec::new(),
        };
        let norm = &breakdown.tree[0].children[0];

        assert_eq!(
            breakdown.fused_elsewhere().share(norm),
            Some(FusedShare::Part)
        );
        assert_eq!(breakdown.fused_elsewhere_on_lead().share(norm), None);
    }
}
