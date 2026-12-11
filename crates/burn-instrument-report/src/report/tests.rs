use std::time::Duration;

use burn_instrument::{
    Bounds, Breakdown, Component, ComponentPath, ComputePeak, FusedShare, Kernel, Measurement,
    MemberSchedule, MemberTime, Peaks, PerMember, Unplaced, Variant,
};
use burn_tensor::FloatDType;

use super::Report;
use crate::components::KernelReading;
use crate::millis::Millis;
use crate::reading::{HostSplit, TimeReading};
use crate::roofline::Roofline;
use crate::roofline::{Bound, Floor, Ladder};

fn peaks() -> Peaks {
    Peaks {
        copy_bytes_per_s: Some(198.9e9),
        flops: Some(ComputePeak {
            per_s: 49.3e12,
            dtype: FloatDType::F16,
        }),
        ..Peaks::default()
    }
}

/// A measurement with a small tree, **built rather than taken**.
///
/// The table is a function of a [`Measurement`], so a rendering test
/// needs one, not a run that produces one: instrumenting a run here would
/// leave every number at whatever this machine happened to do. What the
/// instrument produces from a real run is `burn-instrument`'s to test;
/// these tests own the rendering, and their input is stated.
fn measurement() -> Measurement {
    Measurement {
        device: "cpu".to_string(),
        peaks: Some(peaks()),
        clean_wall: Some(Duration::from_micros(2_000)),
        breakdown: Breakdown {
            tree: tree(),
            untagged: vec![kernel("Reshape", 1, 20)],
            end_of_run: Vec::new(),
            outside_wait: Duration::ZERO,
            host_timed: false,
            // Sized against a 2.0 ms wall that its components are apportioned
            // onto; the in-place reading has tests of its own.
            timed_alone: true,
            unplaced: Unplaced::default(),
            unfused: false,
            per_member: None,
            reshardings: Vec::new(),
        },
    }
}

/// The components of [`measurement`]: a two-layer stack between an embedding and a
/// head, priced the way the components price themselves — a composite below
/// the sum of its parts, and the leaves carrying the kernels.
///
/// The floors are sized against [`peaks`]: bytes ÷ 198.9 GB/s and flops ÷
/// 49.3 TFLOP/s, so a leaf here is a tenth to a quarter of a millisecond
/// and the rungs land inside the 2.0 ms the run took. Numbers a thousand
/// times smaller would render as `0.0` and make the ladder read as
/// incoherent, which is a fact about the fixture and not about the code.
/// `attention engine` is the one component held against `flops`, so a table has
/// one of each wall.
fn tree() -> Vec<Component> {
    vec![
        Component {
            label: "embedding".into(),
            bounds: Some(Bounds {
                read: 15_000_000,
                write: 5_000_000,
                flops: 0,
                fp4_flops: 0,
            }),
            kernels: vec![kernel("Gather", 1, 50)],
            ..component()
        },
        Component {
            label: "transformer block".into(),
            entries: 2,
            bounds: Some(Bounds {
                read: 82_500_000,
                write: 27_500_000,
                flops: 3_000_000_000,
                fp4_flops: 0,
            }),
            children: vec![
                Component {
                    label: "attn norm".into(),
                    entries: 2,
                    bounds: Some(Bounds {
                        read: 15_000_000,
                        write: 5_000_000,
                        flops: 0,
                        fp4_flops: 0,
                    }),
                    kernels: vec![kernel("RmsNormKernel", 2, 70)],
                    ..component()
                },
                Component {
                    label: "attention".into(),
                    entries: 2,
                    bounds: Some(Bounds {
                        read: 45_000_000,
                        write: 15_000_000,
                        flops: 900_000_000,
                        fp4_flops: 0,
                    }),
                    children: vec![
                        Component {
                            label: "query".into(),
                            entries: 2,
                            bounds: Some(Bounds {
                                read: 30_000_000,
                                write: 10_000_000,
                                flops: 300_000_000,
                                fp4_flops: 0,
                            }),
                            kernels: vec![kernel("Matmul", 2, 160)],
                            ..component()
                        },
                        Component {
                            label: "attention engine".into(),
                            entries: 2,
                            bounds: Some(Bounds {
                                read: 30_000_000,
                                write: 10_000_000,
                                flops: 12_000_000_000,
                                fp4_flops: 0,
                            }),
                            kernels: vec![kernel("FlashAttention", 2, 220)],
                            ..component()
                        },
                    ],
                    ..component()
                },
                Component {
                    label: "feed forward".into(),
                    entries: 2,
                    bounds: Some(Bounds {
                        read: 45_000_000,
                        write: 15_000_000,
                        flops: 2_000_000_000,
                        fp4_flops: 0,
                    }),
                    children: vec![
                        Component {
                            label: "gate".into(),
                            entries: 2,
                            bounds: Some(Bounds {
                                read: 30_000_000,
                                write: 10_000_000,
                                flops: 800_000_000,
                                fp4_flops: 0,
                            }),
                            kernels: vec![kernel("Matmul", 2, 240)],
                            ..component()
                        },
                        Component {
                            label: "down".into(),
                            entries: 2,
                            bounds: Some(Bounds {
                                read: 30_000_000,
                                write: 10_000_000,
                                flops: 800_000_000,
                                fp4_flops: 0,
                            }),
                            kernels: vec![kernel("Matmul", 2, 240)],
                            ..component()
                        },
                    ],
                    ..component()
                },
            ],
            ..component()
        },
        Component {
            label: "final norm".into(),
            bounds: Some(Bounds {
                read: 7_500_000,
                write: 2_500_000,
                flops: 0,
                fp4_flops: 0,
            }),
            kernels: vec![kernel("RmsNormKernel", 1, 30)],
            ..component()
        },
        Component {
            label: "lm head".into(),
            bounds: Some(Bounds {
                read: 22_500_000,
                write: 7_500_000,
                flops: 1_000_000_000,
                fp4_flops: 0,
            }),
            children: vec![Component {
                label: "head projection".into(),
                bounds: Some(Bounds {
                    read: 30_000_000,
                    write: 10_000_000,
                    flops: 1_000_000_000,
                    fp4_flops: 0,
                }),
                kernels: vec![kernel("Matmul", 1, 260)],
                ..component()
            }],
            ..component()
        },
    ]
}

/// An empty component, so a fixture states only the fields it is about.
fn component() -> Component {
    Component {
        label: String::new(),
        variants: Vec::new(),
        sites: Vec::new(),
        bounds: None,
        lead_bounds: None,
        lead_entries: 0,
        entries: 1,
        children: Vec::new(),
        kernels: Vec::new(),
        own_wait: Duration::ZERO,
    }
}

/// What the kernel rung counts of `component`'s own kernels beside its children's floors.
fn counted_beside_its_children(report: &Report<'_>, component: &Component) -> Duration {
    let roofline = report.roofline();
    roofline.deepest_floor(component)
        - component
            .children
            .iter()
            .map(|child| roofline.deepest_floor(child))
            .sum::<Duration>()
}

fn kernel(name: &str, launches: usize, micros: u64) -> Kernel {
    Kernel {
        name: name.to_string(),
        launches,
        total: Duration::from_micros(micros),
        fuses: Vec::new(),
        fuses_own: false,
        members: Vec::new(),
        member_launches: Vec::new(),
    }
}

/// Without a clean run there is no host to split off, and a run
/// timed alone has nothing to apportion its components onto: they stay the
/// serialized kernels' own times, and the table says only their proportions
/// mean anything rather than print a `host` line it cannot know.
#[test]
fn a_run_without_a_clean_run_splits_nothing_and_says_so() {
    let measurement = Measurement {
        clean_wall: None,
        ..measurement()
    };
    let report = Report::new(&measurement);
    assert_eq!(report.host_split().idle(), None);
    assert_eq!(
        report.wall(),
        measurement.breakdown.total_time(),
        "the ladder starts from what the device measured"
    );
    let embedding = &measurement.breakdown.tree[0];
    assert_eq!(
        report.reading().apportioned(embedding),
        embedding.total_time(),
        "nothing to apportion onto"
    );

    let table = report.to_string();
    assert!(table.contains("no clean run measured"), "{table}");
    assert!(
        table.contains("only the proportions mean anything"),
        "{table}"
    );
    assert!(
        table.contains("not separable: no clean run was measured"),
        "{table}"
    );
    assert!(
        !table.contains("\n  wall "),
        "no clean wall to print:\n{table}"
    );
}

/// A measurement nobody probed is timed and not scored, and the header says why
/// every roofline column is blank.
#[test]
fn an_unprobed_measurement_says_why_nothing_is_scored() {
    let measurement = Measurement {
        peaks: None,
        ..measurement()
    };
    let report = Report::new(&measurement);
    for (_, component) in measurement
        .breakdown
        .tree
        .iter()
        .flat_map(|root| root.walk())
    {
        assert!(
            report.roofline().score_of(component).is_none(),
            "{}",
            component.label
        );
    }
    let table = report.to_string();
    assert!(table.contains("not probed"), "{table}");
    // A dtype is a fact about a compute peak, and there is none to state.
    let header = table.lines().next().expect("the device line");
    assert_eq!(header, "device   cpu · unprobed · unprobed", "{table}");
}

/// Each reason a run has no host/device split is its own case, and only a pipelined run
/// whose kernels fit inside the clean run splits: the table explains the case it is
/// handed rather than re-deriving it.
#[test]
fn a_host_split_names_why_it_has_none() {
    let in_place = |wall: Option<u64>, device: u64| {
        let mut measurement = measurement();
        measurement.clean_wall = wall.map(Duration::from_micros);
        measurement.breakdown.timed_alone = false;
        measurement.breakdown.untagged.clear();
        measurement.breakdown.tree = vec![Component {
            label: "only".into(),
            kernels: match device {
                0 => Vec::new(),
                micros => vec![kernel("Only", 1, micros)],
            },
            ..component()
        }];
        HostSplit::new(&measurement, TimeReading::new(&measurement))
    };
    assert_eq!(
        in_place(Some(2_000), 1_500),
        HostSplit::Measured {
            host: Duration::from_micros(500),
            waited: Duration::ZERO,
        }
    );
    assert_eq!(in_place(None, 1_500), HostSplit::NoCleanRun);
    assert_eq!(in_place(Some(2_000), 0), HostSplit::NothingTimed);
    assert_eq!(in_place(Some(1_000), 1_500), HostSplit::ClocksDisagree);
    let timed_alone = measurement();
    assert_eq!(
        HostSplit::new(&timed_alone, TimeReading::new(&timed_alone)),
        HostSplit::TimedAlone
    );
}

/// A component's milliseconds are apportioned only where the kernels ran alone and there is
/// a clean run to apportion onto.
#[test]
fn a_time_reading_apportions_only_onto_a_clean_run() {
    let reading = |timed_alone: bool, wall: Option<u64>| {
        let mut measurement = measurement();
        measurement.breakdown.timed_alone = timed_alone;
        measurement.clean_wall = wall.map(Duration::from_micros);
        TimeReading::new(&measurement)
    };
    assert_eq!(reading(false, Some(2_000)), TimeReading::InPlace);
    assert_eq!(reading(false, None), TimeReading::InPlace);
    assert_eq!(
        reading(true, Some(2_000)),
        TimeReading::ApportionedOnto {
            wall: Duration::from_micros(2_000),
            serialized: measurement().breakdown.total_time(),
        }
    );
    assert_eq!(reading(true, None), TimeReading::Serialized);
}

/// Print a real table, so its shape can be read rather than only asserted
/// on. A column that lines up in a test never proves it lines up on a page.
#[test]
#[ignore = "a reporting aid, not an assertion"]
fn show() {
    println!("{}", Report::new(&measurement()));
}

#[test]
fn a_table_carries_every_column_a_reader_acts_on() {
    let measurement = measurement();
    let table = Report::new(&measurement).to_string();

    for column in [
        "component",
        "ms",
        "share",
        "bound",
        "achieved",
        "floor",
        "gain",
    ] {
        assert!(table.contains(column), "missing {column}:\n{table}");
    }
    assert!(
        table.contains("the time the components below break down"),
        "what the components break down:\n{table}"
    );
    assert!(
        table
            .lines()
            .any(|line| line.trim_start().starts_with("host")),
        "the host half:\n{table}"
    );
    assert!(
        table.contains("how much is on the table"),
        "the ladder:\n{table}"
    );
}

#[test]
fn an_unfused_breakdown_says_so_on_the_table() {
    let mut measurement = measurement();
    measurement.breakdown.unfused = true;
    let table = Report::new(&measurement).to_string();
    assert!(
        table.contains("graph     unfused"),
        "a reader must not take an unfused breakdown for a fused one:\n{table}"
    );
}

/// A fused table says so, and a component whose work all ran in a kernel
/// its parent carries reads `fused ↓` with no floor — not `0.0`, which
/// would read as a component that cost nothing, and not its declared
/// floor, which the kernel below it now counts.
#[test]
fn a_component_whose_work_fused_into_its_parent_says_so() {
    let mut measurement = measurement();
    // Every op the norm registered fused with the query projection's, so
    // the kernel that did both is on the block and none is on the norm.
    measurement.breakdown.tree[1].children[0].kernels.clear();
    measurement.breakdown.tree[1].kernels = vec![Kernel {
        fuses: vec![
            ComponentPath::new(["attn norm"]),
            ComponentPath::new(["attention", "query"]),
        ],
        ..kernel("ElemwiseMatmul", 2, 70)
    }];

    let table = Report::new(&measurement).to_string();
    assert!(table.contains("graph     fused"), "{table}");
    let norm = table
        .lines()
        .find(|line| line.contains("attn norm"))
        .expect("the norm's component");
    assert!(norm.contains("fused ↓"), "{norm}");
    assert!(!norm.contains("bytes"), "and sets its floor aside:\n{norm}");

    // A component with no kernel that no parent's kernel names did no
    // device work — a view, a reshape — and its zero is its time. A
    // `fused ↓` there would point at a kernel that carries nothing of it.
    measurement.breakdown.tree[1].kernels.clear();
    let table = Report::new(&measurement).to_string();
    let norm = table
        .lines()
        .find(|line| line.contains("attn norm"))
        .expect("the norm's component");
    assert!(!norm.contains("fused ↓"), "{norm}");
}

/// A fused kernel counts its work once. Where every component it names
/// ran nothing else, their floors are set aside and the kernel stands at
/// what it took on the parent that holds it; where every one still ran
/// kernels of its own, they stay priced and the kernel is not counted
/// again on top of their floors.
#[test]
fn a_fused_kernel_on_a_parent_is_not_counted_twice() {
    let measurement = measurement();
    let mut fused = measurement.clone();
    let norm = std::mem::take(&mut fused.breakdown.tree[1].children[0].kernels);
    let query = std::mem::take(&mut fused.breakdown.tree[1].children[1].children[0].kernels);
    let total = norm.iter().chain(&query).map(|kernel| kernel.total).sum();
    let carried = Kernel {
        fuses: vec![
            ComponentPath::new(["attn norm"]),
            ComponentPath::new(["attention", "query"]),
        ],
        total,
        ..kernel("ElemwiseMatmul", 2, 0)
    };
    fused.breakdown.tree[1].kernels = vec![carried.clone()];

    fused.breakdown.timed_alone = false;
    let rendered = Report::new(&fused);
    let block = &fused.breakdown.tree[1];
    assert_eq!(
        counted_beside_its_children(&rendered, block),
        total,
        "their work is the kernel's, at what it took"
    );
    assert_eq!(
        rendered.roofline().deepest_floor(&block.children[0]),
        Duration::ZERO,
        "and the norm's floor is not counted beside it"
    );

    // Both still ran a kernel of their own besides: still priced, so the
    // shared kernel is counted at their floors and not again.
    let mut partly = measurement.clone();
    partly.breakdown.tree[1].kernels = vec![carried];
    partly.breakdown.timed_alone = false;
    let rendered = Report::new(&partly);
    assert_eq!(
        counted_beside_its_children(&rendered, &partly.breakdown.tree[1]),
        Duration::ZERO
    );
}

/// A residual add fused with its child's work lands on the parent naming
/// only the child: the child ran nothing, so its floor is set aside and
/// the kernel — the child's work and the parent's own — counts once, at
/// what it took.
#[test]
fn a_parent_fused_with_its_child_counts_shared_work_once() {
    let measurement = measurement();
    let mut fused = measurement.clone();
    let norm = std::mem::take(&mut fused.breakdown.tree[1].children[0].kernels);
    let total: Duration =
        norm.iter().map(|kernel| kernel.total).sum::<Duration>() + Duration::from_micros(5);
    fused.breakdown.tree[1].kernels = vec![Kernel {
        fuses: vec![ComponentPath::new(["attn norm"])],
        fuses_own: true,
        total,
        ..kernel("ElemwiseFuse", 1, 0)
    }];

    fused.breakdown.timed_alone = false;
    let rendered = Report::new(&fused);
    let block = &fused.breakdown.tree[1];
    assert!(
        rendered
            .roofline()
            .fused_elsewhere()
            .share(&block.children[0])
            == Some(FusedShare::All)
    );
    assert_eq!(counted_beside_its_children(&rendered, block), total);
    assert_eq!(
        rendered.roofline().deepest_floor(&block.children[0]),
        Duration::ZERO
    );
    let table = rendered.to_string();
    assert!(
        table.contains("ElemwiseFuse ×1 · fuses ↑ attn norm"),
        "{table}"
    );
}

/// A block with work from outside every component is recorded untagged,
/// naming the component whose work it carried by its path from the root: that
/// component reads `fused ↓` with its floor set aside, as it would under a
/// parent's kernel.
#[test]
fn a_row_whose_work_ran_in_an_untagged_kernel_says_so() {
    let mut measurement = measurement();
    let norm = std::mem::take(&mut measurement.breakdown.tree[1].children[0].kernels);
    measurement.breakdown.untagged.push(Kernel {
        fuses: vec![ComponentPath::new(["transformer block", "attn norm"])],
        ..norm[0].clone()
    });

    let rendered = Report::new(&measurement);
    let block = &measurement.breakdown.tree[1];
    assert!(
        rendered
            .roofline()
            .fused_elsewhere()
            .share(&block.children[0])
            == Some(FusedShare::All)
    );
    assert_eq!(
        rendered.roofline().deepest_floor(&block.children[0]),
        Duration::ZERO
    );
    let table = rendered.to_string();
    let component = table
        .lines()
        .find(|line| line.contains("attn norm") && !line.contains("fuses"))
        .expect("the norm's component");
    assert!(component.contains("fused ↓"), "{component}");
    assert!(
        !component.contains("bytes"),
        "and sets its floor aside:\n{component}"
    );
}

/// A kernel that carried a parent's own work stands at what it took even
/// where the child it names is still priced — it ran a kernel of its own
/// besides — since no floor below prices the parent's part of it.
#[test]
fn a_parents_own_work_fused_with_a_priced_child_still_counts() {
    let mut measurement = measurement();
    let residual = Kernel {
        fuses: vec![ComponentPath::new(["attn norm"])],
        fuses_own: true,
        ..kernel("ElemwiseFuse", 1, 15)
    };
    measurement.breakdown.tree[1].kernels = vec![residual.clone()];
    measurement.breakdown.timed_alone = false;

    let rendered = Report::new(&measurement);
    let block = &measurement.breakdown.tree[1];
    assert!(
        rendered
            .roofline()
            .fused_elsewhere()
            .share(&block.children[0])
            == Some(FusedShare::Part)
    );
    assert_eq!(
        counted_beside_its_children(&rendered, block),
        residual.total
    );
}

#[test]
fn a_component_part_of_whose_work_fused_elsewhere_says_so_without_a_floor() {
    let mut measurement = measurement();
    let block = &mut measurement.breakdown.tree[1];
    block.children[1].children[0].kernels = vec![kernel("Matmul", 1, 10)];
    block.children[1].children[0].bounds = None;
    block.kernels = vec![Kernel {
        fuses: vec![ComponentPath::new(["attention", "query"])],
        fuses_own: true,
        ..kernel("MatmulAdd", 1, 80)
    }];
    measurement.breakdown.timed_alone = false;

    let table = Report::new(&measurement).to_string();

    let row = table
        .lines()
        .find(|line| line.contains(" query ×2"))
        .expect("the projection's component");
    assert!(row.contains("partly fused ↓"), "{row}");
}

/// A stack whose first layer's projection ran alone and whose second fused with
/// the residual add holds one launch on the projection and the rest in a kernel on
/// the block. The projection's time is then one layer's and its floor both
/// layers', so it is not scored — the percentage would be far past the peak and
/// say nothing — and neither is the component holding it. Its floor still counts
/// on the ladder in place of the kernel.
#[test]
fn a_component_part_of_whose_work_fused_elsewhere_is_not_scored() {
    let mut measurement = measurement();
    let block = &mut measurement.breakdown.tree[1];
    block.children[1].children[0].kernels = vec![kernel("Matmul", 1, 10)];
    block.kernels = vec![Kernel {
        fuses: vec![ComponentPath::new(["attention", "query"])],
        fuses_own: true,
        ..kernel("MatmulAdd", 1, 80)
    }];
    measurement.breakdown.timed_alone = false;

    let rendered = Report::new(&measurement);
    let block = &measurement.breakdown.tree[1];
    let attention = &block.children[1];
    let query = &attention.children[0];
    for component in [attention, query] {
        assert_eq!(
            rendered.roofline().fused_elsewhere().share(component),
            Some(FusedShare::Part),
            "{}",
            component.label
        );
        assert!(
            rendered.roofline().score_of(component).is_none(),
            "{}",
            component.label
        );
    }
    assert!(rendered.roofline().score_of(block).is_some());
    assert_eq!(
        rendered.roofline().deepest_floor(query),
        rendered.roofline().floor_of(query).unwrap().time,
        "its floor stands for both layers"
    );

    let table = rendered.to_string();
    let row = table
        .lines()
        .find(|line| line.contains(" query ×2"))
        .expect("the projection's component");
    assert!(row.contains("partly fused ↓"), "{row}");
    assert!(row.contains("bytes"), "and keeps its floor:\n{row}");
    assert!(
        table.contains("partly fused ↓    a component part of whose work"),
        "{table}"
    );
    assert!(
        !table
            .lines()
            .any(|line| line.contains("attention › query") && line.contains("peak")),
        "nor is it worth reading first:\n{table}"
    );
}

/// A kernel that carried out several components' work says whose, on the
/// component that holds all of it.
#[test]
fn a_fused_kernel_names_the_components_it_carried_out() {
    let mut measurement = measurement();
    measurement.breakdown.tree[1].kernels = vec![Kernel {
        fuses: vec![
            ComponentPath::new(["attn norm"]),
            ComponentPath::new(["attention", "query"]),
        ],
        ..kernel("ElemwiseMatmul", 2, 90)
    }];

    let table = Report::new(&measurement).to_string();
    assert!(
        table.contains("ElemwiseMatmul ×2 · fuses ↑ attn norm + attention › query"),
        "{table}"
    );
}

/// The ladder's "kernels at their own roofs" is a sum of floors, and a
/// floor is the declaration's. Taking it from the component's score dropped every
/// component whose work fused forward, since a score needs measured time — and
/// pulled the rung below what the run's own declarations cost.
#[test]
fn a_floor_counts_on_the_ladder_whoever_ran_its_work() {
    let measurement = measurement();
    let before = Report::new(&measurement).ladder();

    let mut fused = measurement.clone();
    let moved = std::mem::take(&mut fused.breakdown.tree[1].children[0].kernels);
    // Onto the query projection, the leaf that sealed them.
    fused.breakdown.tree[1].children[1].children[0]
        .kernels
        .extend(moved);
    let after = Report::new(&fused).ladder();

    assert_eq!(
        before.kernels, after.kernels,
        "the same declarations are the same floors"
    );
    assert_eq!(before.fused, after.fused);
}

/// Measured in place, a component's milliseconds are its kernels' own and the
/// clean run splits into the device's time and the host's: the fixture's
/// kernels come to 1.29 ms of a 2.0 ms run, so the device waited 0.71 ms.
#[test]
fn a_run_timed_in_place_splits_the_clean_run_into_device_and_host() {
    let mut measurement = measurement();
    measurement.breakdown.timed_alone = false;
    assert_eq!(
        Report::new(&measurement).host_split().idle(),
        Some(Duration::from_micros(710))
    );

    let rendered = Report::new(&measurement);
    let head = &measurement.breakdown.tree[3].children[0];
    assert_eq!(
        rendered.reading().apportioned(head),
        Duration::from_micros(260),
        "the kernel's own time, not a share of the wall"
    );
    assert_eq!(rendered.ladder().host, Duration::from_micros(710));

    let table = rendered.to_string();
    let host = table
        .lines()
        .find(|line| line.trim_start().starts_with("host"))
        .expect("the host line");
    assert!(host.contains("0.7 ms"), "{host}");
    assert!(host.contains("35.5%"), "{host}");
    assert!(table.contains("on device"), "{table}");
    assert!(table.contains("timed in place"), "{table}");
}

/// Several members ran at once, so their summed kernels are no device's time: the host is not
/// split, and each member's own time is printed, the slowest against the wall.
#[test]
fn a_run_on_several_members_reads_each_member_apart() {
    let mut measurement = measurement();
    measurement.breakdown.timed_alone = false;
    let micros = Duration::from_micros;
    measurement.breakdown.per_member = Some(PerMember {
        members: vec![
            MemberTime {
                members: vec![0],
                on_device: micros(600),
                idle: micros(1_300),
            },
            MemberTime {
                members: vec![1],
                on_device: micros(500),
                idle: micros(1_500),
            },
        ],
        schedule: MemberSchedule::Concurrent,
        off_members: micros(300),
        collectives: Vec::new(),
    });

    let rendered = Report::new(&measurement);
    assert_eq!(rendered.host_split(), HostSplit::SeveralMembers);

    let table = rendered.to_string();
    let line = |label: &str| {
        table
            .lines()
            .find(|line| line.trim_start().starts_with(label))
            .unwrap_or_else(|| panic!("no `{label}` line in\n{table}"))
            .to_string()
    };
    assert!(line("member 0").contains("0.6 ms"), "{table}");
    assert!(line("member 1").contains("1.5 ms idle"), "{table}");
    assert!(line("not computing").contains("1.4 ms"), "{table}");
    assert!(line("host").contains("not separable"), "{table}");
    assert!(line("off members").contains("0.3 ms"), "{table}");

    // A member busier than the clean run's wall is two clocks disagreeing, said as such.
    let mut disagreeing = measurement.clone();
    disagreeing.clean_wall = Some(micros(400));
    let table = Report::new(&disagreeing).to_string();
    let disagrees = |line: &str| line.contains("not computing") && line.contains("disagree");
    assert!(table.lines().any(disagrees), "{table}");

    // Timed alone, the launches ran one at a time, so the member lines would mislead.
    measurement.breakdown.timed_alone = true;
    let table = Report::new(&measurement).to_string();
    assert!(!table.contains("member 0"), "{table}");
    assert!(
        table.lines().any(
            |line| line.trim_start().starts_with("members") && line.contains("not timed apart")
        ),
        "{table}"
    );
}

/// Members on `[GPU 0, GPU 0, GPU 1]` are printed by the members each lane holds.
#[test]
fn a_lane_shared_by_two_members_names_both() {
    let mut measurement = measurement();
    measurement.breakdown.timed_alone = false;
    let lane = |members: Vec<usize>| MemberTime {
        members,
        ..MemberTime::default()
    };
    measurement.breakdown.per_member = Some(PerMember {
        members: vec![lane(vec![0, 1]), lane(vec![2])],
        schedule: MemberSchedule::Concurrent,
        ..PerMember::default()
    });

    let table = Report::new(&measurement).to_string();
    assert!(table.contains("members 0, 1 "), "{table}");
    assert!(table.contains("member 2 "), "{table}");
}

/// What members in turn leave of the run holds the hops between them, so none of it is read as
/// the host's, and what is not computing is the wall outside every member's kernels.
#[test]
fn a_run_on_members_in_turn_reads_their_sum() {
    let mut measurement = measurement();
    measurement.breakdown.timed_alone = false;
    let micros = Duration::from_micros;
    let member = |index, on_device| MemberTime {
        members: vec![index],
        on_device: micros(on_device),
        idle: Duration::ZERO,
    };
    measurement.breakdown.per_member = Some(PerMember {
        members: vec![member(0, 600), member(1, 500)],
        schedule: MemberSchedule::Sequential,
        off_members: Duration::ZERO,
        collectives: Vec::new(),
    });

    let rendered = Report::new(&measurement);

    assert!(
        matches!(rendered.host_split(), HostSplit::MembersInTurn { .. }),
        "{:?}",
        rendered.host_split()
    );
    assert_eq!(rendered.host_split().share(micros(1)), None);
    assert_eq!(rendered.ladder().host, micros(710));
    assert_eq!(
        rendered.host_split().never_idle(),
        ["the members never waiting", "host, hops"],
        "fewer launches alone do not recover the hops"
    );
    let table = rendered.to_string();
    let not_computing = table
        .lines()
        .find(|line| line.trim_start().starts_with("not computing"))
        .expect("the not computing line");
    assert!(not_computing.contains("0.9 ms"), "{table}");
    assert!(
        table.contains("not separable: the members ran in turn"),
        "{table}"
    );
}

/// Two members at once, read back after the run: one `project` whose kernel took 100 µs on the
/// lead and 200 µs on the other member, priced at 100 µs for the device and 50 µs for the lead,
/// in a 400 µs clean run.
fn at_once() -> Measurement {
    let micros = Duration::from_micros;
    let project = Component {
        label: "project".to_string(),
        bounds: Some(Bounds {
            read: 19_890_000,
            write: 0,
            flops: 0,
            fp4_flops: 0,
        }),
        lead_bounds: Some(lead_bounds()),
        lead_entries: 1,
        kernels: vec![Kernel {
            members: vec![micros(100), micros(200)],
            member_launches: vec![1, 1],
            ..kernel("Matmul", 2, 300)
        }],
        ..component()
    };
    let member = |index, on_device| MemberTime {
        members: vec![index],
        on_device: micros(on_device),
        idle: Duration::ZERO,
    };
    let mut measurement = measurement();
    measurement.clean_wall = Some(micros(400));
    measurement.breakdown.tree = vec![project];
    measurement.breakdown.untagged.clear();
    measurement.breakdown.timed_alone = false;
    measurement.breakdown.per_member = Some(PerMember {
        members: vec![member(0, 100), member(1, 200)],
        schedule: MemberSchedule::Concurrent,
        off_members: Duration::ZERO,
        collectives: Vec::new(),
    });
    measurement
}

/// The lead's part of [`at_once`]'s `project`.
fn lead_bounds() -> Bounds {
    Bounds {
        read: 9_945_000,
        write: 0,
        flops: 0,
        fp4_flops: 0,
    }
}

#[test]
fn reads_at_lead_under_the_lead_reading() {
    assert!(Report::new(&at_once()).reads_at_lead());
}

#[test]
fn a_component_at_once_is_timed_and_floored_at_the_lead_though_another_member_is_busier() {
    let measurement = at_once();
    let report = Report::new(&measurement);
    let project = &measurement.breakdown.tree[0];

    assert_eq!(report.reading(), TimeReading::Lead);
    assert_eq!(
        report.reading().apportioned(project),
        Duration::from_micros(100)
    );
    let floor = report.roofline().floor_of(project).expect("a lead floor");
    let lead = Floor::new(lead_bounds(), &peaks()).expect("a priced lead");
    assert_eq!(floor.time, lead.time);
    let score = report
        .roofline()
        .score_of(project)
        .expect("scored at the lead");
    assert!((score.achieved - 0.5).abs() < 1e-6, "{score:?}");
}

#[test]
fn a_kernel_read_at_the_lead_counts_the_leads_launches() {
    let measurement = at_once();
    let report = Report::new(&measurement);

    let kernels = KernelReading::list(&report, &measurement.breakdown.tree[0].kernels);

    assert_eq!(kernels[0].launches, 1);
}

/// A launch whose timing window was refused leaves its kernel's time short of a launch.
#[test]
fn members_at_once_with_a_launch_left_untimed_are_not_read_at_the_lead() {
    let mut measurement = at_once();
    measurement.breakdown.tree[0].kernels[0].launches = 3;

    let report = Report::new(&measurement);

    assert_eq!(report.reading(), TimeReading::InPlace);
}

#[test]
fn the_leads_totals_count_only_the_kernels_the_lead_launched() {
    let micros = Duration::from_micros;
    let mut measurement = at_once();
    measurement.breakdown.tree[0].kernels.push(Kernel {
        members: vec![Duration::ZERO, micros(50)],
        member_launches: vec![0, 1],
        ..kernel("Elemwise", 1, 50)
    });

    let table = Report::new(&measurement).to_string();

    assert!(table.contains("1 distinct kernels, 1 launches"), "{table}");
}

/// Codex's case: the other member's 200 µs kernel still runs once nothing waits.
#[test]
fn members_at_once_recover_no_more_waiting_than_the_slowest_member_leaves() {
    let measurement = at_once();

    let ladder = Report::new(&measurement).ladder();

    assert_eq!(ladder.host, Duration::from_micros(200));
}

#[test]
fn members_at_once_whose_slowest_member_outlasts_the_clean_run_disagree() {
    let mut measurement = at_once();
    measurement.clean_wall = Some(Duration::from_micros(150));

    let report = Report::new(&measurement);

    assert_eq!(report.host_split(), HostSplit::ClocksDisagree);
}

/// Codex's case: nothing priced, so faster kernels win nothing, the other member's extra 100 µs
/// included.
#[test]
fn members_at_once_leave_the_slowest_members_extra_time_to_no_kernel() {
    let mut measurement = at_once();
    measurement.clean_wall = Some(Duration::from_micros(300));
    measurement.breakdown.tree[0].bounds = None;
    measurement.breakdown.tree[0].lead_bounds = None;

    let ladder = Report::new(&measurement).ladder();

    assert_eq!(ladder.kernels, ladder.device());
}

#[test]
fn members_at_once_leave_a_component_an_entry_declined_at_the_lead_no_floor_or_score() {
    let mut measurement = at_once();
    measurement.breakdown.tree[0].entries = 2;
    let report = Report::new(&measurement);

    let project = &measurement.breakdown.tree[0];
    assert!(report.roofline().floor_of(project).is_none());
    assert!(report.roofline().score_of(project).is_none());
}

/// [`at_once`] with its `project` under a `model` that prices only its traffic, `project`'s
/// floor at the device carrying `flops` and declined at the lead by one of its two entries.
fn at_once_under_a_model(flops: u64) -> Measurement {
    let mut measurement = at_once();
    let mut project = measurement.breakdown.tree.remove(0);
    project.entries = 2;
    project.bounds = project.bounds.map(|bounds| Bounds { flops, ..bounds });
    measurement.breakdown.tree = vec![Component {
        label: "model".to_string(),
        bounds: Some(lead_bounds()),
        lead_bounds: Some(lead_bounds()),
        lead_entries: 1,
        children: vec![project],
        ..component()
    }];
    measurement
}

#[test]
fn members_at_once_leave_a_composite_no_lead_floor_where_a_part_with_arithmetic_declined_one() {
    let measurement = at_once_under_a_model(1_000_000);
    let report = Report::new(&measurement);

    let model = &measurement.breakdown.tree[0];
    assert!(report.roofline().floor_of(model).is_none());
    assert!(report.roofline().score_of(model).is_none());
}

#[test]
fn members_at_once_floor_a_composite_at_the_lead_where_only_a_part_without_arithmetic_declined() {
    let measurement = at_once_under_a_model(0);
    let report = Report::new(&measurement);

    assert!(
        report
            .roofline()
            .floor_of(&measurement.breakdown.tree[0])
            .is_some()
    );
}

#[test]
fn members_at_once_floor_a_composite_stating_its_own_arithmetic_at_the_lead_though_a_part_declined()
{
    let mut measurement = at_once_under_a_model(1_000_000);
    let model = &mut measurement.breakdown.tree[0];
    model.lead_bounds = model.lead_bounds.map(|bounds| Bounds {
        flops: 2_000_000,
        ..bounds
    });
    let report = Report::new(&measurement);

    assert!(
        report
            .roofline()
            .floor_of(&measurement.breakdown.tree[0])
            .is_some()
    );
}

#[test]
fn members_at_once_wait_for_what_the_leads_kernels_leave_of_the_clean_run() {
    let measurement = at_once();
    let report = Report::new(&measurement);

    assert_eq!(report.host_split().idle(), Some(Duration::from_micros(300)));
    assert_eq!(
        report.host_split().never_idle(),
        ["the members never waiting", "host, collectives"]
    );
    assert_eq!(report.host_split().share(Duration::from_micros(1)), None);
    let table = report.to_string();
    assert!(
        table.contains("not separable: the members ran at once, so the time"),
        "{table}"
    );
}

#[test]
fn a_run_at_once_says_its_peaks_and_times_are_the_leads() {
    let table = Report::new(&at_once()).to_string();

    assert!(
        table.contains("probed on the lead, the first member"),
        "{table}"
    );
    assert!(table.contains("in place, at the lead"), "{table}");
}

/// Three launches, one of whose timings came back empty on the lead: the lanes still sum to
/// the kernel's total, which is short a launch.
#[test]
fn members_at_once_with_a_timing_left_unplaced_are_not_read_at_the_lead() {
    let micros = Duration::from_micros;
    let mut measurement = at_once();
    measurement.breakdown.tree[0].kernels = vec![Kernel {
        members: vec![micros(100), micros(100)],
        member_launches: vec![1, 1],
        ..kernel("Matmul", 3, 200)
    }];
    measurement.breakdown.unplaced.timings = 1;
    let report = Report::new(&measurement);

    assert_eq!(report.reading(), TimeReading::InPlace);
    assert!(
        (report.roofline())
            .floor_of(&measurement.breakdown.tree[0])
            .is_none()
    );
}

/// Members on `[GPU 0, GPU 0, GPU 1]`: the first lane holds the lead and the member beside it.
#[test]
fn two_members_on_one_lane_are_not_read_at_lead() {
    let micros = Duration::from_micros;
    let mut measurement = at_once();
    measurement.breakdown.tree[0].kernels = vec![Kernel {
        members: vec![micros(200), micros(100)],
        member_launches: vec![2, 1],
        ..kernel("Matmul", 3, 300)
    }];
    if let Some(per_member) = measurement.breakdown.per_member.as_mut() {
        per_member.members[0].members = vec![0, 1];
        per_member.members[1].members = vec![2];
    }
    let report = Report::new(&measurement);

    assert!(!report.reads_at_lead());
    assert_eq!(report.reading(), TimeReading::InPlace);
    assert!(
        (report.roofline())
            .floor_of(&measurement.breakdown.tree[0])
            .is_none()
    );
}

#[test]
fn an_unprobed_run_at_once_says_nothing_of_the_lead() {
    let mut measurement = at_once();
    measurement.peaks = None;
    let table = Report::new(&measurement).to_string();

    assert!(!table.contains("probed on the lead"), "{table}");
    assert!(table.contains("not probed"), "{table}");
}

/// Codex's case: the lead runs `norm` on its own for 100 µs and only the second member fuses it
/// into the block's kernel, so `norm` is scored at the lead.
#[test]
fn work_only_another_member_fused_is_scored_at_the_lead() {
    let micros = Duration::from_micros;
    let mut measurement = at_once();
    let mut norm = measurement.breakdown.tree[0].clone();
    norm.label = "norm".to_string();
    norm.kernels = vec![Kernel {
        members: vec![micros(100)],
        member_launches: vec![1],
        ..kernel("Norm", 1, 100)
    }];
    measurement.breakdown.tree[0] = Component {
        label: "block".to_string(),
        children: vec![norm],
        kernels: vec![Kernel {
            members: vec![Duration::ZERO, micros(80)],
            member_launches: vec![0, 1],
            fuses: vec![ComponentPath::new(["norm"])],
            ..kernel("ElemwiseNorm", 1, 80)
        }],
        ..component()
    };
    let report = Report::new(&measurement);
    let norm = &measurement.breakdown.tree[0].children[0];

    assert_eq!(report.reading(), TimeReading::Lead);
    assert_eq!(report.roofline().fused_elsewhere().share(norm), None);
    assert!(report.roofline().score_of(norm).is_some());
}

/// A launch that measured no time is missing from the lead's lane too, so the run is read as
/// every member's kernels and nothing is held to the lead's floor.
#[test]
fn members_at_once_that_lost_a_timing_are_not_read_at_the_lead() {
    let mut measurement = at_once();
    (measurement.breakdown.tree[0].kernels).push(kernel("Exp", 1, 0));
    let report = Report::new(&measurement);
    let project = &measurement.breakdown.tree[0];

    assert_eq!(report.reading(), TimeReading::InPlace);
    assert_eq!(
        report.reading().apportioned(project),
        Duration::from_micros(300)
    );
    assert!(report.roofline().floor_of(project).is_none());
    assert_eq!(report.host_split(), HostSplit::SeveralMembers);
}

/// The clean run's host time is split by how long the device waited
/// before each component's kernels, and each component's own share is on
/// the worklist under the lever that recovers it.
#[test]
fn the_host_time_is_split_by_where_the_device_waited() {
    let mut measurement = measurement();
    measurement.breakdown.timed_alone = false;
    let micros = Duration::from_micros;
    // The query's launches kept the device waiting three times as long as
    // the head's: 30 µs against 10 µs of the instrumented run's idle time.
    measurement.breakdown.tree[1].children[1].children[0].own_wait = micros(30);
    measurement.breakdown.tree[3].children[0].own_wait = micros(10);

    let rendered = Report::new(&measurement);
    let query = &measurement.breakdown.tree[1].children[1].children[0];
    // Three quarters of the 710 µs the device waited in the clean run.
    let host_of = |component: &Component| rendered.host_split().share(component.total_wait());
    let host = host_of(query).expect("a run timed in place splits");
    assert!(
        host.abs_diff(Duration::from_nanos(532_500)) < Duration::from_nanos(10),
        "{host:?}"
    );
    assert_eq!(
        host_of(&measurement.breakdown.tree[1]),
        host_of(query),
        "a component's host time is its children's as well"
    );

    let table = rendered.to_string();
    assert!(table.contains("waited"), "{table}");
    assert!(
        table
            .lines()
            .any(|line| line.contains("query") && line.contains("fewer launches")),
        "the worklist names the lever:\n{table}"
    );

    // Timed alone there is no host time to split.
    measurement.breakdown.timed_alone = true;
    assert_eq!(
        Report::new(&measurement)
            .host_split()
            .share(query.total_wait()),
        None
    );
}

/// Timed alone, the kernels' sum is a serialized run's, so subtracting it
/// from the clean run would print the lost overlap as host time.
#[test]
fn a_run_timed_alone_does_not_split_off_the_host() {
    let measurement = measurement();
    assert_eq!(Report::new(&measurement).host_split().idle(), None);
    assert_eq!(Report::new(&measurement).ladder().host, Duration::ZERO);

    let table = Report::new(&measurement).to_string();
    let host = table
        .lines()
        .find(|line| line.trim_start().starts_with("host"))
        .expect("the host line");
    assert!(host.contains('—'), "{host}");
}

/// With nothing measured on the device there is no split to make — a run
/// on a target the runtime does not observe would otherwise read as all
/// host.
#[test]
fn a_run_with_no_device_time_splits_nothing() {
    let mut measurement = measurement();
    measurement.breakdown.timed_alone = false;
    for component in measurement.breakdown.tree.iter_mut() {
        clear(component);
    }
    measurement.breakdown.untagged.clear();
    assert_eq!(Report::new(&measurement).host_split().idle(), None);

    fn clear(component: &mut Component) {
        component.kernels.clear();
        component.children.iter_mut().for_each(clear);
    }
}

/// A composite that prices only the traffic it must move is still held
/// to every multiply-add beneath it: fusion removes traffic, never
/// arithmetic. The whole model declares its floor that way.
#[test]
fn a_composite_is_held_to_the_arithmetic_of_its_parts() {
    let measurement = measurement();
    let parts: u64 = measurement
        .breakdown
        .tree
        .iter()
        .filter_map(|component| component.bounds)
        .map(|bounds| bounds.flops)
        .sum();
    let model = Component {
        label: "transformer".into(),
        bounds: Some(Bounds {
            read: 1_000_000,
            write: 1_000,
            flops: 0,
            fp4_flops: 0,
        }),
        children: measurement.breakdown.tree.clone(),
        ..component()
    };

    let roofline = Roofline::new(&measurement.breakdown, peaks(), TimeReading::InPlace);
    let floor = roofline
        .floor_of(&model)
        .expect("the model declared bounds");
    let held = Bounds {
        read: 1_000_000,
        write: 1_000,
        flops: parts,
        fp4_flops: 0,
    };
    let expected = Floor::new(held, &peaks()).expect("the device was probed");
    assert_eq!(
        (floor.bound, floor.time),
        (expected.bound, expected.time),
        "its traffic is its own, its arithmetic its parts'"
    );
    assert_eq!(floor.bound, Bound::Flops);
}

/// An unpriced root — the model itself — does not hide the priced
/// components under it: the fusion rung still takes each at its own floor
/// rather than falling to the kernel rung.
#[test]
fn an_unpriced_root_keeps_the_fusion_rung() {
    let measurement = measurement();
    let flat = Report::new(&measurement).ladder();

    let mut rooted = measurement.clone();
    rooted.breakdown.tree = vec![Component {
        label: "transformer".into(),
        children: std::mem::take(&mut rooted.breakdown.tree),
        ..component()
    }];
    let under_a_root = Report::new(&rooted).ladder();

    assert_eq!(flat.fused, under_a_root.fused);
    assert_eq!(flat.kernels, under_a_root.kernels);
    assert!(under_a_root.from_fusion() > Duration::ZERO);
}

/// A priced component whose priced work is nowhere below it — only an unpriced wrapper
/// over unpriced leaves — stands at its own floor on both rungs, not at its measured time.
#[test]
fn a_priced_component_over_an_unpriced_subtree_keeps_its_own_floor() {
    let mut measurement = measurement();
    measurement.breakdown.untagged.clear();
    measurement.breakdown.tree = vec![Component {
        label: "attention".into(),
        bounds: Some(Bounds {
            read: 45_000_000,
            write: 15_000_000,
            flops: 0,
            fp4_flops: 0,
        }),
        children: vec![Component {
            label: "wrapper".into(),
            children: vec![Component {
                label: "leaf".into(),
                kernels: vec![kernel("Matmul", 1, 1_000)],
                ..component()
            }],
            ..component()
        }],
        ..component()
    }];
    let report = Report::new(&measurement);
    let floor = report
        .roofline()
        .floor_of(&measurement.breakdown.tree[0])
        .expect("attention is priced")
        .time;

    let ladder = report.ladder();
    assert_eq!(ladder.kernels, floor);
    assert_eq!(ladder.fused, floor);
}

/// Kernels outside every component are in the same milliseconds as the components: timed
/// alone, apportioned onto the clean run, so the rows still sum to its wall.
#[test]
fn kernels_outside_every_component_are_apportioned_like_the_rest() {
    let mut measurement = measurement();
    measurement.breakdown.untagged = vec![kernel("Reshape", 1, 1_000)];
    let report = Report::new(&measurement);
    let untagged = &measurement.breakdown.untagged[0];
    let apportioned = Millis(report.reading().apportion(untagged.total)).to_string();
    assert_ne!(
        apportioned,
        Millis(untagged.total).to_string(),
        "the fixture must tell them apart"
    );

    let table = report.to_string();
    let line = table
        .lines()
        .find(|line| line.contains("Reshape"))
        .expect("the untagged kernel");
    assert!(line.ends_with(&apportioned), "{line}");
}

/// The worklist names a component by its path: `gate` and `down` sit under every
/// feed-forward, and a bare label leaves a reader to find which one by matching numbers.
#[test]
fn the_worklist_names_each_component_by_its_path() {
    let table = Report::new(&measurement()).to_string();
    let worklist = &table[table.find("worth reading first").expect("a worklist")..];
    assert!(
        worklist.contains("transformer block › feed forward › gate"),
        "{worklist}"
    );
}

/// The fused work the last components left for the sync ending the run
/// is printed under its own heading and counted in what the device did.
#[test]
fn the_end_of_the_run_is_printed_and_counted() {
    let mut measurement = measurement();
    let before = measurement.breakdown.total_time();
    measurement.breakdown.end_of_run = vec![kernel("FusedMatmul", 1, 40)];

    let table = Report::new(&measurement).to_string();
    assert!(table.contains("end of run"), "{table}");
    assert_eq!(
        measurement.breakdown.total_time(),
        before + Duration::from_micros(40)
    );
}

#[test]
fn an_unprobed_device_scores_nothing_rather_than_printing_a_guess() {
    let mut measurement = measurement();
    measurement.peaks = None;
    let table = Report::new(&measurement).to_string();
    assert!(table.contains("unprobed"), "the header says so:\n{table}");
    // Every roofline column reads as absent rather than as zero.
    assert!(!table.contains('%') || table.contains('—'), "{table}");
}

/// A write ceiling above the device's own read ceiling, which no shared bus
/// produces. The report must
/// say the pair was dropped rather than quietly fall back, or a reader
/// cannot tell it from a device that reported no directions at all.
#[test]
fn an_impossible_write_ceiling_is_reported_not_divided_by() {
    let broken = Peaks {
        launch_seconds: None,
        copy_bytes_per_s: Some(156.0e9),
        read_bytes_per_s: Some(227.0e9),
        write_bytes_per_s: Some(281.0e9),
        flops: Some(ComputePeak {
            per_s: 49.3e12,
            dtype: FloatDType::F16,
        }),
        block_scaled_fp4_flops: None,
    };
    let measurement = Measurement {
        peaks: Some(broken),
        ..measurement()
    };
    let table = Report::new(&measurement).to_string();

    assert!(
        table.contains("REJECTED the per-direction peaks"),
        "the header says so:\n{table}"
    );
    // The rejection names both readings — that is the point of naming it —
    // so what must be absent is the line presenting them as the denominator,
    // not the numbers themselves.
    assert!(
        !table.contains("GB/s read and"),
        "and does not present them as denominators:\n{table}"
    );
    // And it is not also reported as merely disagreeing: one finding, named
    // once, in the terms that say what happened to the denominator.
    assert!(!table.contains("CAVEAT"), "named once:\n{table}");
}

/// Three ceilings that cannot all be readings of one device are named,
/// and still divided by — nothing in the readings says which is wrong.
#[test]
fn ceilings_that_do_not_predict_each_other_are_a_caveat_not_a_fallback() {
    // Plausible in their ordering, so nothing is rejected; but 234 and 212
    // predict a 222 GB/s copy ceiling against a measured 140.
    let odd = Peaks {
        launch_seconds: None,
        copy_bytes_per_s: Some(140.0e9),
        read_bytes_per_s: Some(234.0e9),
        write_bytes_per_s: Some(212.0e9),
        flops: Some(ComputePeak {
            per_s: 49.3e12,
            dtype: FloatDType::F16,
        }),
        block_scaled_fp4_flops: None,
    };
    let measurement = Measurement {
        peaks: Some(odd),
        ..measurement()
    };
    let table = Report::new(&measurement).to_string();

    assert!(table.contains("CAVEAT"), "the header says so:\n{table}");
    assert!(
        !table.contains("REJECTED the per-direction peaks"),
        "and nothing was dropped:\n{table}"
    );
    assert!(
        table.contains("234.0 GB/s read"),
        "the components are still scored on the directions:\n{table}"
    );
}

/// The failure a real ROCm run hit: the f16 CMMA probe returned a tiny
/// positive number, so every component read as thousands of percent of peak with
/// a floor longer than the run. The report must say the denominator broke
/// rather than render it.
#[test]
fn a_broken_compute_peak_is_reported_not_divided_by() {
    let broken = Peaks {
        copy_bytes_per_s: Some(166.1e9),
        flops: Some(ComputePeak {
            per_s: 4.5e9,
            dtype: FloatDType::F16,
        }),
        ..Peaks::default()
    };
    let measurement = Measurement {
        peaks: Some(broken),
        ..measurement()
    };
    let table = Report::new(&measurement).to_string();

    assert!(table.contains("REJECTED"), "the header says so:\n{table}");
    assert!(
        table.contains("unprobed"),
        "and does not print the rejected peak as though it were one:\n{table}"
    );
    // Falls back to the `bytes` wall rather than producing no components at all.
    assert!(table.contains("bytes"), "{table}");
    // Structurally, not by string: every component falls back to the `bytes`
    // wall, since the one it would otherwise be held against has no
    // denominator anyone measured.
    let rendered = Report::new(&measurement);
    for (_, component) in measurement
        .breakdown
        .tree
        .iter()
        .flat_map(|component| component.walk())
    {
        if let Some(score) = rendered.roofline().score_of(component) {
            assert_eq!(score.floor.bound, Bound::Bytes, "{}", component.label);
        }
    }
}

/// A component that beats its floor is at the roof with a probe reading
/// slightly low — the head, streaming 311 MB of weights, does this. It is
/// usually the most interesting component on the page, so it is marked rather
/// than blanked: suppressing its numbers would lose the finding.
///
/// And it keeps its percentage, because how far past is the whole reading:
/// this component is at 118%, which is a probe a fifth low; a component at 568% is a
/// declared bound that is wrong. A shared ">100%" gave both the same
/// answer.
#[test]
fn a_row_past_the_peak_is_marked_and_still_shows_its_numbers() {
    let mut measurement = measurement();
    // One component whose kernels ran just under its own floor. The roofline is
    // scored on device time, so the component needs a timed kernel rather than a
    // wall time — a component with no kernel has nothing to be a
    // percentage of.
    measurement.breakdown.tree.truncate(1);
    measurement.breakdown.tree[0].bounds = Some(Bounds {
        read: 240_000_000,
        write: 80_000_000,
        flops: 0,
        fp4_flops: 0,
    });
    measurement.breakdown.tree[0].children.clear();
    measurement.breakdown.tree[0].kernels = vec![kernel("TheHead", 1, 1_700)];
    measurement.breakdown.untagged.clear();
    // The one component is the whole run, so its apportioned share is the
    // wall — and 1.7 ms against a 2.0 ms floor is a component at the roof.
    measurement.clean_wall = Some(Duration::from_micros(1_700));

    let peaks = Peaks {
        copy_bytes_per_s: Some(160.0e9),
        flops: Some(ComputePeak {
            per_s: 32.0e12,
            dtype: FloatDType::F16,
        }),
        ..Peaks::default()
    };
    measurement.peaks = Some(peaks);
    let table = Report::new(&measurement).to_string();
    // 320 MB against a 160 GB/s ceiling is a 2.0 ms floor, reached in 1.7.
    assert!(
        table.contains("118%*"),
        "the component is marked and keeps its figure:\n{table}"
    );
    assert!(
        table.contains("past the measured peak"),
        "and the mark is explained:\n{table}"
    );
    // The component keeps its numbers. An earlier version blanked such a component as
    // "denominator broken", which on a real run hid the LM head — the best
    // component on the page — behind two dashes.
    let component = table
        .lines()
        .find(|line| line.contains('*'))
        .expect("the marked component");
    assert!(
        !component.contains('—'),
        "a component at the roof keeps its floor and gain:\n{component}"
    );
}

/// A component fed from two places says so, and names them.
///
/// Without the note a merge is invisible: two entry points under one
/// label read exactly like one entered twice. The note leaves the tree
/// alone — merging is what makes a 36-layer stack readable — and points at
/// the sites, which is what a split is made from.
#[test]
fn a_row_fed_from_two_sites_says_where_from() {
    let mut measurement = measurement();
    measurement.breakdown.tree[1].children[1].sites = vec![
        "my_model::attention::base::forward_cached".to_string(),
        "my_model::attention::base::decode_batch".to_string(),
    ];

    let table = Report::new(&measurement).to_string();
    assert!(
        table.contains(
            "note: `attention` under `transformer block` was entered from 2 sites \
             (attention::forward_cached, attention::decode_batch)"
        ),
        "the note names the component, its parent and the sites:\n{table}"
    );
}

/// The ordinary component — one site — carries no note. A footnote on every component
/// is a footnote a reader stops reading.
#[test]
fn a_row_fed_from_one_site_carries_no_note() {
    let table = Report::new(&measurement()).to_string();
    assert!(
        !table.contains("was entered from"),
        "nothing to say about a component nothing merged into:\n{table}"
    );
}

/// A component whose execution is chosen at call time says which one ran.
///
/// The attention engine is one label serving four executions — the tile fold,
/// the flash op, tensor ops and the decode kernel. Without the variant they
/// render as the same word, and the component a reader opened the table for reads
/// as though nothing were decided in it.
#[test]
fn a_row_prints_which_executions_served_it() {
    let mut measurement = measurement();
    measurement.breakdown.tree[0].label = "attention engine".to_string();
    measurement.breakdown.tree[0].children.clear();
    measurement.breakdown.tree[0].entries = 9;
    measurement.breakdown.tree[0].variants = vec![
        Variant {
            name: "tile".to_string(),
            entries: 8,
        },
        Variant {
            name: "tensor-ops".to_string(),
            entries: 1,
        },
    ];

    let table = Report::new(&measurement).to_string();
    assert!(
        table.contains("attention engine ×9 · tile ×8, tensor-ops ×1"),
        "the split is beside the entry count:\n{table}"
    );
}

/// One execution that served every entry needs no count: it would only
/// repeat the component's own, and the reading — "this component took the decode
/// kernel, all nine times" — is the same either way.
#[test]
fn a_row_served_one_way_prints_the_bare_name() {
    let mut measurement = measurement();
    measurement.breakdown.tree[0].label = "attention engine".to_string();
    measurement.breakdown.tree[0].children.clear();
    measurement.breakdown.tree[0].entries = 28;
    measurement.breakdown.tree[0].variants = vec![Variant {
        name: "decode".to_string(),
        entries: 28,
    }];

    let table = Report::new(&measurement).to_string();
    assert!(
        table.contains("attention engine ×28 · decode"),
        "the name alone:\n{table}"
    );
    assert!(
        !table.contains("decode ×28"),
        "and not its count twice:\n{table}"
    );
}

/// The component column sizes itself to what it has to hold, so a long
/// variant widens the table rather than pushing one component's numbers out of
/// their columns and leaving the rest aligned to nothing.
#[test]
fn every_row_keeps_its_columns_when_a_heading_grows() {
    let mut measurement = measurement();
    measurement.breakdown.tree[0].label = "attention engine".to_string();
    measurement.breakdown.tree[0].entries = 9;
    measurement.breakdown.tree[0].variants = vec![
        Variant {
            name: "prefill-fold".to_string(),
            entries: 8,
        },
        Variant {
            name: "tensor-ops".to_string(),
            entries: 1,
        },
    ];

    let table = Report::new(&measurement).to_string();
    // Where a right-aligned column ends, on the header and on the
    // subheading beneath it.
    let ends = |line: &str, word: &str| {
        table
            .lines()
            .find(|found| found.contains(line))
            .and_then(|found| found.find(word))
            .map(|at| at + word.len())
    };
    assert_eq!(
        ends("gain ms", "share"),
        ends("recoverable", "of work"),
        "the header and its subheading share one column layout:\n{table}"
    );
    // And the rule follows the column rather than staying at the width a
    // narrower table used, which would leave it ending mid-heading.
    let rule = table
        .lines()
        .map(|line| line.trim())
        .find(|line| !line.is_empty() && line.chars().all(|glyph| glyph == '─'))
        .expect("the rule under the header")
        .chars()
        .count();
    assert!(
        rule > 88,
        "the rule widened with the column ({rule} columns):\n{table}"
    );
    // And the heading ends inside its column rather than running into the
    // figures — which is the failure the fixed width would have produced.
    let widened = table
        .lines()
        .find(|line| line.contains("attention engine"))
        .expect("the widened component");
    let after = widened
        .split_once("tensor-ops ×1")
        .expect("the heading, in full")
        .1;
    assert!(
        after.starts_with(' '),
        "the figures do not butt up against the heading:\n{widened}"
    );
}

/// A kernel's figures sit in its component's columns, whatever the depth:
/// a kernel line two columns to the right reads its milliseconds as the
/// share beside them.
#[test]
fn a_kernel_line_keeps_its_components_columns() {
    let measurement = measurement();
    let table = Report::new(&measurement).to_string();
    // The column, in characters, where the milliseconds figure after the
    // label ends: `·` and `×` are wider than a byte.
    let ms_end = |needle: &str| {
        let line = table
            .lines()
            .find(|line| line.contains(needle))
            .unwrap_or_else(|| panic!("no line with {needle}:\n{table}"));
        let (before, after) = line.split_once(needle).expect("found above");
        let digits = after
            .find(|glyph: char| glyph.is_ascii_digit())
            .expect("a figure");
        let figure = after[digits..].split(' ').next().expect("a figure");
        before.chars().count()
            + needle.chars().count()
            + after[..digits].chars().count()
            + figure.chars().count()
    };
    for (component, kernel) in [
        ("embedding", "· Gather ×1"),
        ("query ×2", "· Matmul ×2"),
        ("attn norm ×2", "· RmsNormKernel ×2"),
    ] {
        assert_eq!(ms_end(component), ms_end(kernel), "{kernel}:\n{table}");
    }
    assert_eq!(
        ms_end("embedding"),
        ms_end("· Reshape ×1"),
        "an untagged kernel too:\n{table}"
    );
}

/// Past the column's cap a heading is cut, and cut visibly.
///
/// The cap exists so one name cannot push every number off a terminal; the
/// component it caps still has to line up with the rest, because the component with the
/// most to say — the one that routed four ways — is the one a reader came
/// for, and it would be the only unreadable line in the table.
#[test]
fn a_heading_past_the_cap_is_elided_rather_than_overflowing() {
    let mut measurement = measurement();
    measurement.breakdown.tree[0].label = "an operator with a very long name indeed".to_string();
    measurement.breakdown.tree[0].children.clear();
    measurement.breakdown.tree[0].entries = 4;
    measurement.breakdown.tree[0].variants = ["tile", "cubek", "prefill-fold", "tensor-ops"]
        .into_iter()
        .map(|name| Variant {
            name: name.to_string(),
            entries: 1,
        })
        .collect();

    let table = Report::new(&measurement).to_string();
    let component = table
        .lines()
        .find(|line| line.contains("an operator with"))
        .expect("the capped component");
    assert!(
        component.contains('…'),
        "the cut is marked rather than silent:\n{component}"
    );

    // And its figures sit in the columns the header set, which is the
    // property the cut protects. Measured in columns rather than bytes:
    // `×` and `…` are wider than one byte, and an offset would make the
    // elided component look misaligned when it is not.
    let header = table
        .lines()
        .find(|line| line.contains("component") && line.contains("gain ms"))
        .expect("the header");
    // The bare `ms` column, right-aligned like every value under it.
    let at = header.find(" ms").expect("the ms column") + 3;
    let column = header[..at].chars().count();

    let ordinary = table
        .lines()
        .find(|line| line.contains("final norm"))
        .expect("a component with a short heading");
    for line in [component, ordinary] {
        let glyph = |column: usize| line.chars().nth(column);
        assert!(
            glyph(column - 1).is_some_and(|glyph| glyph.is_ascii_digit()),
            "a figure ends where the header's `ms` does:\n{line}"
        );
        assert_eq!(
            glyph(column),
            Some(' '),
            "and the next column starts after it:\n{line}"
        );
    }
}

/// Saturating the ladder's subtractions would print "0.0 on the table"
/// under rungs that plainly exceed the run — which reads as "nothing to
/// win", the opposite of what happened.
#[test]
fn an_incoherent_ladder_says_so_rather_than_reporting_nothing_to_win() {
    let inverted = Ladder {
        measured: Duration::from_millis(715),
        host: Duration::ZERO,
        kernels: Duration::from_millis(88_535),
        fused: Duration::from_millis(102_582),
    };
    assert!(!inverted.coherent());
    assert_eq!(
        inverted.total(),
        Duration::ZERO,
        "the saturation is why this must not be printed as a result"
    );

    let real = Ladder {
        measured: Duration::from_millis(1000),
        host: Duration::ZERO,
        kernels: Duration::from_millis(600),
        fused: Duration::from_millis(400),
    };
    assert!(real.coherent());
}

/// A priced component that measured no time keeps its bound and floor: its
/// parent's floor counts them, and blanks would leave that figure with
/// nothing to be reconciled against.
#[test]
fn an_unscored_priced_row_keeps_its_floor() {
    let mut measurement = measurement();
    measurement.breakdown.tree[1].children[1].children[0].kernels[0].total = Duration::ZERO;

    let rendered = Report::new(&measurement);
    let query = &measurement.breakdown.tree[1].children[1].children[0];
    assert!(
        rendered.roofline().score_of(query).is_none(),
        "nothing measured to score"
    );
    let floor = rendered
        .roofline()
        .floor_of(query)
        .expect("the query is priced");
    let table = rendered.to_string();
    let component = table
        .lines()
        .find(|line| line.trim_start().starts_with("query"))
        .expect("the query's component");
    assert!(component.contains(&floor.bound.to_string()), "{component}");
    assert!(
        component.contains(&Millis(floor.time).to_string()),
        "{component}"
    );
}

/// A kernel that launched and measured nothing is a lost timing, said in
/// the summary — and the marks and the worklist that read those timings
/// say they cannot be trusted rather than "nothing to win".
#[test]
fn a_kernel_that_measured_no_time_is_reported_lost() {
    let mut measurement = measurement();
    assert_eq!(measurement.breakdown.untimed().count(), 0);
    let table = Report::new(&measurement).to_string();
    assert!(!table.contains("untimed"), "{table}");

    measurement.breakdown.tree[1].children[1].children[0].kernels[0].total = Duration::ZERO;
    assert_eq!(measurement.breakdown.untimed().count(), 1);
    let table = Report::new(&measurement).to_string();
    assert!(
        table.contains("untimed") && table.contains("1 kernels, 2 launches"),
        "{table}"
    );
    assert!(!table.contains("Nothing to win"), "{table}");
}

/// A wait before a single launch is the host's work ahead of it; no
/// launch can be taken away from one, so it is not "fewer launches".
#[test]
fn a_wait_before_one_launch_is_host_work() {
    let mut measurement = measurement();
    measurement.breakdown.timed_alone = false;
    measurement.breakdown.tree[0].own_wait = Duration::from_micros(30);

    let table = Report::new(&measurement).to_string();
    let line = table
        .lines()
        .find(|line| line.contains("embedding") && line.contains("host work"))
        .unwrap_or_else(|| panic!("the embedding's worklist line:\n{table}"));
    assert!(line.contains("before its one launch"), "{line}");
}

#[test]
fn the_ladder_never_promises_more_than_the_run_took() {
    let measurement = measurement();
    let rendered = Report::new(&measurement);
    let ladder = rendered.ladder();
    assert!(
        ladder.total() <= ladder.measured,
        "a gain larger than the time it came from is not a gain"
    );
    assert!(
        ladder.fused <= ladder.kernels,
        "perfect fusion cannot be slower than each part at its own roof"
    );
}

#[test]
fn a_repeated_component_says_how_many_times_it_ran() {
    let measurement = measurement();
    let table = Report::new(&measurement).to_string();
    // Two layers, one component: without the count a reader would divide by the
    // wrong number to get a per-layer figure.
    assert!(
        table.contains("transformer block ×2"),
        "the stack's component carries its layer count:\n{table}"
    );
}

/// The reading at `labels` from the root, in `components`.
fn reading_at<'r, 'a>(
    components: &'r [crate::ComponentReading<'a>],
    labels: &[&str],
) -> &'r crate::ComponentReading<'a> {
    let path = ComponentPath::new(labels.iter().copied());
    components
        .iter()
        .flat_map(crate::ComponentReading::walk)
        .map(|(_, reading)| reading)
        .find(|reading| reading.path == path)
        .unwrap_or_else(|| panic!("no component at {path}"))
}

/// A front door reads a component as the table prints it. [`measurement`]'s kernels sum to
/// 1290 µs, timed alone and apportioned onto its 2000 µs clean run, so `query`'s 160 µs read
/// as 2000 × 160 / 1290 = 248.06 µs and a 12.4% share; its 40 MB at 198.9 GB/s are a 201.1 µs
/// floor on `bytes`, reached at 201.1 / 248.06 = 81.1% of the peak. A run timed alone does not
/// split off the host.
#[test]
fn a_component_reads_as_the_table_prints_it() {
    let measurement = measurement();
    let report = Report::new(&measurement);
    let components = report.components();
    let query = reading_at(&components, &["transformer block", "attention", "query"]);

    let time = query.time.expect("its work is its own").as_secs_f64() * 1e6;
    assert!((time - 248.062).abs() < 0.01, "{time} µs");
    let share = query.share.expect("the run timed its kernels").0;
    assert!((share - 0.124_031).abs() < 1e-6, "{share}");
    assert_eq!(query.host, None, "a run timed alone splits off no host");
    assert_eq!(query.fused, None);
    let score = query.score.expect("priced, and its time is its own");
    assert_eq!(score.floor.bound, Bound::Bytes);
    let floor = score.floor.time.as_secs_f64() * 1e6;
    assert!((floor - 201.106).abs() < 0.01, "{floor} µs");
    assert!((score.achieved - 0.8107).abs() < 1e-3, "{}", score.achieved);
    let names: Vec<&str> = query
        .kernels
        .iter()
        .map(|kernel| kernel.name.as_str())
        .collect();
    assert_eq!(names, ["Matmul"]);

    // Two roots and the untagged `Reshape` hold every kernel of the run.
    let unclaimed = report.unclaimed();
    assert_eq!(unclaimed.len(), 1);
    assert_eq!(unclaimed[0].unclaimed, crate::Unclaimed::Untagged);
    assert_eq!(unclaimed[0].kernels[0].name, "Reshape");
    let total: f64 = components
        .iter()
        .map(|root| root.share.expect("timed").0)
        .chain(
            unclaimed[0]
                .kernels
                .iter()
                .map(|kernel| kernel.share.expect("timed").0),
        )
        .sum();
    assert!(
        (total - 1.0).abs() < 1e-9,
        "the shares cover the run: {total}"
    );

    // Timed in place, the 2000 µs clean run less its 1290 µs of kernels is 710 µs of host,
    // charged by how long the device waited: `query` waited 100 µs of the run's 400.
    let mut in_place = measurement.clone();
    in_place.breakdown.timed_alone = false;
    in_place.breakdown.tree[1].children[1].children[0].own_wait = Duration::from_micros(100);
    in_place.breakdown.tree[3].own_wait = Duration::from_micros(300);
    let report = Report::new(&in_place);
    let components = report.components();
    let query = reading_at(&components, &["transformer block", "attention", "query"]);
    let host = query
        .host
        .expect("an in-place run splits off the host")
        .as_secs_f64()
        * 1e6;
    assert!((host - 177.5).abs() < 0.01, "{host} µs");
}

/// A component whose work all fused into a kernel elsewhere hands a front door no time,
/// share or host rather than zeros — the table prints `fused ↓` there, since a zero reads
/// as a component that cost nothing — and sets its floor aside, as the table does: the kernel
/// that did its work carries it.
#[test]
fn a_component_fused_elsewhere_reads_no_time() {
    let mut measurement = measurement();
    measurement.breakdown.tree[1].children[0].kernels.clear();
    measurement.breakdown.tree[1].kernels = vec![Kernel {
        fuses: vec![
            ComponentPath::new(["attn norm"]),
            ComponentPath::new(["attention", "query"]),
        ],
        ..kernel("ElemwiseMatmul", 2, 70)
    }];
    let report = Report::new(&measurement);
    let components = report.components();
    let norm = reading_at(&components, &["transformer block", "attn norm"]);
    assert_eq!(norm.fused, Some(FusedShare::All));
    assert_eq!((norm.time, norm.share, norm.host), (None, None, None));
    assert!(norm.score.is_none(), "nothing of its own to score");
    assert!(norm.floor.is_none(), "its floor is the fused kernel's");
}

#[test]
fn the_device_header_prints_the_fp4_ceiling_when_measured() {
    let mut measurement = measurement();
    assert!(!Report::new(&measurement).to_string().contains("at FP4"));

    measurement.peaks = Some(Peaks {
        block_scaled_fp4_flops: Some(1600.0e12),
        ..peaks()
    });
    let table = Report::new(&measurement).to_string();
    assert!(
        table.contains("· 1600.0 TFLOP/s at FP4"),
        "expected FP4 ceiling in device header:\n{table}"
    );
}

#[test]
fn a_composite_is_held_to_the_fp4_arithmetic_of_its_parts() {
    let mut measurement = measurement();
    let peaks = Peaks {
        block_scaled_fp4_flops: Some(1600.0e12),
        ..peaks()
    };
    let child = Component {
        label: "fp4 linear".into(),
        bounds: Some(Bounds {
            read: 1_000,
            write: 1_000,
            flops: 0,
            fp4_flops: 1_600_000_000_000,
        }),
        ..component()
    };
    let parent = Component {
        label: "model".into(),
        bounds: Some(Bounds {
            read: 1_000,
            write: 1_000,
            flops: 0,
            fp4_flops: 0,
        }),
        children: vec![child],
        ..component()
    };
    measurement.breakdown.tree = vec![parent];

    let roofline = Roofline::new(&measurement.breakdown, peaks, TimeReading::InPlace);
    let floor = roofline
        .floor_of(&measurement.breakdown.tree[0])
        .expect("the composite declared bounds");
    assert_eq!(floor.bound, Bound::Flops);
    assert!(
        (floor.time.as_secs_f64() - 0.001).abs() < 1e-9,
        "{:?}",
        floor.time
    );
}
