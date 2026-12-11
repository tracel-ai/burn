//! What an instrumented run on a sharded compute device of two cards records: one row per kind
//! of collective, each member's part of every kernel, each timed on its own card, and the lead's
//! floor and peaks.
#![cfg(any(feature = "sharded-tests-cuda", feature = "sharded-tests-rocm"))]

use std::sync::{Mutex, MutexGuard};
use std::time::Duration;

use burn_instrument::{
    Bounds, CollectiveOrigin, CollectivePath, ComponentPath, Instrument, Peaks, compute,
    tensor_bytes, tensor_dims,
};
use burn_tensor::{
    Device, DeviceType, Distribution, FloatDType, MemoryAccess, PeakKey, Sharding, Shards, Tensor,
};

/// What `#[compute]` expands to, as a crate depending on `burn` sees it.
mod burn {
    pub use burn_instrument as instrument;
}

/// Rows and columns of the product, and its inner dim before it is split over the members.
const SIDE: usize = 256;

struct Project;

impl Project {
    /// A partial sum, which `exp` cannot take until it is all-reduced.
    #[compute(bounds = Self::bounds)]
    fn forward(&self, lhs: Tensor<2>, rhs: Tensor<2>) -> Tensor<2> {
        lhs.matmul(rhs).exp()
    }

    /// Reads both operands and writes the product: on the lead, its shards and a whole partial
    /// sum.
    fn bounds(&self, lhs: &Tensor<2>, rhs: &Tensor<2>) -> Bounds {
        let [rows, inner] = tensor_dims(lhs);
        let [_, columns] = tensor_dims(rhs);
        Bounds {
            read: tensor_bytes(lhs) + tensor_bytes(rhs),
            write: (rows * columns * size_of::<f32>()) as u64,
            flops: 2 * (rows * inner * columns) as u64,
            fp4_flops: 0,
        }
    }
}

/// A component of its own, named for its type, that computes what a [`Project`] does.
struct Second;

impl Second {
    #[compute(bounds = Self::bounds)]
    fn forward(&self, lhs: Tensor<2>, rhs: Tensor<2>) -> Tensor<2> {
        lhs.matmul(rhs).exp()
    }

    fn bounds(&self, lhs: &Tensor<2>, rhs: &Tensor<2>) -> Bounds {
        Project.bounds(lhs, rhs)
    }
}

/// Held by each test from its first launch to its last: an instrument's observer is
/// process-wide, and the harness runs tests at once.
static CARDS: Mutex<()> = Mutex::new(());

fn hold_cards() -> MutexGuard<'static, ()> {
    CARDS
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// The runtime's first two cards.
fn cards() -> Vec<Device> {
    #[cfg(feature = "sharded-tests-cuda")]
    let runtime = DeviceType::Cuda;
    #[cfg(all(feature = "sharded-tests-rocm", not(feature = "sharded-tests-cuda")))]
    let runtime = DeviceType::Rocm;
    let cards: Vec<Device> = Device::enumerate(runtime)
        .into_vec()
        .into_iter()
        .take(2)
        .collect();
    assert_eq!(cards.len(), 2, "two cards of the runtime are needed");
    cards
}

/// A sharded compute device of the runtime's first two cards, its members, and the operands of a
/// [`Project`], run once so the communicator is set up and the kernels compiled.
fn two_cards() -> (Device, Vec<Device>, Tensor<2>, Tensor<2>) {
    let members = cards();
    let device = Device::shard_options(&members)
        .init()
        .expect("two cards form a sharded compute device");
    let (lhs, rhs) = operands(&device, &members, &[SIDE / 2; 2]);
    drop(Project.forward(lhs.clone(), rhs.clone()));
    device.sync().expect("the device answers before the run");
    (device, members, lhs, rhs)
}

/// A [`Project`]'s operands on `device`, its inner dim cut into `inner[i]` on member `i`.
fn operands(device: &Device, members: &[Device], inner: &[usize]) -> (Tensor<2>, Tensor<2>) {
    let shards = |shape: fn(usize) -> [usize; 2], dim| {
        let shards = members
            .iter()
            .zip(inner)
            .map(|(member, &inner)| {
                Tensor::<2>::random(shape(inner), Distribution::Default, member)
            })
            .collect();
        Tensor::from_shards(
            Shards {
                shards,
                sharding: Sharding::Split { dim },
            },
            device,
        )
        .expect("the shards split one tensor")
    };
    (
        shards(|inner| [SIDE, inner], 1),
        shards(|inner| [inner, SIDE], 0),
    )
}

#[test]
fn an_all_reduce_is_one_row_with_each_members_part_timed() {
    let _cards = hold_cards();
    let (device, _, lhs, rhs) = two_cards();
    let breakdown =
        Instrument::new(&device).breakdown(|| Project.forward(lhs.clone(), rhs.clone()));

    let reshardings: Vec<_> = breakdown
        .reshardings
        .iter()
        .map(|tally| {
            (
                tally.operation.as_str(),
                tally.from,
                tally.to,
                tally.count,
                tally.bytes,
            )
        })
        .collect();
    assert_eq!(
        reshardings,
        [(
            "Float::Exp",
            Sharding::PartialSum,
            Sharding::Replicated,
            1,
            (SIDE * SIDE * 4) as u64
        )]
    );
    let per_member = breakdown.per_member.expect("two members are timed apart");
    let rows: Vec<_> = per_member
        .collectives
        .iter()
        .filter(|row| row.operation == "all_reduce")
        .collect();
    let [row] = rows.as_slice() else {
        panic!("one all-reduce row: {:?}", per_member.collectives);
    };
    assert!(
        matches!(row.path, CollectivePath::Native { .. }),
        "{:?}",
        row.path
    );
    assert_eq!(row.bytes, (SIDE * SIDE * 4) as u64);
    assert_eq!(row.members.len(), 2);
    for (index, member) in row.members.iter().enumerate() {
        assert!(!member.part.is_zero(), "member {index}: {row:?}");
    }
}

/// End to end, on a fused run: two components each issue one all-reduce, and each gets a row of
/// its own.
#[test]
fn a_collective_is_placed_where_it_was_issued() {
    let _cards = hold_cards();
    let (device, _, lhs, rhs) = two_cards();
    let breakdown = Instrument::new(&device).breakdown(|| {
        let first = Project.forward(lhs.clone(), rhs.clone());
        let second = Second.forward(lhs.clone(), rhs.clone());
        (first, second)
    });

    assert!(!breakdown.unfused, "the run is fused");
    let origins: Vec<CollectiveOrigin> = breakdown
        .tree
        .iter()
        .map(|component| CollectiveOrigin::Component(ComponentPath::new([&component.label])))
        .collect();
    assert_eq!(origins.len(), 2, "two components: {:?}", breakdown.tree);
    let per_member = breakdown.per_member.expect("two members are timed apart");
    let rows: Vec<_> = per_member
        .collectives
        .iter()
        .filter(|row| row.operation == "all_reduce")
        .map(|row| (row.origin.clone(), row.count))
        .collect();
    assert_eq!(
        rows,
        origins
            .into_iter()
            .map(|origin| (origin, 1))
            .collect::<Vec<_>>(),
        "{:?}",
        per_member.collectives
    );
}

#[test]
fn each_members_part_of_a_kernel_is_kept() {
    let _cards = hold_cards();
    let (device, _, lhs, rhs) = two_cards();
    let breakdown =
        Instrument::new(&device).breakdown(|| Project.forward(lhs.clone(), rhs.clone()));

    let [project] = breakdown.tree.as_slice() else {
        panic!("one component: {:?}", breakdown.tree);
    };
    let mut each = [Duration::ZERO; 2];
    for kernel in &project.kernels {
        assert_eq!(
            kernel.members.iter().sum::<Duration>(),
            kernel.total,
            "every kernel ran on a member: {kernel:?}"
        );
        for (time, member) in each.iter_mut().zip(&kernel.members) {
            *time += *member;
        }
    }
    assert!(each.iter().all(|time| !time.is_zero()), "{each:?}");
}

#[test]
fn the_device_is_probed_on_its_lead() {
    let _cards = hold_cards();
    let (device, members, _, _) = two_cards();

    let peaks = Peaks::new(&device, FloatDType::F32);
    assert!(peaks.copy_bytes_per_s.is_some(), "{peaks:?}");
    assert_eq!(peaks, Peaks::new(&members[0], FloatDType::F32));
}

/// An uneven split, so the lead's floor is its own larger share and not half the device's.
#[test]
fn the_lead_is_priced_at_its_own_shards() {
    let _cards = hold_cards();
    let (device, members, _, _) = two_cards();
    let inner = [SIDE / 2 + 1, SIDE / 2];
    let (lhs, rhs) = operands(&device, &members, &inner);
    let breakdown =
        Instrument::new(&device).breakdown(|| Project.forward(lhs.clone(), rhs.clone()));

    let [project] = breakdown.tree.as_slice() else {
        panic!("one component: {:?}", breakdown.tree);
    };
    let lead = inner[0];
    assert_eq!(
        project.lead_bounds,
        Some(Bounds {
            read: (2 * SIDE * lead * size_of::<f32>()) as u64,
            write: (SIDE * SIDE * size_of::<f32>()) as u64,
            flops: (2 * SIDE * lead * SIDE) as u64,
            fp4_flops: 0,
        })
    );
}

/// Codex's case: a sharded compute device of one card is a plain device, its lead neither priced
/// nor probed.
#[test]
fn a_sharded_device_of_one_card_is_a_plain_device() {
    let _cards = hold_cards();
    let card = &cards()[..1];
    let device = Device::shard_options(card)
        .init()
        .expect("one card forms a sharded compute device");
    let (lhs, rhs) = operands(&device, card, &[SIDE]);
    let breakdown =
        Instrument::new(&device).breakdown(|| Project.forward(lhs.clone(), rhs.clone()));

    assert_eq!(breakdown.per_member, None);
    let [project] = breakdown.tree.as_slice() else {
        panic!("one component: {:?}", breakdown.tree);
    };
    assert_eq!(project.lead_bounds, None);
    assert_eq!(
        project.bounds,
        Some(Bounds {
            read: (2 * SIDE * SIDE * size_of::<f32>()) as u64,
            write: (SIDE * SIDE * size_of::<f32>()) as u64,
            flops: (2 * SIDE * SIDE * SIDE) as u64,
            fp4_flops: 0,
        })
    );
    let own_copy = (device.measure_peaks(&[PeakKey::Memory(MemoryAccess::Copy)]))
        .into_iter()
        .next()
        .and_then(Result::ok)
        .map(|peak| peak.per_second)
        .filter(|per_second| per_second.is_finite() && *per_second > 0.0);
    assert_eq!(
        Peaks::new(&device, FloatDType::F32).copy_bytes_per_s,
        own_copy
    );
}
