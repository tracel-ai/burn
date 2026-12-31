//! What an instrumented run across two cards records when each runs part of the model in turn,
//! as a model split by layers does: each card is a member, timed on its own.
#![cfg(any(feature = "sharded-tests-cuda", feature = "sharded-tests-rocm"))]

use burn_instrument::{
    Bounds, Instrument, MemberSchedule, Observing, SharedObservation, compute, observing,
};
use burn_tensor::{Device, DeviceType, Distribution, Tensor};

/// What `#[compute]` expands to, as a crate depending on `burn` sees it.
mod burn {
    pub use burn_instrument as instrument;
}

const SIDE: usize = 256;

struct Stage;

impl Stage {
    #[compute(label = "first card", bounds = Bounds::default())]
    fn first(&self, input: Tensor<2>, weight: Tensor<2>) -> Tensor<2> {
        input.matmul(weight).exp()
    }

    #[compute(label = "second card", bounds = Bounds::default())]
    fn second(&self, input: Tensor<2>, weight: Tensor<2>) -> Tensor<2> {
        input.matmul(weight).exp()
    }
}

#[test]
fn each_card_of_a_run_split_across_two_is_timed_as_a_member() {
    let _serial = serial();
    let cards = cards();
    let [first, second] = cards.as_slice() else {
        panic!("two cards of the runtime are needed");
    };
    let random = |device| Tensor::<2>::random([SIDE, SIDE], Distribution::Default, device);
    let (input, first_weight, second_weight) = (random(first), random(first), random(second));
    let run = || {
        let hidden = Stage.first(input.clone(), first_weight.clone());
        Stage.second(hidden.to_device(second), second_weight.clone())
    };

    assert_each_card_timed(&cards, run);
}

#[test]
fn a_card_whose_layers_run_on_a_thread_that_joined_the_run_is_timed_as_a_member() {
    let _serial = serial();
    let cards = cards();
    let [first, second] = cards.as_slice() else {
        panic!("two cards of the runtime are needed");
    };
    let random = |device| Tensor::<2>::random([SIDE, SIDE], Distribution::Default, device);
    let (input, first_weight, second_weight) = (random(first), random(first), random(second));
    let run = || {
        let hidden = Stage.first(input.clone(), first_weight.clone());
        let shared = observing().and_then(Observing::share);
        std::thread::scope(|scope| {
            scope
                .spawn(|| {
                    let _joined = shared.as_ref().map(SharedObservation::join);
                    Stage.second(hidden.to_device(second), second_weight.clone())
                })
                .join()
                .expect("the second card's thread ran")
        })
    };

    assert_each_card_timed(&cards, run);
}

/// The first two cards of the runtime the tests run on.
fn cards() -> Vec<Device> {
    #[cfg(feature = "sharded-tests-cuda")]
    let runtime = DeviceType::Cuda;
    #[cfg(all(feature = "sharded-tests-rocm", not(feature = "sharded-tests-cuda")))]
    let runtime = DeviceType::Rocm;
    Device::enumerate(runtime)
        .into_vec()
        .into_iter()
        .take(2)
        .collect()
}

/// One test at a time, from its first tensor: an instrument watches every launch in the process.
fn serial() -> std::sync::MutexGuard<'static, ()> {
    static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());
    SERIAL
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn assert_each_card_timed(cards: &[Device], mut run: impl FnMut() -> Tensor<2>) {
    // Once before the run, so the kernels are compiled: read back, since a fused card's sync
    // drains only this thread's queue and leaves a joined thread's work unrun.
    run().into_data();
    for card in cards {
        card.sync().expect("the card answers before the run");
    }

    let breakdown = Instrument::for_devices(cards).breakdown(run);

    for label in ["first card", "second card"] {
        let stage = (breakdown.tree.iter()).find(|component| component.label == label);
        assert!(
            stage.is_some_and(|stage| !stage.total_time().is_zero()),
            "{label}'s kernels land under its component: {:?}",
            breakdown.tree
        );
    }
    let per_member = breakdown.per_member.expect("each card is timed apart");
    assert_eq!(per_member.members.len(), 2);
    assert_eq!(per_member.schedule, MemberSchedule::Sequential);
    for (index, member) in per_member.members.iter().enumerate() {
        assert!(!member.on_device.is_zero(), "card {index}: {per_member:?}");
    }
}
