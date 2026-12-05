#![cfg(feature = "capture")]

use burn_tensor::{Bool, Device, Tensor};

fn record(ops: impl FnOnce(&Device)) {
    let device = Device::capture();
    device
        .capture_scope(|scope| {
            ops(&device);
            scope.complete([], [])
        })
        .unwrap();
}

#[test]
#[should_panic(expected = "Incompatible size at dimension '1'")]
fn mask_fill_rejects_incompatible_mask() {
    record(|device| {
        let input = Tensor::<2>::zeros([1, 2], device);
        let mask = Tensor::<2, Bool>::zeros([1, 3], device);
        let _ = input.mask_fill(mask, 1.0);
    });
}

#[test]
#[should_panic(expected = "Incompatible size at dimension '1'")]
fn mask_where_rejects_conflict_between_mask_and_replacement() {
    record(|device| {
        let input = Tensor::<2>::zeros([1, 1], device);
        let mask = Tensor::<2, Bool>::zeros([1, 3], device);
        let replacement = Tensor::<2>::zeros([1, 2], device);
        let _ = input.mask_where(mask, replacement);
    });
}

#[test]
fn mask_ops_broadcast_singleton_dimensions() {
    record(|device| {
        let input = Tensor::<2>::zeros([2, 1], device);
        let mask = Tensor::<2, Bool>::zeros([1, 3], device);
        let replacement = Tensor::<2>::zeros([1, 1], device);
        assert_eq!(input.clone().mask_fill(mask.clone(), 1.0).dims(), [2, 3]);
        assert_eq!(input.mask_where(mask, replacement).dims(), [2, 3]);
    });
}
