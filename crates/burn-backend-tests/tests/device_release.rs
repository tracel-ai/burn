//! Releasing a device. In its own binary: the release would pull the device out from under tests
//! running beside it.

#![cfg(feature = "cube")]

extern crate alloc;

pub type FloatElem = f32;
#[allow(unused)]
pub type IntElem = i32;

#[path = "common/backend.rs"]
mod backend;

use backend::*;
use burn_tensor::{Device, TensorData};

/// A released device runs again: its next use starts it anew.
#[test]
fn a_released_device_runs_again() {
    let device = Device::default();
    (TestTensor::<1>::from_floats([1.0, 2.0], &device) * 2.0).into_data();

    device.release().expect("the device should release");
    let after = (TestTensor::<1>::from_floats([3.0, 4.0], &device) * 2.0).into_data();

    after.assert_eq(&TensorData::from([6.0f32, 8.0]), false);
}
