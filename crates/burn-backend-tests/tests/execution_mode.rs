//! Tests of the execution modes a device opens with [`Device::mode`].
//!
//! Kept in its own test binary because a process mode that discards launches
//! applies to the whole process on the cubecl runtimes, including the launches
//! of unrelated tests; the tests are `#[serial]` for the same reason. Run with
//! the `remote` feature, they open the modes on the server.
//!
//! A kernel counts as registered only the first time the process meets it, so
//! each test counts a computation no other test runs.

extern crate alloc;

pub type FloatElem = f32;
#[allow(unused)]
pub type IntElem = i32;

#[path = "common/backend.rs"]
mod backend;

use backend::*;
use burn_tensor::module::{AttentionCache, attention, attention_fallback};
use burn_tensor::ops::AttentionModuleOptions;
use burn_tensor::{Device, Distribution, ProcessMode, StreamMode, TensorData, Tolerance, s};
use serial_test::serial;

/// Whether `device` applies execution modes, asserting that a cubecl device
/// does: a test on a backend that compiles nothing has nothing to check.
fn applies_modes(device: &Device) -> bool {
    let probe = device.mode(ProcessMode::CompileOnly).unwrap();
    let applies = probe.applies();
    probe.close().unwrap();
    assert!(
        applies || !cfg!(feature = "cube"),
        "a cubecl device applies its modes"
    );
    applies
}

/// A step put back to executing inside a pass that discards launches runs, and
/// the pass counts the kernels it reached.
#[test]
#[serial]
fn a_stream_in_execute_runs_inside_a_discarding_pass() {
    let device = Device::default();
    if !applies_modes(&device) {
        return;
    }
    let input = TestTensor::<2>::from_data([[1.0, 2.0], [3.0, 4.0]], &device);
    device.sync().unwrap();

    let compile = device.mode(ProcessMode::CompileOnly).unwrap();
    let reader = compile.reader();
    let execute = device.mode(StreamMode::Execute).unwrap();
    let output = input.clone().mul_scalar(3.5).add_scalar(-2.0).into_data();
    execute.close().unwrap();
    let statistics = compile.close().unwrap();

    output.assert_approx_eq::<FloatElem>(
        &TestTensor::<2>::from_data([[1.5, 5.0], [8.5, 12.0]], &device).into_data(),
        Tolerance::default(),
    );
    assert!(
        statistics.compilation.registered > 0,
        "the pass reached the step's kernels: {statistics:?}"
    );
    assert!(
        reader.statistics().is_err(),
        "a closed mode has no statistics to read"
    );
}

/// The tuning snapshot includes compilation gathered in the preceding compile pass.
#[test]
#[serial]
fn tuning_statistics_include_the_compile_pass() {
    let device = Device::default();
    if !applies_modes(&device) {
        return;
    }
    let input = TestTensor::<1>::from_data([0.5, 1.5], &device);
    device.sync().unwrap();

    let compile = device.mode(ProcessMode::CompileOnly).unwrap();
    let _compiled = input.clone().cos().sin();
    let before = compile.close().unwrap();
    assert!(before.compilation.registered > 0);
    assert!(before.compilation.settled() < before.compilation.registered);

    let tune = device.mode(ProcessMode::CompileAndAutotune).unwrap();
    assert_eq!(tune.reader().statistics().unwrap(), before);
    let _tuned = input.cos().sin();
    let after = tune.close().unwrap();
    assert!(after.compilation.registered >= before.compilation.registered);
    assert_eq!(after.compilation.settled(), after.compilation.registered);

    let next = device
        .mode(ProcessMode::CompileAndAutotune)
        .unwrap()
        .close()
        .unwrap();
    assert_eq!(next.compilation.registered, 0);
}

/// Work registered before the mode opens runs, even when a backend still holds
/// it queued: it was registered to execute.
#[test]
#[serial]
fn work_registered_before_the_mode_opens_runs() {
    let device = Device::default();
    if !applies_modes(&device) {
        return;
    }
    let input = TestTensor::<1>::from_data([0.0, 1.0], &device);
    device.sync().unwrap();
    let before = input.exp();

    let compile = device.mode(ProcessMode::CompileOnly).unwrap();
    compile.close().unwrap();

    before.into_data().assert_approx_eq::<FloatElem>(
        &TestTensor::<1>::from_data([1.0, core::f32::consts::E], &device).into_data(),
        Tolerance::default(),
    );
}

/// Work registered under the mode is counted by it, even when a backend still
/// holds it queued at the close, and even when another thread closes it.
#[test]
#[serial]
fn work_registered_under_the_mode_counts_whoever_closes_it() {
    let device = Device::default();
    if !applies_modes(&device) {
        return;
    }
    let input = TestTensor::<1>::from_data([0.5, 1.5], &device);
    device.sync().unwrap();

    let compile = device.mode(ProcessMode::CompileOnly).unwrap();
    let _discarded = input.tanh().sqrt();
    let statistics = std::thread::spawn(move || compile.close().unwrap())
        .join()
        .unwrap();

    assert!(
        statistics.compilation.registered > 0,
        "the queued work ran under the mode: {statistics:?}"
    );
}

/// One process mode is open at a time where it applies; opening the mode
/// already open joins it, and it stays open until the last guard closes.
#[test]
#[serial]
fn another_mode_is_refused_while_one_is_open() {
    let device = Device::default();
    if !applies_modes(&device) {
        return;
    }

    let tune = device.mode(ProcessMode::CompileAndAutotune).unwrap();
    assert!(device.mode(ProcessMode::CompileOnly).is_err());

    let joined = device.mode(ProcessMode::CompileAndAutotune).unwrap();
    tune.close().unwrap();
    joined.reader().statistics().unwrap();
    assert!(
        device.mode(ProcessMode::CompileOnly).is_err(),
        "the joined guard still holds the mode open"
    );
    joined.close().unwrap();

    device
        .mode(ProcessMode::CompileOnly)
        .unwrap()
        .close()
        .unwrap();
}

/// A dropped guard closes its mode: launches run again after it.
#[test]
#[serial]
fn a_dropped_guard_closes_its_mode() {
    let device = Device::default();
    if !applies_modes(&device) {
        return;
    }
    let input = TestTensor::<1>::from_data([1.0, 2.0], &device);

    let compile = device.mode(ProcessMode::CompileOnly).unwrap();
    core::mem::drop(compile);

    input
        .add_scalar(1.0)
        .into_data()
        .assert_approx_eq::<FloatElem>(
            &TestTensor::<1>::from_data([2.0, 3.0], &device).into_data(),
            Tolerance::default(),
        );
    device
        .mode(ProcessMode::CompileAndAutotune)
        .expect("no mode is left open")
        .close()
        .unwrap();
}

/// A decode over a cache after a pass that discarded its launches matches the
/// reference: the arrival counters its device and stream keep were made under
/// the pass, and they must start at zero once launches run.
///
/// A smoke test: it fails on counters left at whatever the memory held only
/// when the autotune elects the routine that merges on the last arrival, and
/// the pool hands the counters memory a freed buffer left set. The guard
/// against that regression is the attention cache's own test in burn-cubecl.
#[test]
#[serial]
fn a_decode_after_a_discarding_pass_matches_the_reference() {
    let device = Device::default();
    if !applies_modes(&device) {
        return;
    }
    let (batch, heads, capacity, head_dim) = (3, 4, 64, 32);
    let lengths: [usize; 3] = [17, 40, 3];
    let depth = 40;
    let operand = |operand_heads: usize, seq: usize| {
        TestTensor::<4>::random(
            [batch, operand_heads, seq, head_dim],
            Distribution::Uniform(-1., 1.),
            &device,
        )
    };
    let (query, key, value) = (
        operand(heads, 1),
        operand(1, capacity),
        operand(1, capacity),
    );
    let cache = || {
        let lengths: Vec<i32> = lengths.iter().map(|&len| len as i32).collect();
        AttentionCache::new(
            TestTensorInt::<1>::from_data(TensorData::new(lengths, [batch]), &device),
            depth,
        )
    };
    let decode = || {
        attention(
            query.clone(),
            key.clone(),
            value.clone(),
            None,
            None,
            Some(cache()),
            AttentionModuleOptions::default(),
        )
    };
    let expected = TestTensor::cat(
        lengths
            .iter()
            .enumerate()
            .map(|(b, &len)| {
                attention_fallback(
                    query.clone().slice(s![b..b + 1]),
                    key.clone().slice(s![b..b + 1, .., 0..len]),
                    value.clone().slice(s![b..b + 1, .., 0..len]),
                    None,
                    None,
                    AttentionModuleOptions::default(),
                )
            })
            .collect(),
        0,
    )
    .into_data();
    // Freed memory of set bits, for the pool to hand out again to the counters.
    core::mem::drop(TestTensorInt::<1>::full([batch * heads], -1, &device).into_data());

    let compile = device.mode(ProcessMode::CompileOnly).unwrap();
    let _discarded = decode();
    compile.close().unwrap();

    // The first call races the routines; the ones after it run the winner alone.
    for _ in 0..3 {
        decode().into_data().assert_approx_eq::<FloatElem>(
            &expected,
            Tolerance::rel_abs(1e-2, 1e-3).set_half_precision_relative(1e-1),
        );
    }
}
