//! Graph capture/replay integration tests for the closure-based
//! [`capture`](burn_tensor::capture) API.
//!
//! On a backend with hardware graph support (CUDA/HIP) the capture records the
//! closure's launches and every replay is a single dispatch against the
//! original buffers. Wgpu replays a software graph; backends without graph
//! support fall back to re-running the closure. All paths must produce the
//! eager result.
//!
//! Isolated in this test binary because CUDA's global capture mode can restrict
//! API calls from other threads during capture. Tests are additionally
//! `#[serial]` so their capture windows never overlap.

extern crate alloc;

#[cfg(feature = "cube")]
pub type FloatElem = f32;
#[cfg(feature = "cube")]
#[allow(unused)]
pub type IntElem = i32;

#[cfg(feature = "cube")]
#[path = "common/backend.rs"]
mod backend;

#[cfg(feature = "cube")]
mod cube {
    use super::{FloatElem, backend::*};

    use burn_tensor::{Device, Tolerance};
    use serial_test::serial;

    /// Replaying a captured pure closure reproduces the eager result, repeatedly.
    ///
    /// Safety of the `replay` calls: the closure owns a clone of `input` (keeping
    /// every captured buffer alive as long as the graph), and all replays and
    /// output reads happen sequentially on this thread — nothing else touches the
    /// graph's tensors.
    #[test]
    #[serial]
    fn capture_replay_matches_eager() {
        let device = Device::default();
        let input = TestTensor::<2>::from_data([[1.0, 2.0], [3.0, 4.0]], &device);
        let expected = input.clone().mul_scalar(2.0).add_scalar(1.0).into_data();

        let mut graph =
            burn_tensor::capture(&device, || input.clone().mul_scalar(2.0).add_scalar(1.0));

        for _ in 0..3 {
            let out = unsafe { graph.replay() }.clone().into_data();
            out.assert_approx_eq::<FloatElem>(&expected, Tolerance::default());
        }
    }

    /// The output handle is stable across replays on the hardware path: `output()`
    /// returns the same tensor whose buffer each replay overwrites.
    #[test]
    #[serial]
    fn capture_output_is_stable() {
        let device = Device::default();
        let input = TestTensor::<1>::from_data([1.0, 2.0, 3.0, 4.0], &device);
        let expected = input.clone().add_scalar(10.0).into_data();

        let mut graph = burn_tensor::capture(&device, || input.clone().add_scalar(10.0));

        // Safety: see `capture_replay_matches_eager`.
        unsafe { graph.replay() };
        graph
            .output()
            .clone()
            .into_data()
            .assert_approx_eq::<FloatElem>(&expected, Tolerance::default());
    }

    /// A graph's output survives the replay of a graph captured before it on the device. The
    /// earlier graph's temporaries, the products of a chain of matmuls, replay over memory the
    /// device's graphs share; the later graph returns a tensor its closure allocates, which the
    /// capture keeps off that memory, so it reads what its own replay wrote whatever replays
    /// after it.
    #[test]
    #[serial]
    fn an_output_survives_an_earlier_graphs_replay() {
        const SIDE: usize = 1024;
        let device = Device::default();
        // Each entry 1/SIDE, so the matrix squares to itself and the chain keeps it.
        let wide_in = TestTensor::<2>::ones([SIDE, SIDE], &device).div_scalar(SIDE as f32);
        let mut wide = burn_tensor::capture(&device, || {
            let mut product = wide_in.clone();
            for _ in 0..4 {
                product = product.matmul(wide_in.clone());
            }
            product
        });
        let narrow_in = TestTensor::<2>::ones([SIDE, SIDE], &device);
        let mut narrow = burn_tensor::capture(&device, || narrow_in.clone().mul_scalar(3.0));
        assert!(wide.is_hardware(), "{:?}", wide.capture_error());
        assert!(narrow.is_hardware(), "{:?}", narrow.capture_error());

        // Safety: see `capture_replay_matches_eager`.
        let narrow_out = unsafe { narrow.replay() }.clone();
        let wide_out = unsafe { wide.replay() }.clone();
        narrow_out.into_data().assert_approx_eq::<FloatElem>(
            &TestTensor::<2>::full([SIDE, SIDE], 3.0, &device).into_data(),
            Tolerance::default(),
        );
        wide_out.into_data().assert_approx_eq::<FloatElem>(
            &TestTensor::<2>::full([SIDE, SIDE], 1.0 / SIDE as f32, &device).into_data(),
            Tolerance::default(),
        );
    }

    /// A graph's output survives the replay of a graph captured after it on the device, whose
    /// temporaries — the products of a chain of matmuls — take the memory the device's graphs
    /// share: the earlier output was kept off that memory when its own graph recorded.
    #[test]
    #[serial]
    fn an_output_survives_a_later_graphs_replay() {
        const SIDE: usize = 1024;
        let device = Device::default();
        let narrow_in = TestTensor::<2>::ones([SIDE, SIDE], &device);
        let mut narrow = burn_tensor::capture(&device, || narrow_in.clone().mul_scalar(3.0));
        let wide_in = TestTensor::<2>::ones([SIDE, SIDE], &device).div_scalar(SIDE as f32);
        let mut wide = burn_tensor::capture(&device, || {
            let mut product = wide_in.clone();
            for _ in 0..4 {
                product = product.matmul(wide_in.clone());
            }
            product
        });
        assert!(narrow.is_hardware(), "{:?}", narrow.capture_error());
        assert!(wide.is_hardware(), "{:?}", wide.capture_error());

        // Safety: see `capture_replay_matches_eager`.
        let narrow_out = unsafe { narrow.replay() }.clone();
        let wide_out = unsafe { wide.replay() }.clone();
        narrow_out.into_data().assert_approx_eq::<FloatElem>(
            &TestTensor::<2>::full([SIDE, SIDE], 3.0, &device).into_data(),
            Tolerance::default(),
        );
        wide_out.into_data().assert_approx_eq::<FloatElem>(
            &TestTensor::<2>::full([SIDE, SIDE], 1.0 / SIDE as f32, &device).into_data(),
            Tolerance::default(),
        );
    }

    /// Whether another clone of a buffer is still alive depends on the device's timing, so
    /// work that writes in place when run eagerly writes nothing in place while captured.
    #[test]
    #[serial]
    #[cfg(all(
        feature = "fusion",
        any(
            feature = "cuda",
            feature = "rocm",
            feature = "metal",
            feature = "wgpu"
        )
    ))]
    fn nothing_is_written_in_place_while_capturing() {
        use burn_cubecl_fusion::inspect::inplace_alias_count;

        let device = Device::default();
        let work = || {
            let fresh = TestTensor::<2>::ones([64, 64], &device);
            device.flush().unwrap();
            fresh.add_scalar(1.0).mul_scalar(2.0)
        };
        // The first run may tune, and a tuning trial never writes in place.
        let _ = work().into_data();

        let eager = inplace_alias_count();
        let _ = work().into_data();
        assert!(
            inplace_alias_count() > eager,
            "the work writes in place when run eagerly"
        );

        let captured = inplace_alias_count();
        let graph = burn_tensor::capture(&device, work);
        assert!(graph.is_hardware(), "{:?}", graph.capture_error());
        assert_eq!(inplace_alias_count(), captured);
    }

    /// A rejected capture reports the error and returns the output of the eager rerun.
    #[test]
    #[serial]
    fn capture_reports_why_it_falls_back() {
        let device = Device::default();
        let mut runs = 0;
        let graph = burn_tensor::capture(&device, || {
            runs += 1;
            // WGPU rejects the host write during recording. Native graphs that can
            // record the write reject the output whose size differs from the plan.
            TestTensor::<1>::from_data(vec![runs as f32; 1024 * runs].as_slice(), &device)
        });

        assert!(!graph.is_hardware());
        assert!(graph.capture_error().is_some());
        let output = graph.output().try_to_vec_as::<f32>().unwrap();
        drop(graph);
        assert_eq!(output, vec![runs as f32; 1024 * runs]);
    }

    /// Calling `Transaction::execute_async` submits the readback before returning its future, so
    /// later replays overwriting the graph's output buffer do not alter earlier unpolled reads.
    #[test]
    #[serial]
    fn a_transaction_async_read_submits_before_the_next_replay() {
        let device = Device::default();
        let input = std::cell::RefCell::new(TestTensor::<1>::zeros([4], &device));
        let mut graph = burn_tensor::capture(&device, || input.borrow().clone().mul_scalar(2.0));

        let mut reads = Vec::new();
        for value in [1.0f32, 2.0, 3.0, 4.0] {
            input
                .borrow_mut()
                .inplace(|tensor| tensor.mul_scalar(0.0).add_scalar(value));
            // Safety: `input` outlives `graph`, and all refreshes, replays, and read submissions
            // run sequentially on this thread.
            let out = unsafe { graph.replay() }.clone();
            let tx_read = burn_tensor::Transaction::default()
                .register(out)
                .execute_async();
            reads.push((value * 2.0, tx_read));
        }

        for (expected, tx_read) in reads {
            let [tx_data] = burn_tensor::read_sync(tx_read)
                .unwrap()
                .try_into()
                .expect("one registered tensor");
            let expected = TestTensor::<1>::full([4], expected, &device).into_data();
            tx_data.assert_approx_eq::<FloatElem>(&expected, Tolerance::default());
        }
    }
}

#[cfg(all(feature = "cube", feature = "std"))]
#[test]
#[serial_test::serial]
fn inference_refreshes_a_view_and_preserves_earlier_predictions() {
    use burn_tensor::{Device, Tensor, capture_fn};

    let device = Device::default();
    let weight = Tensor::<2>::from_floats([[2., -1.], [3., 4.]], &device);
    let batch = Tensor::<2>::from_floats([[1., 2.], [3., 4.]], &device);
    let mut graph = capture_fn(&device, batch.clone(), |x| x * weight + 1.).unwrap();
    assert!(graph.is_hardware(), "{:?}", graph.capture_error());
    let first = graph.output().unwrap();
    let second = graph.replay(batch.clone().transpose()).unwrap();
    let third = graph.replay(batch * 0.).unwrap();
    drop(graph);
    assert_eq!(
        first.into_data().try_to_vec::<f32>().unwrap(),
        [3., -1., 10., 17.]
    );
    assert_eq!(
        second.into_data().try_to_vec::<f32>().unwrap(),
        [3., -2., 7., 17.]
    );
    assert_eq!(third.into_data().try_to_vec::<f32>().unwrap(), [1.; 4]);
}

#[cfg(all(feature = "cube", feature = "std"))]
#[test]
#[serial_test::serial]
fn training_replays_backward_and_exchanges_state_without_aliasing() {
    use burn_tensor::{Device, Tensor, capture_train_fn};

    let device = Device::default();
    let value = |x: f32| Tensor::<1>::from_floats([x], &device);
    let mut graph = capture_train_fn(&device, (value(2.), value(3.)), value(1.), |(a, b), x| {
        let a = a.autodiff().require_grad();
        let loss = (a.clone() * x).square();
        let grad = a.grad(&loss.backward()).unwrap();
        ((b, a.inner() - grad * 0.125), loss)
    })
    .unwrap();
    assert!(graph.is_hardware(), "{:?}", graph.capture_error());
    let first = graph.state().unwrap();
    let second = graph.replay(value(2.)).unwrap();
    let third = graph.replay(value(1.)).unwrap();
    let (a, b) = graph.state().unwrap();
    drop(graph);
    assert_eq!(first.0.into_scalar::<f32>(), 3.);
    assert_eq!(first.1.into_scalar::<f32>(), 1.5);
    assert_eq!(second.into_scalar::<f32>(), 36.);
    assert_eq!(third.into_scalar::<f32>(), 2.25);
    assert_eq!(a.into_scalar::<f32>(), 0.);
    assert_eq!(b.into_scalar::<f32>(), 1.125);
}

#[cfg(all(feature = "cube", feature = "std"))]
#[test]
#[serial_test::serial]
fn training_preserves_metrics_that_view_the_previous_state() {
    use burn_tensor::{Device, Tensor, capture_train_fn};

    let device = Device::default();
    let state = Tensor::<2>::from_floats([[1., 2.], [3., 4.]], &device);
    let batch = Tensor::<2>::ones([2, 2], &device);
    let mut graph = capture_train_fn(&device, state, batch.clone(), |state, delta| {
        let previous = state.clone().transpose();
        (state + delta, previous)
    })
    .unwrap();
    assert!(graph.is_hardware(), "{:?}", graph.capture_error());
    let first = graph.output().unwrap();
    let second = graph.replay(batch).unwrap();
    assert_eq!(
        first.into_data().try_to_vec::<f32>().unwrap(),
        [1., 3., 2., 4.]
    );
    assert_eq!(
        second.into_data().try_to_vec::<f32>().unwrap(),
        [2., 4., 3., 5.]
    );
}

#[cfg(all(feature = "cube", feature = "std", feature = "fusion"))]
#[test]
#[serial_test::serial]
fn eager_training_gives_repeated_inputs_independent_state_slots() {
    use burn_tensor::{Device, Tensor, capture_train_fn};

    let device = Device::default();
    let value = |x: f32| Tensor::<1>::from_floats([x], &device);
    let shared = value(2.);
    let mut calls = 0;
    let mut graph = capture_train_fn(
        &device,
        (shared.clone(), shared.clone()),
        shared.clone(),
        |(a, b), x| {
            calls += 1;
            assert_eq!(a.device(), device);
            let next = a + x.inner();
            ((next.clone(), b * 3.), next)
        },
    )
    .unwrap();
    assert!(graph.is_hardware(), "{:?}", graph.capture_error());
    let first = graph.output().unwrap();
    graph.advance(value(5.)).unwrap();
    graph.advance(value(-1.)).unwrap();
    let (a, b) = graph.state().unwrap();
    assert_eq!(calls, 1);
    assert_eq!(shared.into_scalar::<f32>(), 2.);
    assert_eq!(first.into_scalar::<f32>(), 4.);
    assert_eq!(a.into_scalar::<f32>(), 8.);
    assert_eq!(b.into_scalar::<f32>(), 54.);
}

#[cfg(all(feature = "cube", feature = "std", feature = "fusion"))]
#[test]
#[serial_test::serial]
fn eager_training_retains_a_constant_metric_and_reads_strided_state() {
    use burn_tensor::{Device, Tensor, capture_train_fn};

    let device = Device::default();
    let state = Tensor::<2>::from_floats([[1., 2.], [3., 4.]], &device).transpose();
    let metric = Tensor::<1>::from_floats([7.], &device);
    let batch = Tensor::<2>::ones([2, 2], &device);
    let mut graph = capture_train_fn(&device, state, batch.clone(), |s, x| {
        (s + x.inner(), metric)
    })
    .unwrap();
    assert!(graph.is_hardware(), "{:?}", graph.capture_error());
    assert_eq!(graph.replay(batch).unwrap().into_scalar::<f32>(), 7.);
    assert_eq!(
        graph
            .state()
            .unwrap()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap(),
        [3., 5., 4., 6.]
    );
}

#[cfg(all(feature = "cube", feature = "std"))]
#[test]
#[serial_test::serial]
fn training_feeds_back_a_transpose_even_when_the_storage_is_unchanged() {
    use burn_tensor::{Device, Tensor, capture_train_fn};

    let device = Device::default();
    let state = Tensor::<2>::from_floats([[1., 2.], [3., 4.]], &device);
    let batch = Tensor::<1>::ones([1], &device);
    let mut graph = capture_train_fn(&device, state, batch.clone(), |s, x| {
        (s.transpose(), x.inner())
    })
    .unwrap();
    assert!(graph.is_hardware(), "{:?}", graph.capture_error());
    graph.advance(batch.clone()).unwrap();
    let second = graph.state().unwrap();
    graph.advance(batch).unwrap();
    assert_eq!(
        second.into_data().try_to_vec::<f32>().unwrap(),
        [1., 2., 3., 4.]
    );
    assert_eq!(
        graph
            .state()
            .unwrap()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap(),
        [1., 3., 2., 4.]
    );
}
