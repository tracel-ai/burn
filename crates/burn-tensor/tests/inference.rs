#![cfg(all(feature = "capture", feature = "std"))]

use burn_dispatch::devices::FlexDevice;
use burn_tensor::{Device, FloatDType, GraphValue, Int, Tensor, capture_fn};

#[derive(GraphValue)]
struct Batch<const D: usize> {
    data: Tensor<D>,
    bias: Tensor<D>,
    labels: Tensor<1, Int>,
}

#[derive(GraphValue)]
struct Prediction<T>(T, Tensor<1, Int>);

#[test]
fn replay_binds_each_field_and_retains_the_traced_weights() {
    let device = Device::new(FlexDevice);
    let batch = |values: [[f32; 2]; 1], bias: [[f32; 2]; 1], labels: [i64; 1]| Batch {
        data: Tensor::<2>::from_floats(values, &device),
        bias: Tensor::<2>::from_floats(bias, &device),
        labels: Tensor::from_ints(labels, &device),
    };
    let first = batch([[1., 2.]], [[0., 3.]], [4]);
    let weights = Tensor::<2>::from_floats([[2.], [-1.]], &device);
    let mut graph = capture_fn(&device, first, |x| {
        Prediction((x.data - x.bias).matmul(weights), x.labels)
    })
    .unwrap();
    assert!(!graph.is_hardware());
    let first = graph.output().unwrap();
    let second = graph.replay(batch([[4., 3.]], [[2., 1.]], [9])).unwrap();
    drop(graph);
    assert_eq!(first.0.into_scalar::<f32>(), 3.);
    assert_eq!(first.1.into_scalar::<i64>(), 4);
    assert_eq!(second.0.into_scalar::<f32>(), 2.);
    assert_eq!(second.1.into_scalar::<i64>(), 9);
}

#[test]
fn mismatched_inputs_leave_the_graph_usable() {
    let device = Device::new(FlexDevice);
    let input = Tensor::<1>::ones([2], &device);
    let mut graph = capture_fn(&device, input.clone(), |x| x.sum()).unwrap();
    assert!(graph.replay(Tensor::zeros([3], &device)).is_err());
    assert!(graph.replay(input.clone().cast(FloatDType::F64)).is_err());
    assert_eq!(graph.output().unwrap().into_scalar::<f32>(), 2.);
    assert_eq!(graph.replay(input * 3.).unwrap().into_scalar::<f32>(), 6.);
}

#[test]
fn duplicate_and_view_outputs_can_outlive_a_replay() {
    let device = Device::new(FlexDevice);
    let input = Tensor::<2>::from_floats([[1., 2.]], &device);
    let mut graph = capture_fn(&device, input, |x| (x.clone(), x.clone(), x.transpose())).unwrap();
    let (a, b, c) = graph
        .replay(Tensor::from_floats([[3., 5.]], &device))
        .unwrap();
    assert_eq!(a.dims(), [1, 2]);
    assert_eq!(b.into_data(), a.into_data());
    assert_eq!(c.dims(), [2, 1]);
    assert_eq!(c.into_data().try_to_vec::<f32>().unwrap(), [3., 5.]);
}

#[test]
fn failed_trace_restores_ordinary_execution() {
    let device = Device::new(FlexDevice);
    let input = Tensor::<1>::ones([1], &device);
    let failed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = capture_fn(&device, input.clone(), |x| {
            let _ = x.clone().into_data();
            x
        });
    }));
    assert!(failed.is_err());
    let next = input.clone() + 1.;
    let mut graph = capture_fn(&device, input, |x| x * 3.).unwrap();
    assert_eq!(graph.replay(next).unwrap().into_scalar::<f32>(), 6.);
}
