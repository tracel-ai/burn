#![cfg(all(feature = "capture", feature = "std", feature = "flex"))]

use burn::{
    nn::{Initializer, LinearConfig},
    tensor::{CapturedFn, Device, GraphValue, Tensor, capture_fn},
};

#[derive(GraphValue)]
struct Batch {
    features: Tensor<2>,
}

#[test]
fn captured_linear_remains_usable_after_the_model_is_dropped() {
    let device = Device::flex();
    let mut graph: CapturedFn<Batch, Tensor<2>> = {
        let model = LinearConfig::new(2, 1)
            .with_initializer(Initializer::Ones)
            .init(&device);
        let first = Batch {
            features: Tensor::zeros([1, 2], &device),
        };
        capture_fn(&device, first, |batch| model.forward(batch.features)).unwrap()
    };
    let next = Batch {
        features: Tensor::from_floats([[2., 3.]], &device),
    };
    assert_eq!(graph.replay(next).unwrap().into_scalar::<f32>(), 6.);
}
