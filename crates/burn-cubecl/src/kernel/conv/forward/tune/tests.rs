use super::candidate::Kernel;
use crate::kernel::conv::{ConvKernel, dense_key};
use cubek::convolution::DepthwiseStrategy;
use cubek::std::devices;

#[test]
fn only_a_pointwise_ungrouped_key_is_served_by_the_pointwise_matmul() {
    let hw = devices::h100();
    let mut pointwise = dense_key(1, 64, 1);
    pointwise.padding = vec![(0, 0); 2];
    pointwise.stride = vec![2; 2];
    assert!(Kernel::Im2col1x1.serves(&pointwise, &hw));
    assert!(!Kernel::Im2col1x1.serves(&dense_key(1, 64, 3), &hw));
    pointwise.groups = 2;
    assert!(!Kernel::Im2col1x1.serves(&pointwise, &hw));
}

#[test]
fn a_biased_key_is_refused_by_the_depthwise_kernels() {
    let hw = devices::h100();
    let mut depthwise = dense_key(64, 64, 3);
    let kernel = Kernel::Depthwise(DepthwiseStrategy::Routine);
    assert!(kernel.serves(&depthwise, &hw));
    depthwise.has_bias = true;
    assert!(!kernel.serves(&depthwise, &hw));
}
