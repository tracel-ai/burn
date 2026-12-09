use super::qtensor::*;
use super::*;
use burn_tensor::{Element, TensorData, Tolerance};

#[test]
fn should_support_expm1() {
    let tensor = QTensor::<2>::int8([[-1.0, -0.5, 0.0], [0.5, 1.0, 1.5]]);

    let output = tensor.expm1();
    assert_eq!(output.dtype(), FloatElem::dtype());

    let expected = TensorData::from([[-0.6321, -0.3935, 0.0], [0.6487, 1.7183, 3.4817]]);

    output
        .into_data()
        .assert_approx_eq::<FloatElem>(&expected, Tolerance::absolute(1e-1));
}
