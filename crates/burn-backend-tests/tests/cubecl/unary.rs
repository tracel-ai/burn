use super::*;

#[test]
fn tanh_should_not_have_numerical_bugs_on_macos() {
    fn tanh_one_value(input: f32) -> f32 {
        let tensor = TestTensor::<1>::ones([1], &Default::default()) * input;
        let output = tensor.tanh();
        output.into_data().as_slice().unwrap()[0]
    }

    let ok = tanh_one_value(43.0); // metal tanh gives 1.0 which is the right answer
    let zero = tanh_one_value(44.0); // metal tanh gives zero when within 43.67..44.36
    let nan = tanh_one_value(45.0); // metal tanh gives nan when over 44.36
    let neg = tanh_one_value(-45.0); //  metal works correctly here

    assert!(!ok.is_nan() && ok == 1.0);
    assert!(!zero.is_nan() && zero == 1.0);
    assert!(!nan.is_nan() && nan == 1.0);
    assert!(!neg.is_nan() && neg == -1.0);
}

#[test]
fn cosh_and_sinh_remain_finite_until_f32_overflow() {
    let input = TestTensor::<1>::from_data([89.0_f32, -89.0, 89.4], &Default::default());
    let cosh: Vec<f32> = input.clone().cosh().into_data().try_to_vec().unwrap();
    let sinh: Vec<f32> = input.sinh().into_data().try_to_vec().unwrap();

    for (actual, expected) in
        cosh.iter()
            .zip([89.0_f32.cosh(), (-89.0_f32).cosh(), 89.4_f32.cosh()])
    {
        assert!(actual.is_finite(), "cosh unexpectedly overflowed: {actual}");
        assert!(
            (actual - expected).abs() / expected < 1e-3,
            "cosh {actual} != {expected}"
        );
    }
    for (actual, expected) in
        sinh.iter()
            .zip([89.0_f32.sinh(), (-89.0_f32).sinh(), 89.4_f32.sinh()])
    {
        assert!(actual.is_finite(), "sinh unexpectedly overflowed: {actual}");
        assert!(
            (actual - expected).abs() / expected.abs() < 1e-3,
            "sinh {actual} != {expected}"
        );
    }
}

#[test]
fn sinh_remains_accurate_near_zero() {
    let input = TestTensor::<1>::from_data([1e-8_f32, -1e-8, 1e-3, -1e-3], &Default::default());
    let actual: Vec<f32> = input.sinh().into_data().try_to_vec().unwrap();

    for (actual, expected) in actual.iter().zip([
        1e-8_f32.sinh(),
        (-1e-8_f32).sinh(),
        1e-3_f32.sinh(),
        (-1e-3_f32).sinh(),
    ]) {
        assert!(
            (actual - expected).abs() / expected.abs() < 1e-3,
            "sinh {actual} != {expected}"
        );
    }
}

#[test]
fn sinh_preserves_signed_zero() {
    let input = TestTensor::<1>::from_data([0.0_f32, -0.0], &Default::default());
    let actual: Vec<f32> = input.sinh().into_data().try_to_vec().unwrap();

    assert_eq!(actual[0].to_bits(), 0.0_f32.to_bits());
    assert_eq!(actual[1].to_bits(), (-0.0_f32).to_bits());
}
