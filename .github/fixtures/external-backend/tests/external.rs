use burn::{
    backend::{
        Backend, Dispatch, External, backend_extension, ops::FloatTensorOps, tensor::FloatTensor,
    },
    tensor::{Device, Tensor},
};

#[backend_extension(External)]
trait Square: Backend {
    fn square(input: FloatTensor<Self>) -> FloatTensor<Self>;
}

impl Square for External {
    fn square(input: FloatTensor<Self>) -> FloatTensor<Self> {
        Self::float_mul(input.clone(), input)
    }
}

#[test]
fn dispatches_to_external_flex() {
    let device = Device::external(Default::default());
    let input = Tensor::<1>::from_floats([1.0, 2.0], &device) + 1.0;
    let output = Tensor::<1>::from_dispatch(Dispatch::square(input.into_dispatch()));
    assert_eq!(output.try_into_vec_as::<f32>().unwrap(), [4.0, 9.0]);
}

#[test]
fn missing_patch_points_to_the_workspace_manifest() {
    // A fresh Cargo invocation uses the fixture manifest without the command-line patch.
    let output = std::process::Command::new(env!("CARGO"))
        .args(["check", "--offline", "--tests", "--color=never"])
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success(), "unpatched consumer compiled");
    assert!(
        stderr.contains(
            "Add your backend provider's `burn-external` patch to the workspace-root Cargo.toml"
        ),
        "{stderr}"
    );
}
