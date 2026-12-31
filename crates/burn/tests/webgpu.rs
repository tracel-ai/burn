#![cfg(all(target_arch = "wasm32", feature = "wgpu"))]

use burn::prelude::{Device, Tensor};
use wasm_bindgen_test::{wasm_bindgen_test, wasm_bindgen_test_configure};

wasm_bindgen_test_configure!(run_in_browser);

#[wasm_bindgen_test]
async fn webgpu_broadcast_and_readback() {
    let device = Device::wgpu_options().init_async().await.unwrap();
    let input = Tensor::<2>::from_floats([[1., -2., 3.], [4., 5., -6.]], &device);
    let bias = Tensor::<2>::from_floats([[2., 3., -1.]], &device);

    let output = (input + bias).into_data_async().await.unwrap();
    assert_eq!(output.shape(), &burn::tensor::Shape::new([2, 3]));
    assert_eq!(
        output.try_to_vec::<f32>().unwrap(),
        [3., 1., 2., 6., 8., -7.]
    );
}
