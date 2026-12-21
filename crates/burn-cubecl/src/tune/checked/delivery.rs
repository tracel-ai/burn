//! What a product delivered into a destination leaves there, on a device.

use super::*;
use crate::{
    CubeDevice,
    tune::flagged::{ramp, unwritten_like},
};
use cubecl::{
    ir::{ElemType, FloatKind},
    zspace::{Tiling, metadata::Metadata},
};

/// A buffer tiled the way a matmul's stored output is, whose physical dims are not in logical
/// order.
fn tiled(client: &Client, values: &[f32]) -> TensorHandle {
    let dims = [3, 5, 8, 4, 2, 2, 2];
    let strides = [1280, 256, 32, 8, 4, 2, 1];
    let metadata = Metadata::new(dims, strides)
        .with_tiling(Tiling::from_physical_dims(&[&[0, 5, 2][..], &[1, 4, 3, 6]]).unwrap())
        .unwrap();
    TensorHandle::from_metadata(
        client.create_from_slice(bytemuck::cast_slice(values)),
        metadata,
        ElemType::Float(FloatKind::F32),
    )
}

#[test]
fn delivery_copies_every_byte_of_a_tiled_buffer() {
    let client = CubeDevice::default().client();
    let values = ramp(3 * 5 * 8 * 4 * 2 * 2 * 2, 1.0);
    let product = CheckedOutput {
        client: client.clone(),
        handles: vec![tiled(&client, &values)],
    };
    let destination = unwritten_like(&client, &tiled(&client, &values));
    let destination = TensorHandle::from_metadata(
        destination.handle,
        *product.handles[0].metadata.clone(),
        product.handles[0].dtype,
    );

    product.deliver(&destination);

    let delivered = client
        .read_one(destination.handle)
        .expect("the destination reads back");
    assert_eq!(delivered.to_vec(), bytemuck::cast_slice::<f32, u8>(&values));
}
