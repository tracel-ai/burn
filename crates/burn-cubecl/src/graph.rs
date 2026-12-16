//! Input and output copies ordered with the graph's launches.

#[cfg(feature = "fusion")]
use crate::CubeBackend;
use crate::{
    Cube,
    kernel::{copy_contiguous, untile},
    tensor::CubeTensor,
};
use burn_backend::{
    ExecutionError, TensorMetadata, cubecl::dtype_to_storage_type, tensor::FloatTensor,
};

// Float, integer and boolean primitives have the same representation on Cube.
type Primitive = FloatTensor<Cube>;

#[cfg(feature = "fusion")]
fn resolve(tensor: Primitive) -> Result<CubeTensor, ExecutionError> {
    let client = tensor.client.clone();
    match tensor.dtype {
        dtype if dtype.is_float() => client.resolve_tensor_float::<CubeBackend>(tensor),
        dtype if dtype.is_bool() => client.resolve_tensor_bool::<CubeBackend>(tensor),
        _ => client.resolve_tensor_int::<CubeBackend>(tensor),
    }
}

#[cfg(not(feature = "fusion"))]
fn resolve(tensor: Primitive) -> Result<CubeTensor, ExecutionError> {
    Ok(tensor)
}

/// Materialize a graph input or output in independent contiguous storage.
pub fn snapshot(tensor: Primitive) -> Result<Primitive, ExecutionError> {
    let tensor = resolve(tensor)?;
    let shape = tensor.shape();
    let copy = if shape.num_elements() == 0 {
        crate::ops::numeric::empty_device_contiguous_dtype(
            tensor.client,
            tensor.device,
            shape,
            tensor.dtype,
        )
    } else {
        copy_contiguous(tensor)
    };
    #[cfg(feature = "fusion")]
    let copy = match copy.dtype {
        dtype if dtype.is_float() => Cube::float_from_backend(copy),
        dtype if dtype.is_bool() => Cube::bool_from_backend(copy),
        _ => Cube::int_from_backend(copy),
    };
    Ok(copy)
}

/// Refresh a fixed-address input, resolving any queued fusion operations first.
///
/// # Safety
///
/// The destination must be a private, unaliased graph snapshot. Its only other users must
/// be ordered on this stream. Both tensors must have matching device, shape and plain dtype.
pub unsafe fn refresh(destination: Primitive, source: Primitive) -> Result<(), ExecutionError> {
    let dest = resolve(destination)?;
    let src = resolve(source)?;
    if src.device != dest.device
        || src.shape() != dest.shape()
        || src.dtype != dest.dtype
        || !dest.is_contiguous()
        || dest.meta.is_tiled()
        || dest.qparams.is_some()
    {
        return Err(ExecutionError::with_context(
            "Incompatible graph input storage",
        ));
    }
    if dest.shape().num_elements() != 0 {
        let src = untile(src);
        cubecl::std::tensor::copy_into(
            &dest.client,
            src.binding(),
            dest.clone().binding(),
            dtype_to_storage_type(dest.dtype),
        );
    }
    Ok(())
}
