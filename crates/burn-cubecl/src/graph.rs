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
/// Resolve one graph tensor, including pending fusion operations.
pub fn resolve(tensor: Primitive) -> Result<CubeTensor, ExecutionError> {
    let client = tensor.client.clone();
    match tensor.dtype {
        dtype if dtype.is_float() => client.resolve_tensor_float::<CubeBackend>(tensor),
        dtype if dtype.is_bool() => client.resolve_tensor_bool::<CubeBackend>(tensor),
        _ => client.resolve_tensor_int::<CubeBackend>(tensor),
    }
}

#[cfg(not(feature = "fusion"))]
/// Resolve one graph tensor, including pending fusion operations.
pub fn resolve(tensor: Primitive) -> Result<CubeTensor, ExecutionError> {
    Ok(tensor)
}

/// Resolve graph bindings in order. Queue all fusion reads before waiting for
/// the first one so each parameter doesn't require its own worker round trip.
pub fn resolve_bindings(tensors: Vec<Primitive>) -> Result<Vec<CubeTensor>, ExecutionError> {
    #[cfg(feature = "fusion")]
    {
        let reads = tensors
            .into_iter()
            .map(|tensor| {
                let client = tensor.client.clone();
                match tensor.dtype {
                    dtype if dtype.is_float() => {
                        client.resolve_carrying_float::<CubeBackend>(tensor)
                    }
                    dtype if dtype.is_bool() => client.resolve_carrying_bool::<CubeBackend>(tensor),
                    _ => client.resolve_carrying_int::<CubeBackend>(tensor),
                }
            })
            .collect::<Vec<_>>();
        reads
            .into_iter()
            .map(|read| {
                read.join()
                    .map_err(|err| {
                        ExecutionError::with_context(format!(
                            "Failed to resolve graph binding: {err:?}"
                        ))
                    })?
                    .map_err(ExecutionError::from)
            })
            .collect()
    }
    #[cfg(not(feature = "fusion"))]
    Ok(tensors)
}

/// Materialize a graph input or output in independent contiguous storage.
pub fn snapshot(tensor: Primitive) -> Result<Primitive, ExecutionError> {
    Ok(bind(snapshot_resolved(resolve(tensor)?)))
}

/// Copy a resolved binding into independent, row-major graph storage.
pub fn snapshot_resolved(tensor: CubeTensor) -> CubeTensor {
    let shape = tensor.shape();
    if shape.num_elements() == 0 {
        crate::ops::numeric::empty_device_contiguous_dtype(
            tensor.client,
            tensor.device,
            shape,
            tensor.dtype,
        )
    } else {
        copy_contiguous(tensor)
    }
}

/// Give an existing allocation its own tensor id at the fusion boundary.
pub fn bind(copy: CubeTensor) -> Primitive {
    #[cfg(feature = "fusion")]
    let copy = match copy.dtype {
        dtype if dtype.is_float() => Cube::float_from_backend(copy),
        dtype if dtype.is_bool() => Cube::bool_from_backend(copy),
        _ => Cube::int_from_backend(copy),
    };
    copy
}

/// Refresh a fixed-address input, resolving any queued fusion operations first.
///
/// # Safety
///
/// The destination must be a private, unaliased graph snapshot. Its only other users must
/// be ordered on this stream. Both tensors must have matching device, shape and plain dtype.
pub unsafe fn refresh(destination: Primitive, source: Primitive) -> Result<(), ExecutionError> {
    // Safety: resolving the bindings preserves their storage.
    unsafe { refresh_resolved(resolve(destination)?, resolve(source)?) }
}

/// Feed a resolved output back to a fixed graph input.
///
/// # Safety
///
/// Both bindings must satisfy the same ownership and stream requirements as [refresh].
pub unsafe fn refresh_resolved(dest: CubeTensor, src: CubeTensor) -> Result<(), ExecutionError> {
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
        if src.is_contiguous() {
            copy_linear(src, dest);
            return Ok(());
        }
        cubecl::std::tensor::copy_into(
            &dest.client,
            src.binding(),
            dest.clone().binding(),
            dtype_to_storage_type(dest.dtype),
        );
    }
    Ok(())
}

/// Redraw a random input in the same allocation used by the recording.
///
/// # Safety
///
/// The destination is a private float random tensor created for this graph. Its only
/// other users are ordered on the same stream, and its shape and layout are unchanged.
pub unsafe fn resample(
    destination: Primitive,
    distribution: burn_backend::Distribution,
    key: burn_backend::RandomKey,
) -> Result<(), ExecutionError> {
    use crate::kernel::prng::{fill_bernoulli, fill_normal, fill_uniform};
    use burn_backend::Distribution;
    let dest = resolve(destination)?;
    match distribution {
        Distribution::Default => fill_uniform(&dest, 0., 1., key),
        Distribution::Uniform(low, high) => fill_uniform(&dest, low as f32, high as f32, key),
        Distribution::Normal(mean, std) => fill_normal(&dest, mean as f32, std as f32, key),
        Distribution::Bernoulli(prob) => fill_bernoulli(&dest, prob as f32, key),
    }
    Ok(())
}

/// The input and output are contiguous with identical shape and dtype. The elementwise
/// cast with matching storage types moves one adjacent vector per unit.
fn copy_linear(src: CubeTensor, dest: CubeTensor) {
    use crate::{
        kernel::{cast_element, utils::address_type},
        ops::max_vector_size,
    };
    use cubecl::{calculate_cube_count_elemwise, prelude::CubeDim};

    let client = dest.client.clone();
    let width = max_vector_size(&src).min(max_vector_size(&dest));
    let units = src.meta.num_elements() / width;
    let dim = CubeDim::new(&client, units);
    let dtype = dtype_to_storage_type(src.dtype);
    cast_element::launch(
        &client,
        calculate_cube_count_elemwise(&client, units, dim),
        dim,
        address_type!(src, dest),
        width,
        src.into_linear_view(),
        dest.into_linear_view(),
        [dtype; 2],
    );
}

#[cfg(all(feature = "fusion", feature = "capture"))]
/// Operations and handles used to plan a fused training step.
pub type EagerRecording = burn_fusion::Recording<crate::fusion::FusionCubeRuntime>;

#[cfg(all(feature = "fusion", feature = "capture"))]
/// Observes the first fused training step.
pub type EagerGuard = burn_fusion::client::RecordingGuard<crate::fusion::FusionCubeRuntime>;
