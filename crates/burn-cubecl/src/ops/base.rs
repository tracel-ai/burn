use crate::{
    CubeBackend, CubeDevice, kernel, ops::numeric::empty_device_dtype, tensor::CubeTensor,
};
use burn_backend::cubecl::dtype_to_storage_type;
use burn_backend::ops::ReadFuture;
use burn_backend::{
    DType, Shape, TensorData,
    quantization::{BlockExtent, BlockSize, QuantStore, level_shape, params_shape},
};
use burn_backend::{TensorMetadata, ops::QTensorOps, ops::unfold::calculate_unfold_shape};
use burn_std::quantization::inner_level;
use burn_std::{
    Metadata, QuantValue, ReshapeAnalysis, reshape_analysis,
    tensor::{ReshapeAction, contiguous_strides, reshape_action},
};
use cubecl::tensor_vector_size_parallel;
use cubecl::{ir::VectorSize, server::CopyDescriptor};

pub(crate) fn from_data(data: TensorData, device: &CubeDevice) -> CubeTensor {
    // `TensorData` may contain lazily materialized device-backed bytes produced
    // by `into_data()`. These unnecessary round-trips should be avoided, but
    // materializing before re-uploading avoids recursive runtime submission.
    if data.bytes().property() == burn_std::AllocationProperty::Device {
        let _ = data.bytes().read(burn_std::Reader::new());
    }

    let (bytes, shape, dtype) = data.into_parts();
    let client = device.client();
    let alloc = client.create_tensor(bytes, shape.clone(), dtype.size());
    CubeTensor::new(
        client,
        alloc.memory,
        Metadata::new(shape, alloc.strides),
        device.clone(),
        dtype,
    )
}

pub(crate) fn into_data(tensor: CubeTensor) -> impl ReadFuture<TensorData> {
    let tensor = kernel::into_contiguous_aligned(tensor);

    let elem_size = tensor.elem_size();
    let dtype = tensor.dtype;
    let shape = tensor.meta.shape().clone();
    let strides = tensor.meta.strides().clone();
    // Under an async runtime (e.g. a remote server), a lazy read defers the device→host
    // copy to first access, where a blocking read would run on — and starve — an executor
    // worker. Read eagerly there so the copy happens inside this awaited future. On a
    // sync/threaded runtime the lazy read keeps the streaming optimization; it holds the
    // handle until its bytes are read, so no in-place kernel writes the buffer first.
    let read = match burn_std::runtime_kind() {
        burn_std::RuntimeKind::Async => {
            let binding =
                CopyDescriptor::new(tensor.handle.binding(), shape.clone(), strides, elem_size);
            Read::Eager(tensor.client.read_one_tensor_async(binding))
        }
        _ => {
            let source =
                CopyDescriptor::new(tensor.handle.clone(), shape.clone(), strides, elem_size);
            Read::Lazy(tensor.client.read_lazy_async(source))
        }
    };

    async move {
        let bytes = match read {
            Read::Eager(read) => read.await,
            Read::Lazy(read) => read.await,
        };
        let bytes = bytes.map_err(crate::backend::server_err)?;
        Ok(TensorData::from_bytes(bytes, shape, dtype))
    }
}

/// Either kind of read, started at the call and awaited later, without boxing it.
enum Read<E, L> {
    Eager(E),
    Lazy(L),
}

/// Read data from a `CubeTensor` synchronously
#[allow(unused, reason = "useful for debugging kernels")]
pub fn into_data_sync(tensor: CubeTensor) -> TensorData {
    burn_std::future::block_on(into_data(tensor)).unwrap()
}

pub(crate) fn to_device(tensor: CubeTensor, device: &CubeDevice) -> CubeTensor {
    if &tensor.device == device {
        return tensor;
    }

    if tensor.device.runtime() != device.runtime() {
        return to_device_across_runtimes(tensor, device);
    }

    // A quantized tensor moves as its whole allocation, which needs no contiguous staging.
    let mut tensor = match tensor.qparams {
        Some(_) => tensor,
        None => kernel::into_contiguous_aligned(tensor),
    };
    let client = device.client();
    tensor.to_client(client, device.clone())
}

/// Move a tensor to a device belonging to a *different* cubecl runtime.
///
/// The peer transfer [`CubeTensor::to_client`] uses is runtime-internal — it bottoms out in
/// `ComputeServer::send`/`recv`, where each server addresses memory its own runtime owns — so it
/// cannot carry a tensor from, say, the CPU runtime to ROCm. Those bytes have to land on the host
/// in between.
///
/// The copy is of the tensor's whole allocation rather than of its logical elements, so a
/// non-contiguous tensor arrives with the strides it left with instead of being materialized
/// contiguous on the way.
///
/// A quantized tensor travels instead by the layout `q_into_data` writes and `q_from_data` reads
/// back, which carries its scales along with its values whatever each runtime's packing.
fn to_device_across_runtimes(tensor: CubeTensor, device: &CubeDevice) -> CubeTensor {
    if tensor.qparams.is_some() {
        let from = tensor.device.clone();
        let data = burn_std::future::block_on(CubeBackend::q_into_data(tensor))
            .unwrap_or_else(|err| transfer_failed(&from, device, err));
        return CubeBackend::q_from_data(data, device);
    }

    let bytes = tensor
        .client
        .read_one(tensor.handle.clone())
        .unwrap_or_else(|err| transfer_failed(&tensor.device, device, err));

    let client = device.client();
    let handle = client.create(bytes);

    CubeTensor {
        client,
        handle,
        meta: tensor.meta,
        device: device.clone(),
        dtype: tensor.dtype,
        qparams: tensor.qparams,
    }
}

fn transfer_failed(from: &CubeDevice, to: &CubeDevice, err: impl core::fmt::Display) -> ! {
    panic!("Failed to read a tensor off {from:?} on the way to {to:?}: {err}")
}

pub(crate) fn empty(shape: Shape, device: &CubeDevice, dtype: DType) -> CubeTensor {
    let client = device.client();
    let alloc = client.empty_tensor(shape.clone(), dtype.size());

    CubeTensor::new(
        client,
        alloc.memory,
        Metadata::new(shape, alloc.strides),
        device.clone(),
        dtype,
    )
}

pub(crate) fn swap_dims(tensor: CubeTensor, dim1: usize, dim2: usize) -> CubeTensor {
    let mut tensor = tensor.untile_quantized();
    tensor.meta.swap(dim1, dim2);

    if let DType::QFloat(scheme) = &mut tensor.dtype
        && inner_level(scheme).size != BlockSize::TENSOR
    {
        let rank = tensor.meta.num_dims();
        scheme.swap_block_dims(rank, dim1, dim2);

        let qparams = tensor.qparams.as_mut().unwrap();
        qparams.scales.metadata.swap(dim1, dim2);
        // A coarser grid lies on the tensor's axes as the finest one does; one scale for the whole
        // tensor is a single cell, which no axis reaches.
        let coarser = qparams.coarser.as_mut();
        if let Some(grid) = coarser.filter(|coarser| coarser.metadata.num_dims() == rank) {
            grid.metadata.swap(dim1, dim2);
        }
    }

    if let DType::QFloat(scheme) = &mut tensor.dtype
        && let QuantStore::PackedU32(packed_dim) | QuantStore::PackedNative(packed_dim) =
            &mut scheme.store
    {
        let rank = tensor.meta.num_dims();

        if *packed_dim == rank - dim1 - 1 {
            *packed_dim = rank - dim2 - 1;
        } else if *packed_dim == rank - dim2 - 1 {
            *packed_dim = rank - dim1 - 1;
        }
    }

    tensor
}

/// Permute a tensor's dimensions
pub fn permute(tensor: CubeTensor, axes: &[usize]) -> CubeTensor {
    let mut tensor = tensor.untile_quantized();
    tensor.meta.permute(axes).unwrap();

    if let DType::QFloat(scheme) = &mut tensor.dtype
        && inner_level(scheme).size != BlockSize::TENSOR
    {
        scheme.permute_block_dims(axes);

        let qparams = tensor.qparams.as_mut().unwrap();
        qparams.scales.metadata.permute(axes).unwrap();
        // A coarser grid lies on the tensor's axes as the finest one does; one scale for the whole
        // tensor is a single cell, which no axis reaches.
        let coarser = qparams.coarser.as_mut();
        if let Some(grid) = coarser.filter(|coarser| coarser.metadata.num_dims() == axes.len()) {
            grid.metadata.permute(axes).unwrap();
        }
    }

    if let DType::QFloat(scheme) = &mut tensor.dtype
        && let QuantStore::PackedU32(packed_dim) | QuantStore::PackedNative(packed_dim) =
            &mut scheme.store
    {
        let rank = tensor.meta.num_dims();
        let new_pos = axes
            .iter()
            .position(|axis| *axis == rank - *packed_dim - 1)
            .unwrap_or(0);
        *packed_dim = rank - new_pos - 1;
    }

    tensor
}

/// Permute a tensor's dimensions from NCHW to NHWC, or the N-dimensional equivalent
pub fn permute_nchw_to_nhwc(tensor: CubeTensor) -> CubeTensor {
    let rank = tensor.meta.num_dims();
    let c_dim = 1;

    let mut dims = vec![0];
    dims.extend(2..rank);
    dims.push(c_dim);

    permute(tensor, &dims)
}

/// Permute a shape's dimensions from NCHW to NHWC, or the N-dimensional equivalent
pub fn permute_nchw_to_nhwc_shape(shape: Shape) -> Shape {
    let rank = shape.num_dims();
    let c_dim = 1;

    let mut dims = vec![0];
    dims.extend(2..rank);
    dims.push(c_dim);

    shape.permuted(&dims).expect("Shape permute should succeed")
}

/// Permute a tensor's dimensions from NHWC to NCHW, or the N-dimensional equivalent
pub fn permute_nhwc_to_nchw(tensor: CubeTensor) -> CubeTensor {
    let rank = tensor.meta.num_dims();
    let c_dim = rank - 1;

    let mut dims = vec![0];
    dims.push(c_dim);
    dims.extend(1..c_dim);

    permute(tensor, &dims)
}

/// Permute a shape's dimensions from NHWC to NCHW, or the N-dimensional equivalent
pub fn permute_nhwc_to_nchw_shape(shape: Shape) -> Shape {
    let rank = shape.num_dims();
    let c_dim = rank - 1;

    let mut dims = vec![0];
    dims.push(c_dim);
    dims.extend(1..c_dim);

    shape.permuted(&dims).expect("Shape permute should succeed")
}

pub(crate) fn expand(tensor: CubeTensor, target_shape: Shape) -> CubeTensor {
    let mut tensor = tensor.untile_quantized();
    let shape = tensor.shape();

    // Extra check to ensure block scales must be properly handled once they're added
    if tensor.qparams.is_some() && inner_level(&tensor.scheme()).size != BlockSize::TENSOR {
        todo!()
    }

    // New leading dims, then every dim of one the target widens, are broadcast: stride 0. Each
    // goes in and out through the metadata, which keeps a storage-tiled tensor's tiles.
    let dim_diff = target_shape.num_dims().saturating_sub(shape.num_dims());
    for dim in (0..dim_diff).rev() {
        tensor.meta.insert(0, target_shape[dim], 0);
    }
    for (dim, &target) in target_shape.iter().enumerate().skip(dim_diff) {
        let tensor_dim = shape[dim - dim_diff];
        if tensor_dim == target {
            continue;
        }
        assert_eq!(
            tensor_dim, 1,
            "Dimension mismatch: cannot broadcast dimension {tensor_dim} of tensor to target shape"
        );
        tensor.meta.remove(dim);
        tensor.meta.insert(dim, target, 0);
    }

    tensor
}

/// Reshape a jit tensor to a new shape
pub fn reshape(mut tensor: CubeTensor, shape: Shape) -> CubeTensor {
    // A storage-tiled tensor keeps its tiles when only dims of one come or go: they are removed
    // and inserted through the metadata. Any other reshape reads it as rows.
    if tensor.meta.is_tiled() && tensor.qparams.is_none() {
        let logical = tensor.shape();
        let wide = |shape: &Shape| -> Vec<usize> {
            shape
                .iter()
                .copied()
                .filter(|&extent| extent != 1)
                .collect()
        };
        if wide(&logical) == wide(&shape) {
            for dim in (0..logical.num_dims())
                .rev()
                .filter(|&dim| logical[dim] == 1)
            {
                tensor.meta.remove(dim);
            }
            for dim in (0..shape.num_dims()).filter(|&dim| shape[dim] == 1) {
                tensor.meta.insert(dim, 1, 1);
            }
            return tensor;
        }
    }
    let mut tensor = crate::kernel::untile(tensor);
    let analysis = reshape_action(tensor.meta.shape(), tensor.meta.strides(), &shape);

    match analysis {
        ReshapeAction::UpdateStrides { strides } => {
            *tensor.meta = Metadata::new(shape, strides);
            return tensor;
        }
        ReshapeAction::NoChange => return tensor,
        ReshapeAction::Recompute => (),
    }

    let out = empty_device_dtype(
        tensor.client.clone(),
        tensor.device.clone(),
        shape,
        tensor.dtype,
    );

    cubecl::std::tensor::copy_into(
        &out.client,
        tensor.binding(),
        out.clone().binding(),
        dtype_to_storage_type(out.dtype),
    );

    out
}

// Flattening or splitting whole rows preserves the padding between them. Each buffer
// (packed values and each scale grid) can have a different pitch.
fn reshape_rows(meta: &Metadata, target: &Shape) -> ReshapeAction {
    let shape = meta.shape();
    let strides = meta.strides();
    if shape.len() >= 2
        && shape.last() == target.last()
        && cubecl::zspace::striding::has_pitched_row_major_strides(shape, strides)
    {
        let mut physical = target.clone();
        *physical.last_mut().unwrap() = strides[shape.len() - 2];
        return ReshapeAction::UpdateStrides {
            strides: contiguous_strides(&physical),
        };
    }
    reshape_action(shape, strides, target)
}

/// Reshape a jit tensor to a new shape
pub fn q_reshape(tensor: CubeTensor, shape: Shape) -> CubeTensor {
    let mut tensor = crate::kernel::untile(tensor);
    let scheme = tensor.scheme();
    let curr_shape = tensor.meta.shape();

    let shape_values = match scheme.store {
        QuantStore::Native => shape.clone(),
        QuantStore::PackedNative(packed_dim) | QuantStore::PackedU32(packed_dim) => {
            let rank = shape.num_dims();
            let mut shape = shape.clone();
            let packed_d = rank - packed_dim - 1;
            let num_quants = scheme.num_quants();

            if !shape[packed_d].is_multiple_of(num_quants) {
                unimplemented!(
                    "Cannot reshape packed tensor: inner dimension {} is not aligned with packing factor {num_quants}",
                    shape[packed_d]
                );
            }

            shape[packed_d] = shape[packed_d].div_ceil(num_quants);
            shape
        }
    };

    let (values, scales) = tensor.quantized_handles().unwrap();
    let size = inner_level(&scheme).size;
    // Blocks that reach past one value along the last axis alone.
    let lined = size == BlockSize::with_rest(&size.extents[..1], BlockExtent::VALUE);
    let shape_last = *shape.last().unwrap();
    // A coarser grid whose blocks reach along the last axis alone follows its rows, as the finest
    // grid of such blocks does; any other reshape of it would mix the scales of several blocks.
    let coarser_level = (scheme.levels().nth(1)).filter(|level| level.size != BlockSize::TENSOR);
    let coarser_grid = coarser_level.map(|level| level_shape(&shape, &level));
    if let Some(level) = coarser_level {
        let lined =
            level.size == BlockSize::with_rest(&level.size.extents[..1], BlockExtent::VALUE);
        if !lined || curr_shape.last() != Some(&shape_last) {
            unimplemented!(
                "Cannot reshape a tensor under coarser scales per {:?} from {curr_shape:?} to {shape:?}",
                level.size
            );
        }
    }
    // Blocks in which a reshape that moves their axes would mix values of several scales.
    let moves_blocks = match size.extents[0] {
        _ if size == BlockSize::TENSOR => false,
        BlockExtent::WholeAxis => !lined || curr_shape.last() != Some(&shape_last),
        BlockExtent::Values(_) => !lined,
    };
    let analysis_values = reshape_analysis(
        values.meta.shape(),
        Some(values.meta.strides()),
        &shape_values,
    );
    let action_values =
        analysis_values.action(values.meta.shape(), values.meta.strides(), &shape_values);

    let n_new_dims = shape.num_dims().saturating_sub(curr_shape.num_dims());
    let is_unsqueeze = n_new_dims > 0 && shape[n_new_dims..] == **curr_shape;

    // Check valid reshapes
    if let ReshapeAction::UpdateStrides { .. } = &action_values {
        match analysis_values {
            ReshapeAnalysis::IsContiguous => {
                if moves_blocks && !is_unsqueeze {
                    // General reshape (e.g. [32, 4] -> [16, 8]): only valid if
                    // reshaped dimension is aligned with the block boundaries.
                    unimplemented!("Reshape of ND block-quantized tensor is not yet supported.");
                }
            }
            ReshapeAnalysis::Broadcasted => {} // only preprends unit dims
            ReshapeAnalysis::Split => {
                if moves_blocks {
                    // Split reshape (e.g. [32, 4] -> [32, 2, 2]): only valid if
                    // reshaped dimension is aligned with the block boundaries.
                    unimplemented!(
                        "Split reshape of ND block-quantized tensor is not yet supported."
                    );
                }
            }
            other => unreachable!("Reshape analysis {other:?} should not update strides."),
        }
    }

    // The per-tensor scale is a scalar in its own region, so only the block grid moves.
    let shape_scales = match size.extents[0] {
        _ if size == BlockSize::TENSOR => scales.meta.shape().clone(), // always [1], invariant under reshape
        BlockExtent::Values(values) if lined && shape_last < values.get() as usize => {
            // If the new last dimension is smaller than the block size,
            // it means a single block now spans across multiple rows.
            if scales.meta.shape().num_elements() > 1 {
                unimplemented!("Reshape would split a block across multiple rows.");
            }
            // A lone block is still fine as a single row (e.g. an unsqueeze), but spread over
            // several rows the per-row block index points past the one scale.
            if shape.num_elements() > shape_last {
                unimplemented!(
                    "Cannot reshape block-quantized tensor to {shape:?}: not a whole number of blocks of {values}"
                );
            }
            scales.meta.shape().clone()
        }
        _ => {
            // ND blocks: derive scales shape from the new tensor shape
            params_shape(&shape, &scheme)
        }
    };

    let (action_values, action_scales) = if lined && curr_shape.last() == shape.last() {
        (
            reshape_rows(&values.meta, &shape_values),
            reshape_rows(&scales.meta, &shape_scales),
        )
    } else {
        (
            action_values,
            reshape_action(scales.meta.shape(), scales.meta.strides(), &shape_scales),
        )
    };

    match (action_values, action_scales) {
        (
            ReshapeAction::UpdateStrides { strides },
            ReshapeAction::UpdateStrides {
                strides: scales_strides,
            },
        ) => {
            let qparams = tensor.qparams.as_mut().unwrap();

            *tensor.meta = Metadata::new(shape, strides);
            qparams.scales.metadata = Metadata::new(shape_scales, scales_strides);
        }
        (ReshapeAction::UpdateStrides { strides }, ReshapeAction::NoChange) => {
            *tensor.meta = Metadata::new(shape, strides);
        }
        (
            ReshapeAction::NoChange,
            ReshapeAction::UpdateStrides {
                strides: scales_strides,
            },
        ) => {
            let qparams = tensor.qparams.as_mut().unwrap();

            qparams.scales.metadata = Metadata::new(shape_scales, scales_strides);
        }
        // Any action to recompute
        (ReshapeAction::Recompute, _) | (_, ReshapeAction::Recompute) => {
            // Rewriting the buffer would have to repack values that share a
            // storage element; a metadata-only reshape leaves the packing alone.
            if !is_unsqueeze
                && matches!(
                    scheme.value,
                    QuantValue::Q4S | QuantValue::Q4F | QuantValue::Q2S | QuantValue::Q2F
                )
            {
                todo!(
                    "Reshape with sub-byte values is not supported when the buffer must be recomputed"
                )
            }

            if size != BlockSize::TENSOR && shape_scales.num_elements() > 1 {
                // Original block boundaries no longer align with the layout, would have to be recomputed
                unimplemented!(
                    "Cannot reshape a block-quantized tensor when the reshape requires recomputing the buffer."
                );
            }

            tensor = kernel::into_contiguous(tensor);
            *tensor.meta = Metadata::new(shape, contiguous_strides(&shape_values));

            let qparams = tensor.qparams.as_mut().unwrap();

            let strides = contiguous_strides(&shape_scales);
            qparams.scales.metadata = Metadata::new(shape_scales, strides);
        }
        (ReshapeAction::NoChange, ReshapeAction::NoChange) => {}
    }

    if let Some(grid) = coarser_grid {
        let coarser = (tensor
            .qparams
            .as_mut()
            .and_then(|qparams| qparams.coarser.as_mut()))
        .expect("a two-level tensor holds its coarser scales");
        match reshape_rows(&coarser.metadata, &grid) {
            ReshapeAction::UpdateStrides { strides } => {
                coarser.metadata = Metadata::new(grid, strides)
            }
            ReshapeAction::NoChange => {}
            ReshapeAction::Recompute => unimplemented!(
                "Cannot reshape coarser scales laid as {:?} to {grid:?}",
                coarser.metadata
            ),
        }
    }

    tensor
}

pub(crate) fn max_vector_size(tensor: &CubeTensor) -> VectorSize {
    tensor_vector_size_parallel(
        tensor.client.io_optimized_vector_sizes(tensor.dtype.size()),
        tensor.meta.shape(),
        tensor.meta.strides(),
        tensor.meta.num_dims() - 1,
    )
}

pub(crate) fn max_vector_size_many(tensors: &[&CubeTensor], axis: usize) -> VectorSize {
    let vec = tensors
        .iter()
        .map(|tensor| {
            tensor_vector_size_parallel(
                tensor.client.io_optimized_vector_sizes(tensor.dtype.size()),
                tensor.meta.shape(),
                tensor.meta.strides(),
                axis,
            )
        })
        .min();

    vec.unwrap_or(0)
}

/// Unfold windows along a dimension.
///
/// Returns a view of the tensor with all complete windows of size `size` in dimension `dim`;
/// where windows are advanced by `step` at each index.
///
/// The number of windows is `0` when `shape[dim] < size`, and otherwise
/// `(shape[dim] - size) / step + 1`.
///
/// The new view will have the unfolded dimension replaced by two dimensions;
/// one in the position of the original dimension, with size equal to the number of windows,
/// and one appended to the right-most position, with size equal to `size`.
///
/// # Arguments
///
/// * `tensor` - The input tensor to unfold; of shape ``[pre=..., dim shape, post=...]``
/// * `dim` - the dimension to unfold.
/// * `size` - the size of each unfolded window.
/// * `step` - the step between each window.
///
/// # Returns
///
/// A tensor view with the shape ``[pre=..., windows, post=..., size]``.
pub fn unfold(tensor: CubeTensor, dim: usize, size: usize, step: usize) -> CubeTensor {
    let tensor = crate::kernel::untile(tensor);
    let shape = calculate_unfold_shape(tensor.shape(), dim, size, step);

    let d_stride = tensor.meta.strides()[dim];
    let mut strides = tensor.meta.strides.clone();
    strides[dim] = step * d_stride;
    strides.push(d_stride);

    CubeTensor {
        meta: Box::new(Metadata::new(shape, strides)),
        client: tensor.client.clone(),
        handle: tensor.handle.clone(),
        device: tensor.device.clone(),
        dtype: tensor.dtype,
        qparams: tensor.qparams.clone(),
    }
}

// Each needs two devices of one runtime on the machine, so they are ignored by default:
// `cargo test -p burn-cubecl --features <runtime> same_runtime_tests -- --ignored`.
#[cfg(all(test, any(feature = "wgpu", feature = "cuda")))]
mod same_runtime_tests {
    use super::*;
    use burn_backend::{
        Tolerance,
        quantization::{BlockScale, QuantScheme, QuantValue, ScaleDtype},
    };
    use burn_std::{FloatDType, TensorData};

    /// wgpu has no peer transport, so a move between two of its adapters must go through the
    /// host; reaching for send and recv instead leaves the destination never written. A quantized
    /// tensor must keep its scales, which live past the region its handle bounds.
    #[cfg(feature = "wgpu")]
    #[test]
    #[ignore = "needs two discrete wgpu adapters"]
    fn moves_between_two_wgpu_adapters() {
        use cubecl::wgpu::{WgpuDevice, WgpuDeviceKind};

        let first = CubeDevice::Wgpu(WgpuDevice::new(WgpuDeviceKind::DiscreteGpu(0)));
        let second = CubeDevice::Wgpu(WgpuDevice::new(WgpuDeviceKind::DiscreteGpu(1)));
        moves_both_ways(&first, &second);
        moves_quantized_both_ways(&first, &second);
    }

    /// Float data and a quantized tensor's scales survive a move between two CUDA devices. The
    /// scales live past the region the handle bounds, so a copy sized from the tensor's shape
    /// would leave them behind.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "needs two CUDA devices"]
    fn moves_between_two_cuda_devices() {
        use cubecl::cuda::CudaDevice;

        let first = CubeDevice::Cuda(CudaDevice { index: 0 });
        let second = CubeDevice::Cuda(CudaDevice { index: 1 });
        moves_both_ways(&first, &second);
        moves_quantized_both_ways(&first, &second);
    }

    fn moves_both_ways(first: &CubeDevice, second: &CubeDevice) {
        for (from, to) in [(first, second), (second, first)] {
            let data = TensorData::from([[1.0f32, 2.0, 3.0], [4.0, 5.0, 6.0]]);
            let moved = to_device(from_data(data.clone(), from), to);
            assert_eq!(&moved.device, to);

            into_data_sync(moved).assert_eq(&data, true);
        }
    }

    fn moves_quantized_both_ways(first: &CubeDevice, second: &CubeDevice) {
        let per_tensor = QuantScheme::default();
        let two_level = QuantScheme::default()
            .with_value(QuantValue::Q8S)
            .with_levels([
                BlockScale::per_block([4], ScaleDtype::F16),
                BlockScale::per_tensor(ScaleDtype::F32),
            ]);

        // Values pack four to a word, so each last dim is a multiple of 4. Each shape's regions
        // come to an odd multiple of 32 bytes, which a device aligning to 64 rounds up, moving
        // every end offset.
        for (scheme, shape) in [(per_tensor, [3, 12]), (two_level, [2, 12])] {
            for (from, to) in [(first, second), (second, first)] {
                moves_quantized(quantize(&scheme, shape, from), to);
            }
        }

        for (from, to) in [(first, second), (second, first)] {
            let permuted = permute(quantize(&per_tensor, [3, 12], from), &[1, 0]);
            moves_quantized(permuted, to);
        }
    }

    fn quantize(scheme: &QuantScheme, shape: [usize; 2], device: &CubeDevice) -> CubeTensor {
        let len = shape.iter().product::<usize>();
        let values = (0..len)
            .map(|i| i as f32 / len as f32 - 0.5)
            .collect::<Vec<_>>();
        CubeBackend::quantize_dynamic(from_data(TensorData::new(values, shape), device), scheme)
    }

    fn moves_quantized(quantized: CubeTensor, to: &CubeDevice) {
        let regions = |tensor: &CubeTensor| {
            (
                tensor.handle.size_in_used(),
                tensor.scales().map(|scales| scales.handle.size_in_used()),
                tensor
                    .coarser()
                    .map(|coarser| coarser.handle.size_in_used()),
            )
        };
        let expected = into_data_sync(CubeBackend::dequantize(quantized.clone(), FloatDType::F32));
        let source_regions = regions(&quantized);

        let moved = to_device(quantized, to);
        assert_eq!(&moved.device, to);
        assert_eq!(regions(&moved), source_regions);

        into_data_sync(CubeBackend::dequantize(moved, FloatDType::F32))
            .assert_approx_eq::<f32>(&expected, Tolerance::default());
    }
}

// Two runtimes have to be compiled in for there to be a crossing to test, and both have to be
// present on the machine — so this is opt-in, not part of a default `cargo test`.
#[cfg(all(test, feature = "cpu", feature = "wgpu"))]
mod cross_runtime_tests {
    use super::*;
    use burn_std::TensorData;

    /// `to_device` between two cubecl runtimes: the peer transfer within a runtime cannot reach
    /// another one, so this goes through the host. Regression test for the runtime-erasure
    /// migration, which made a cross-runtime move indistinguishable from a same-runtime one.
    #[test]
    fn crosses_between_runtimes_in_both_directions() {
        let cpu = CubeDevice::Cpu(Default::default());
        let wgpu = CubeDevice::Wgpu(Default::default());

        for (from, to) in [(&cpu, &wgpu), (&wgpu, &cpu)] {
            let data = TensorData::from([[1.0f32, 2.0, 3.0], [4.0, 5.0, 6.0]]);
            let tensor = from_data(data.clone(), from);

            let moved = to_device(tensor, to);
            assert_eq!(&moved.device, to);

            into_data_sync(moved).assert_eq(&data, true);
        }
    }

    /// A tensor whose strides do not describe a contiguous buffer keeps them across the crossing:
    /// the allocation travels as it is rather than being materialized contiguous on the way.
    #[test]
    fn a_non_contiguous_tensor_keeps_its_strides() {
        let cpu = CubeDevice::Cpu(Default::default());
        let wgpu = CubeDevice::Wgpu(Default::default());

        let data = TensorData::from([[1.0f32, 2.0, 3.0], [4.0, 5.0, 6.0]]);
        let swapped = swap_dims(from_data(data, &cpu), 0, 1);
        let expected = into_data_sync(swapped.clone());

        let moved = to_device(swapped, &wgpu);
        into_data_sync(moved).assert_eq(&expected, true);
    }
}
