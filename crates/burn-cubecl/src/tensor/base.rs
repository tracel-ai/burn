use crate::CubeDevice;
use crate::kernel::{NumericUnaryOp, NumericUnaryOpFamily, launch_unary_numeric};
use burn_backend::cubecl::dtype_to_storage_type;
use burn_backend::quantization::QuantScheme;
use burn_backend::{DType, Shape, TensorMetadata};
use burn_std::{Metadata, strides, tensor::is_contiguous};
use cubecl::server::Handle;
use cubecl::std::tensor::TensorHandle;
use cubecl::{client::Client, std::tensor::layout::linear::LinearViewLaunch};
use cubecl::{frontend::Numeric, std::tensor::layout::linear::LinearViewLayoutLaunch};
use cubecl::{
    prelude::{TensorBinding, *},
    std::tensor::layout::linear::LinearViewLayout,
};
use cubek::std::InputBinding;

use super::QParams;

/// The basic tensor primitive struct.
pub struct CubeTensor {
    /// Compute client for the runtime this tensor's device names.
    pub client: Client,
    /// The buffer where the data are stored.
    pub handle: Handle,
    /// The metadata of the tensor.
    pub meta: Box<Metadata>,
    /// The device of the tensor.
    pub device: CubeDevice,
    /// The datatype of the tensor.
    pub dtype: DType,
    /// Runtime quantization parameters, if applicable
    pub qparams: Option<QParams>,
}

impl From<CubeTensor> for TensorHandle {
    fn from(val: CubeTensor) -> Self {
        // The metadata whole: rebuilt from shape and strides it would lose the storage tiling.
        TensorHandle::from_metadata(
            val.handle.clone(),
            *val.meta.clone(),
            dtype_to_storage_type(val.dtype),
        )
    }
}

impl cubecl::tune::AutotuneOutput for CubeTensor {
    #[cfg(feature = "autotune-checks")]
    fn check_equivalence(&self, other: Self) -> Result<(), String> {
        use crate::ops::into_data_sync;
        use burn_backend::Tolerance;

        let expected = into_data_sync(self.clone());
        let actual = into_data_sync(other);
        expected.check_approx_eq::<f32>(&actual, Tolerance::permissive())
    }
}

// TODO: Needed to cleanup leaves tensor.
//
// Maybe not needed when fusion is activated, since we have a detector there.
// We could rely on basic GC strategy when not using fusion.
//
// impl Drop for CubeTensor {
//     fn drop(&mut self) {
//         todo!()
//     }
// }

impl core::fmt::Debug for CubeTensor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_fmt(format_args!(
            "CubeTensor {{ shape: {:?}, device: {:?}, strides: {:?}, elem: {}, runtime: {}}}",
            self.meta.shape(),
            self.device,
            self.meta.strides(),
            self.dtype.name(),
            self.client.name(),
        ))
    }
}

impl Clone for CubeTensor {
    fn clone(&self) -> Self {
        Self {
            client: self.client.clone(),
            handle: self.handle.clone(),
            meta: self.meta.clone(),
            device: self.device.clone(),
            dtype: self.dtype,
            qparams: self.qparams.clone(),
        }
    }
}

impl TensorMetadata for CubeTensor {
    type Device = CubeDevice;
    fn dtype(&self) -> DType {
        self.dtype
    }

    /// The logical shape: a storage-tiled tensor's physical dims split each matrix dim in two,
    /// and its own metadata folds them back. Identity on a plain tensor.
    fn shape(&self) -> Shape {
        self.meta
            .logical_shape()
            .expect("a tensor's tiling describes its own rank")
    }

    fn rank(&self) -> usize {
        self.meta
            .logical_rank()
            .expect("a tensor's tiling describes its own rank")
    }

    fn device(&self) -> Self::Device {
        self.device.clone()
    }

    fn can_mut(&self) -> bool {
        CubeTensor::can_mut(self)
    }
}

impl CubeTensor {
    /// Create a new standard tensor
    pub fn new(
        client: Client,
        handle: Handle,
        metadata: Metadata,
        device: CubeDevice,
        dtype: DType,
    ) -> Self {
        CubeTensor {
            client,
            handle,
            meta: Box::new(metadata),
            device,
            dtype,
            qparams: None,
        }
    }

    /// Create a new tensor with a contiguous memory layout.
    pub fn new_contiguous(
        client: Client,
        device: CubeDevice,
        shape: Shape,
        handle: Handle,
        dtype: DType,
    ) -> Self {
        let ndims = shape.num_dims();
        let mut strides = strides![0; ndims];
        let mut current = 1;

        shape.iter().enumerate().rev().for_each(|(index, val)| {
            strides[index] = current;
            current *= val;
        });

        Self {
            client,
            handle,
            meta: Box::new(Metadata::new(shape, strides)),
            device,
            dtype,
            qparams: None,
        }
    }

    /// Change the context of the current tensor and return the newly transferred tensor.
    pub fn to_client(&mut self, client: Client, device: CubeDevice) -> Self {
        let (handle, qparams) = match self.qparams.clone() {
            Some(qparams) => {
                let (handle, qparams) = self.whole_allocation_to_client(&client, qparams);
                (handle, Some(qparams))
            }
            None => {
                let handle = self.client.to_client(self.handle.clone(), &client);
                (handle, None)
            }
        };

        // The copy keeps the physical layout, so the metadata travels whole, tiling included.
        Self {
            client,
            handle,
            meta: self.meta.clone(),
            device,
            dtype: self.dtype,
            qparams,
        }
    }

    /// Copy the whole allocation behind the handle, not the region its offsets bound.
    ///
    /// A quantized tensor's scales live in the same allocation as its values, past the region
    /// `handle` bounds, and `qparams` names them by offset into that allocation. Moving all of it
    /// as bytes keeps every start offset valid on the destination. End offsets count back from the
    /// end of the allocation, which the destination may round up to its own alignment, so each one
    /// grows by what the allocation did.
    fn whole_allocation_to_client(
        &mut self,
        client: &Client,
        mut qparams: QParams,
    ) -> (Handle, QParams) {
        let mut whole = self.handle.clone();
        whole.offset_start = None;
        whole.offset_end = None;

        let mut moved = self.client.to_client(whole, client);
        let grown = moved.size() - self.handle.size();

        moved.offset_start = self.handle.offset_start;
        moved.offset_end = Some(self.handle.offset_end.unwrap_or(0) + grown);
        qparams.scales.offset_end += grown as usize;
        if let Some(coarser) = &mut qparams.coarser {
            coarser.offset_end += grown as usize;
        }
        (moved, qparams)
    }

    /// This tensor bound as rows: a storage-tiled one laid back in rows first
    /// ([`untile`](crate::kernel::untile)). Every kernel but cubek's matmul reads rows, so a
    /// tiled tensor reaches it through a copy rather than have its tiles read as rows.
    pub fn binding(self) -> TensorBinding {
        crate::kernel::untile(self).stored_binding()
    }

    /// This tensor bound as an unquantized operand of a cubek routine.
    pub(crate) fn input_binding(self) -> InputBinding {
        let dtype = dtype_to_storage_type(self.dtype);
        InputBinding::new(self.binding(), dtype)
    }

    /// This tensor ready for a rewrite of its dims (swap, permute, expand): a float one as it is,
    /// its tiles moving with their dims through its metadata; a quantized one laid back in rows,
    /// which [`untile`](crate::kernel::untile) refuses when it is tiled, since its scales lie in
    /// its kernel's tile order and no rewrite restates them.
    pub(crate) fn untile_quantized(self) -> Self {
        match self.qparams {
            Some(_) => crate::kernel::untile(self),
            None => self,
        }
    }

    /// This tensor bound as it is stored, its tiling included: for the readers that take storage
    /// tiles, cubek's matmul ([`stored`](Self::stored)) and the untile itself.
    pub fn stored_binding(self) -> TensorBinding {
        TensorBinding {
            handle: self.handle.binding(),
            strides: self.meta.strides,
            shape: self.meta.shape,
            tiling: self.meta.tiling,
        }
    }

    /// Returns the element size of this tensor
    pub fn elem_size(&self) -> usize {
        self.dtype.size()
    }

    /// Return the reference to a tensor argument, as rows ([`binding`](Self::binding)).
    pub fn into_tensor_arg(self) -> TensorArg {
        self.binding().into_tensor_arg()
    }

    /// Return the reference to a buffer argument.
    pub fn into_buffer_arg(self) -> BufferArg {
        self.into_tensor_arg().into_buffer_arg()
    }

    /// Returns a reference to the aliased tensor argument.
    pub fn as_tensor_alias(&self, input_pos: usize) -> TensorArg {
        // An alias writes the buffer the kernel reads as rows, which a tiled tensor is not:
        // `can_mut` keeps one from being written in place.
        assert!(
            !self.meta.is_tiled(),
            "CubeTensor::as_tensor_alias on a storage-tiled tensor"
        );
        TensorArg::Alias {
            input_pos,
            strides: self.meta.strides().clone(),
            shape: self.meta.shape().clone(),
        }
    }

    /// Return a linear view of this tensor.
    pub fn into_linear_view(self) -> LinearViewLaunch {
        let layout = LinearViewLayoutLaunch::new();
        let buffer = self.into_tensor_arg();
        LinearViewLaunch::new_tensor::<LinearViewLayout>(buffer, layout)
    }

    /// Return an aliased linear view of this tensor
    pub fn as_linear_view_alias(&self, input_pos: usize) -> LinearViewLaunch {
        let layout = LinearViewLayoutLaunch::new();
        let buffer = self.as_tensor_alias(input_pos);
        LinearViewLaunch::new_tensor::<LinearViewLayout>(buffer, layout)
    }

    /// Return a linear view broadcast to the reference tensor's shape
    pub fn into_linear_view_like(self, reference: &Self) -> LinearViewLaunch {
        let layout = LinearViewLayoutLaunch::from_reference_shape(reference.shape());
        let buffer = self.into_tensor_arg();
        LinearViewLaunch::new_tensor::<LinearViewLayout>(buffer, layout)
    }

    /// Returns the address type required to index this tensor
    pub fn required_address_type(&self) -> AddressType {
        match self.try_scheme() {
            Some(scheme) => {
                let len = self.handle.size() as usize * 8 / scheme.size_bits_value();
                AddressType::from_len(len)
            }
            None => AddressType::from_len(self.handle.size() as usize / self.dtype.size()),
        }
    }

    /// Return the `QuantScheme` if present
    pub fn try_scheme(&self) -> Option<&QuantScheme> {
        match &self.dtype {
            DType::QFloat(scheme) => Some(scheme),
            _ => None,
        }
    }

    pub(crate) fn can_mut_broadcast(&self, rhs: &Self) -> bool {
        if !self.can_mut() || !self.is_nonoverlapping() {
            return false;
        }
        let ndims = self.meta.num_dims();

        for i in 0..ndims {
            let shape_lhs = self.meta.shape()[i];
            let shape_rhs = rhs.meta.shape()[i];

            // Output tensor will be different from the mutable tensor.
            if shape_lhs < shape_rhs {
                return false;
            }
        }

        true
    }

    /// Copy the current tensor.
    pub fn copy(&self) -> Self {
        struct Copy;

        #[cube]
        impl<T: Numeric, N: Size> NumericUnaryOp<T, N> for Copy {
            type Options = ();

            fn execute(input: Vector<T, N>, _options: &Self::Options) -> Vector<T, N> {
                input
            }
        }

        impl NumericUnaryOpFamily for Copy {
            type Options = ();
            type Unary<T: Numeric, N: Size> = Self;
        }

        let tensor = self.clone();
        launch_unary_numeric::<Copy, _>(tensor, |_| ())
    }

    /// Check if the tensor is safe to mutate. A storage-tiled one is not: a kernel writing in
    /// place writes rows. The elementwise kernels write its tiles in place all the same, through
    /// its buffer bound untiled at its physical shape (`kernel::memory_order`).
    ///
    /// Never while the client captures: whether another clone of the handle is still alive
    /// depends on timing, and a recorded run must allocate exactly what its planning runs did.
    pub fn can_mut(&self) -> bool {
        self.handle.can_mut() && !self.meta.is_tiled() && !self.client.is_capturing()
    }

    /// Assert that both tensors are on the same device.
    pub fn assert_is_on_same_device(&self, other: &Self) {
        if self.device != other.device {
            panic!(
                "Both tensors should be on the same device {:?} != {:?}",
                self.device, other.device
            );
        }
    }

    /// Check if the current tensor is contiguous.
    ///
    /// A tensor is contiguous if the elements are stored in memory
    /// if the strides in non-increasing order and the
    /// strides at position k is equal to the product of the shapes
    /// at all positions greater than k. However, all axes with a shape of 1 are ignored.
    pub fn is_contiguous(&self) -> bool {
        is_contiguous(self.meta.shape(), self.meta.strides())
    }

    /// Check if the current tensor has a contiguous backing buffer (no overlap and no empty memory
    /// regions within the shape).
    pub fn is_contiguous_buffer(&self) -> bool {
        self.meta.shape().num_elements() * self.dtype.size() == self.handle.size_in_used() as usize
    }

    /// Checks if the tensor is non-overlapping (can be safely written to).
    pub fn is_nonoverlapping(&self) -> bool {
        let shape = self.meta.shape();
        let strides = self.meta.strides();

        if strides.contains(&0) {
            return false;
        }
        if shape.num_elements() == 0 {
            return true;
        }
        let rank = self.rank();
        if rank > 1 {
            let mut dims = shape.iter().zip(strides.iter()).collect::<Vec<_>>();
            dims.sort_by_key(|(_, stride)| **stride);

            let mut max_offset = 0;
            for (shape, stride) in dims.into_iter() {
                if *stride <= max_offset && *shape != 1 {
                    return false;
                }

                max_offset += (*shape - 1) * *stride;
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn is_contiguous_non_increasing() {
        assert!(is_contiguous(&[3, 1], &[1, 1]));
    }

    #[test]
    fn is_contiguous_basic() {
        assert!(is_contiguous(&[32, 32], &[32, 1]));
    }

    #[test]
    fn is_contiguous_permuted() {
        assert!(!is_contiguous(&[32, 32], &[1, 32]));
    }

    #[test]
    fn is_contiguous_slice() {
        assert!(!is_contiguous(&[32, 1, 64], &[32, 64, 1]));
    }

    #[test]
    fn is_contiguous_4d_positive() {
        assert!(is_contiguous(&[8, 256, 32, 32], &[262144, 1024, 32, 1]));
    }

    #[test]
    fn is_contiguous_4d_negative() {
        assert!(!is_contiguous(&[256, 8, 32, 32], &[1024, 262144, 32, 1]));
    }

    /// Based on a bug encountered in interpolate_1d
    #[test]
    fn is_contiguous_4d_unit_shape() {
        assert!(!is_contiguous(&[1, 1, 1, 9], &[72, 1, 72, 8]));
    }

    /// A permute leaves a unit axis holding the stride it had before, which says nothing
    /// about the layout: both of these are contiguous.
    #[test]
    fn is_contiguous_unit_axis_keeps_a_stale_stride() {
        // [2, 1, 3] strides [3, 3, 1] permuted by [0, 2, 1]
        assert!(is_contiguous(&[2, 3, 1], &[3, 1, 3]));
        // only the first axis is ever indexed, and it steps by one
        assert!(is_contiguous(&[32, 1, 1, 1], &[1, 32, 32, 32]));
    }
}
