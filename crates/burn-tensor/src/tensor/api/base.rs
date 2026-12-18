#![allow(clippy::single_range_in_vec_init)]
use crate::check::{reshape_size, unwrap_dim_index};
use crate::kind::Basic;
use crate::ops::BridgeTensor;

use burn_backend::Scalar;

use alloc::vec::Vec;

use alloc::format;
use alloc::string::String;
use alloc::vec;

use burn_std::{ExecutionError, TensorReadError};
use burn_std::{SliceOps, sync::RwLock};
use core::iter::ExactSizeIterator;
use core::iter::repeat;
use core::marker::PhantomData;
use core::{fmt::Debug, ops::Range};
use serde::{Deserialize, Deserializer};

use crate::ops::{BasicOps, Kind};
use crate::{AsIndex, Device, Slice, SliceArg, wrap_index};
use crate::{Bool, ElementConversion, Float, Int, Shape, TensorData, check};
use crate::{DType, Element};
use crate::{IndexingUpdateOp, TensorCreationOptions};
use crate::{cast::ToElement, check::TensorCheck};
use core::future::Future;
use serde::{Serialize, Serializer};

/// A tensor with a given backend, shape and data type.
///
/// # Indexing
///
/// Indexing a tensor can be done using [`slice`](Tensor::slice) for all tensor types
/// or [`select`](Tensor::select) for numeric types.
///
/// ## Example
///
/// ```rust
/// use burn_tensor::Tensor;
/// use burn_tensor::Int;
///
/// let device = Default::default();
///
/// let tensor = Tensor::<2>::from_data(
///     [
///         [3.0, 4.9, 2.0],
///         [2.0, 1.9, 3.0],
///         [6.0, 1.5, 7.0],
///         [3.0, 4.9, 9.0],
///     ],
///     &device,
/// );
///
/// // Slice the tensor to get the second and third rows:
/// // [[2.0, 1.9, 3.0], [6.0, 1.5, 7.0]]
/// // The resulting tensor will have dimensions [2, 3].
/// let slice = tensor.clone().slice([1..3]);
/// println!("{slice}");
///
/// // Slice the tensor to get the first two rows and the first 2 columns:
/// // [[3.0, 4.9], [2.0, 1.9]]
/// // The resulting tensor will have dimensions [2, 2].
/// let slice = tensor.clone().slice([0..2, 0..2]);
/// println!("{slice}");
///
/// // Index the tensor along the dimension 1 to get the elements 0 and 2:
/// // [[3.0, 2.0], [2.0, 3.0], [6.0, 7.0], [3.0, 9.0]]
/// // The resulting tensor will have dimensions [4, 2]
/// let indices = Tensor::<1, Int>::from_data([0, 2], &device);
/// let indexed = tensor.select(1, indices);
/// println!("{indexed}");
/// ```
#[derive(new, Clone, Debug)]
pub struct Tensor<const D: usize, K = Float>
where
    K: Basic,
{
    pub(crate) primitive: BridgeTensor,
    _kind: PhantomData<K>,
}

impl<const D: usize, K, T> From<T> for Tensor<D, K>
where
    K: Basic,
    T: Into<TensorData>,
{
    fn from(value: T) -> Self {
        Tensor::from_data(value.into(), &Default::default())
    }
}

impl<const D: usize, K> Tensor<D, K>
where
    K: Basic,
{
    /// Takes ownership of the tensor out of `self`, leaving an empty
    /// zero-shape placeholder tensor in its place.
    ///
    /// This is analogous to [`Option::take`] / [`core::mem::take`]: it lets you
    /// obtain an owned `Tensor` from behind a `&mut Tensor` so you can call
    /// owned operations on it.
    #[allow(unused_must_use)]
    pub fn extract(&mut self) -> Self {
        let mut z = Tensor::empty([0; D], &self.device());
        core::mem::swap(self, &mut z);
        z
    }

    /// Executes an operation on the tensor and modifies its value.
    ///
    /// # Notes
    ///
    /// This won't necessarily reuse the same tensor data/buffer, but it should if there is
    /// no other reference pointing to the same tensor.
    ///
    /// Wrapping operations with inplace is not an optimization, it's mainly there if you
    /// want to mutate a tensor by using owned operations. A plausible usage would be to
    /// update the weights of a mutable model reference.
    pub fn inplace<F: FnOnce(Self) -> Self>(&mut self, func: F) {
        let mut z = func(self.extract());
        core::mem::swap(self, &mut z);
    }

    /// Returns the number of dimensions of the tensor.
    pub fn rank(&self) -> usize {
        self.primitive.rank()
    }

    /// Returns the tensor primitive data type.
    ///
    /// # Note
    /// Some element types are encoded in different primitive types depending on the backend
    /// (e.g., bool could be encoded as `u8` or `u32`).
    pub fn dtype(&self) -> DType {
        self.primitive.dtype()
    }

    /// Whether the backend considers this tensor eligible for an in-place write.
    /// Unfused CubeCL checks whether this handle uniquely owns the buffer. Fusion
    /// checks whether the logical tensor is uniquely held. Backends that cannot
    /// determine ownership conservatively return `false`.
    ///
    /// Even when this returns `true`, an operation may allocate a separate output
    /// buffer. For example, while CubeCL plans or records a graph, a uniquely held fusion
    /// tensor can return `true` even though the fused kernel writes to a separate
    /// output buffer. An unfused CubeCL tensor returns `false` during capture.
    pub fn can_mut(&self) -> bool {
        self.primitive.can_mut()
    }

    /// Returns the unique identifier of the tensor if allocated on `CaptureBackend`.
    ///
    /// # Panics
    /// Panics if the tensor is not allocated on `CaptureBackend`.
    #[cfg(feature = "capture")]
    pub fn capture_id(&self) -> burn_capture::TensorId {
        burn_capture::CaptureTensor::capture_id(self)
    }

    /// Create an empty tensor of the given shape.
    ///
    /// # Arguments
    ///
    /// - `shape`: The shape of the tensor.
    /// - `device`: The device where the tensor will be created.
    ///
    /// # Example
    /// ```rust
    /// use burn_tensor::Tensor;
    ///
    /// let device = Default::default();
    /// // Create an empty tensor with dimensions [2, 3, 4].
    /// let tensor = Tensor::<3>::empty([2, 3, 4], &device);
    /// ```
    pub fn empty<S: Into<Shape>>(shape: S, options: impl Into<TensorCreationOptions>) -> Self {
        let opt = options.into();
        let shape = shape.into();
        let dtype = opt.resolve_dtype::<K>();
        check!(TensorCheck::creation_ops(Some(D), "Empty", &shape));
        Self::new(K::empty(shape, &opt.device, dtype))
    }

    /// Create an empty tensor with the same shape, dtype, and device as the current tensor.
    ///
    /// # Panics
    ///
    /// If the tensor is quantized. This method preserves the input dtype,
    /// but quantized tensor creation is not supported.
    ///
    /// # Example
    /// ```rust
    /// use burn_tensor::Tensor;
    ///
    /// let device = Default::default();
    /// // Create a zeroed tensor with dimensions [2, 3, 4].
    /// let tensor = Tensor::<3>::zeros([2, 3, 4], &device);
    /// // Create an empty tensor with dimensions [2, 3, 4].
    /// let tensor = tensor.empty_like();
    /// ```
    pub fn empty_like(&self) -> Self {
        let dtype = self.dtype();
        check!(TensorCheck::quantized_unsupported("Empty Like", dtype));
        Self::new(K::empty(self.shape(), &self.device(), dtype))
    }

    /// The dtype to create a new tensor with so that it matches this one, used by ops that
    /// build their output from scratch (e.g. short-circuiting to an empty result). Quantized
    /// dtypes fall back to the device default float dtype, since tensors can't be created
    /// directly in a quantized dtype.
    pub(crate) fn creation_dtype(&self) -> DType {
        match self.dtype() {
            DType::QFloat(_) => TensorCreationOptions::new(self.device()).resolve_dtype::<K>(),
            dtype => dtype,
        }
    }

    /// Create a tensor of the given shape where each element is zero.
    ///
    /// # Example
    ///
    /// ```rust
    /// use burn_tensor::{Tensor, Shape};
    ///
    /// let device = Default::default();
    /// let tensor = Tensor::<2>::zeros(Shape::new([2, 3]), &device);
    /// println!("{tensor}");
    /// // [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    /// ```
    pub fn zeros<S: Into<Shape>>(shape: S, options: impl Into<TensorCreationOptions>) -> Self {
        let opt = options.into();
        let shape = shape.into();
        let dtype = opt.resolve_dtype::<K>();
        check!(TensorCheck::creation_ops(Some(D), "Zeros", &shape));
        Self::new(K::zeros(shape, &opt.device, dtype))
    }

    /// Returns a new tensor with the same shape, dtype, and device as the current tensor filled with zeros.
    ///
    /// # Panics
    ///
    /// If the tensor is quantized. This method preserves the input dtype,
    /// but quantized tensor creation is not supported.
    ///
    /// # Example
    ///
    /// ```rust
    /// use burn_tensor::{Tensor, Shape};
    ///
    /// let device = Default::default();
    /// let tensor = Tensor::<2>::from_data([[1.0, -2.0, 3.0], [5.0, 9.0, 6.0]], &device);
    /// let tensor = tensor.zeros_like();
    /// println!("{tensor}");
    /// // [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    /// ```
    pub fn zeros_like(&self) -> Self {
        let dtype = self.dtype();
        check!(TensorCheck::quantized_unsupported("Zeros Like", dtype));
        Self::new(K::zeros(self.shape(), &self.device(), dtype))
    }

    /// Create a tensor of the given shape where each element is one.
    ///
    /// # Example
    ///
    /// ```rust
    /// use burn_tensor::{Tensor, Shape};
    ///
    /// let device = Default::default();
    /// let tensor = Tensor::<2>::ones(Shape::new([2, 3]), &device);
    /// println!("{tensor}");
    /// // [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]
    /// ```
    pub fn ones<S: Into<Shape>>(shape: S, options: impl Into<TensorCreationOptions>) -> Self {
        let opt = options.into();
        let shape = shape.into();
        let dtype = opt.resolve_dtype::<K>();
        check!(TensorCheck::creation_ops(Some(D), "Ones", &shape));
        Self::new(K::ones(shape, &opt.device, dtype))
    }

    /// Returns a new tensor with the same shape, dtype, and device as the current tensor filled with ones.
    ///
    /// # Panics
    ///
    /// If the tensor is quantized. This method preserves the input dtype,
    /// but quantized tensor creation is not supported.
    ///
    /// # Example
    ///
    /// ```rust
    /// use burn_tensor::{Tensor, Shape};
    ///
    /// let device = Default::default();
    /// let tensor = Tensor::<2>::from_data([[1.0, -2.0, 3.0], [5.0, 9.0, 6.0]], &device);
    /// let tensor = tensor.ones_like();
    /// println!("{tensor}");
    /// // [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]
    /// ```
    pub fn ones_like(&self) -> Self {
        let dtype = self.dtype();
        check!(TensorCheck::quantized_unsupported("Ones Like", dtype));
        Self::new(K::ones(self.shape(), &self.device(), dtype))
    }

    /// Create a tensor of the given shape where each element is equal to the provided value.
    ///
    /// # Example
    ///
    /// ```rust
    /// use burn_tensor::{Tensor, Shape};
    ///
    /// let device = Default::default();
    /// let tensor = Tensor::<2>::full(Shape::new([2, 3]), 5.0, &device);
    /// println!("{tensor}");
    /// // [[5.0, 5.0, 5.0], [5.0, 5.0, 5.0]]
    /// ```
    pub fn full<S: Into<Shape>, E: ElementConversion>(
        shape: S,
        fill_value: E,
        options: impl Into<TensorCreationOptions>,
    ) -> Self {
        let opt = options.into();
        let shape = shape.into();
        let dtype = opt.resolve_dtype::<K>();
        check!(TensorCheck::creation_ops(Some(D), "Full", &shape));
        Self::new(K::full(
            shape,
            Scalar::new(fill_value, &dtype),
            &opt.device,
            dtype,
        ))
    }

    /// Returns a new tensor with the same shape, dtype, and device as the current tensor,
    /// filled with the provided value.
    ///
    /// # Panics
    ///
    /// If the tensor is quantized. This method preserves the input dtype,
    /// but quantized tensor creation is not supported.
    ///
    /// # Example
    ///
    /// ```rust
    /// use burn_tensor::{Tensor, Shape};
    ///
    /// let device = Default::default();
    /// let tensor = Tensor::<2>::from_data([[1.0, -2.0, 3.0], [5.0, 9.0, 6.0]], &device);
    /// let tensor = tensor.full_like(5.0);
    /// println!("{tensor}");
    /// // [[5.0, 5.0, 5.0], [5.0, 5.0, 5.0]]
    /// ```
    pub fn full_like<E: ElementConversion>(&self, fill_value: E) -> Self {
        let dtype = self.dtype();
        check!(TensorCheck::quantized_unsupported("Full Like", dtype));
        Self::new(K::full(
            self.shape(),
            Scalar::new(fill_value, &dtype),
            &self.device(),
            dtype,
        ))
    }

    /// Returns the dimensions of the current tensor.
    ///
    /// # Example
    /// ```rust
    /// use burn_tensor::Tensor;
    ///
    /// let device = Default::default();
    /// let tensor = Tensor::<3>::ones([2, 3, 4], &device);
    /// let dims = tensor.dims(); // [2, 3, 4]
    /// println!("{dims:?}");
    /// ```
    pub fn dims(&self) -> [usize; D] {
        Self::shape(self).dims()
    }

    /// Returns the shape of the current tensor.
    ///
    /// # Example
    /// ```rust
    /// use burn_tensor::Tensor;
    ///
    /// let device = Default::default();
    /// let tensor = Tensor::<3>::ones([2, 3, 4], &device);
    /// // Shape { dims: [2, 3, 4] }
    /// let shape = tensor.shape();
    /// ```
    pub fn shape(&self) -> Shape {
        self.primitive.shape()
    }

    /// Reshape the tensor to have the given shape.
    ///
    /// The tensor has the same data and number of elements as the input.
    ///
    /// Nonnegative dimensions are literal sizes, including zero-length dimensions. An array
    /// can contain a single `-1` to infer a dimension from the element count. For example,
    /// `[2, -1]` reshapes an input of shape `[2, 3, 4]` to `[2, 12]`.
    ///
    /// A [`Shape`] is an already-resolved result containing concrete dimension sizes. It is
    /// used as given, including any zero-length dimensions, with no dimension inference.
    ///
    /// Wrap an array in [`ZeroDimPlaceholders`] to make `0` copy the input dimension at the
    /// same position instead. For example, `ZeroDimPlaceholders([0, -1])` reshapes an input
    /// of shape `[2, 3, 4]` to `[2, 12]`. This opt-in follows ONNX's `allowzero=0` semantics;
    /// ordinary arrays follow `allowzero=1` semantics.
    ///
    /// # Arguments
    /// - `shape`: An array, a resolved [`Shape`], or an array wrapped in [`ZeroDimPlaceholders`].
    ///
    /// # Panics
    /// - If the shape array contains more than one `-1`.
    /// - If the shape array contains a dimension below `-1`.
    /// - If `-1` cannot be inferred uniquely, including when another resolved dimension is zero.
    /// - If a `0` in [`ZeroDimPlaceholders`] has no corresponding input dimension to copy.
    /// - If the product of the known dimensions overflows `usize`.
    /// - If the resolved shape does not have the same number of elements as the original shape.
    /// - If a given [`Shape`] does not have `D2` dimensions.
    ///
    /// # Example
    ///
    /// ```rust
    /// use burn_tensor::{Shape, Tensor, ZeroDimPlaceholders};
    ///
    /// let device = Default::default();
    /// // Create a tensor with dimensions [2, 3, 4]
    /// let tensor = Tensor::<3>::ones([2, 3, 4], &device);
    /// // Infer the second dimension.
    /// let reshaped = tensor.clone().reshape([2, -1]);
    /// assert_eq!(reshaped.dims(), [2, 12]);
    /// // Explicitly copy the first input dimension and infer the second.
    /// let reshaped = tensor.reshape(ZeroDimPlaceholders([0, -1]));
    /// assert_eq!(reshaped.dims(), [2, 12]);
    ///
    /// // Arrays and Shape both preserve literal zeros.
    /// let empty = Tensor::<3>::zeros([1, 24, 0], &device);
    /// let reshaped = empty.clone().reshape([1, 24, 16, 0]);
    /// assert_eq!(reshaped.dims(), [1, 24, 16, 0]);
    /// let reshaped: Tensor<4> = empty.reshape(Shape::new([1, 24, 16, 0]));
    /// assert_eq!(reshaped.dims(), [1, 24, 16, 0]);
    /// ```
    pub fn reshape<const D2: usize, S: ReshapeArgs<D2>>(self, shape: S) -> Tensor<D2, K> {
        // Convert reshape args to shape
        let shape = shape.into_shape::<D2>(self.shape());
        Tensor::new(K::reshape(self.primitive, shape))
    }

    /// Transpose the tensor.
    ///
    /// For a 2D tensor, this is the standard matrix transpose. For `D > 2`, it swaps the last
    /// two dimensions. For example, a tensor with shape `[1, 2, 3, 4]` becomes `[1, 2, 4, 3]`.
    /// For a 1D tensor, the transpose is the identity.
    ///
    /// See also [`permute`](Tensor::permute).
    ///
    /// # Arguments
    ///
    /// * `tensor` - The tensor to transpose.
    ///
    /// # Returns
    ///
    /// The transposed tensor.
    ///
    /// # Example
    ///
    /// ```rust
    /// use burn_tensor::Tensor;
    ///
    /// let device = Default::default();
    /// // Create a 2D tensor of shape [2, 3]
    /// let tensor = Tensor::<2>::from_data([[1.0, -2.0, 3.0], [5.0, 9.0, 6.0]], &device);
    ///
    /// // Transpose the tensor:
    /// // [[1.0, 5.0], [-2.0, 9.0], [3.0, 6.0]]
    /// // The resulting tensor will have dimensions [3, 2].
    /// let transposed = tensor.transpose();
    /// println!("{transposed}");
    /// ```
    pub fn transpose(self) -> Tensor<D, K> {
        if D == 1 {
            return self;
        }
        Tensor::new(K::transpose(self.primitive))
    }

    /// Alias for `transpose`.
    #[inline(always)]
    pub fn t(self) -> Tensor<D, K> {
        self.transpose()
    }

    /// Swaps two dimensions of a tensor.
    ///
    /// This is a no-op when `dim1 == dim2`, assuming both are within bounds.
    ///
    /// # Arguments
    ///
    /// * `tensor` - The tensor to swap the dimensions of.
    /// * `dim1` - The first dimension to swap, supports negative indexing.
    /// * `dim2` - The second dimension to swap, supports negative indexing.
    ///
    /// # Returns
    ///
    /// The tensor with the dimensions swapped.
    ///
    /// # Panics
    ///
    /// When dimensions are out of bounds.
    ///
    /// # Example
    ///
    /// ```rust
    /// use burn_tensor::Tensor;
    ///
    /// let device = Default::default();
    /// // Create a 2D tensor of shape [2, 3]
    /// let tensor = Tensor::<2>::from_data([[1.0, -2.0, 3.0], [5.0, 9.0, 6.0]], &device);
    ///
    /// // Swap the dimensions 0 and -1 (equivalent to `tensor.transpose()`):
    /// // [[1.0, 5.0], [-2.0, 9.0], [3.0, 6.0]]
    /// // The resulting tensor will have dimensions [3, 2].
    /// let swapped = tensor.swap_dims(0, -1);
    /// println!("{swapped}");
    /// ```
    pub fn swap_dims<Dim1, Dim2>(self, dim1: Dim1, dim2: Dim2) -> Tensor<D, K>
    where
        Dim1: AsIndex,
        Dim2: AsIndex,
    {
        let dim1 = unwrap_dim_index(dim1.try_dim_index(D), "Swap Dims");
        let dim2 = unwrap_dim_index(dim2.try_dim_index(D), "Swap Dims");
        if dim1 == dim2 {
            self
        } else {
            Tensor::new(K::swap_dims(self.primitive, dim1, dim2))
        }
    }

    /// Permute the dimensions of the tensor.
    ///
    /// This is a no-op when the resolved `axes` match the current order.
    ///
    /// # Arguments
    ///
    /// * `axes` - The new order of the dimensions. The length of the axes
    ///   must be equal to the number of dimensions of the tensor.
    ///   The values must be unique and in the range of the number of dimensions.
    ///   The values can be negative, in which case they are used as an offset from the end.
    ///
    /// # Returns
    ///
    /// The tensor with the dimensions permuted.
    ///
    /// # Example
    ///
    /// ```rust
    /// use burn_tensor::Tensor;
    ///
    /// let device = Default::default();
    /// // Create a 2D tensor of shape [3, 2]
    /// let tensor = Tensor::<2>::from_data([[1.0, 5.0], [-2.0, 9.0], [3.0, 6.0]], &device);
    ///
    /// // Permute the dimensions 1 and 0:
    /// // [[1.0, -2.0, 3.0], [5.0, 9.0, 6.0]]
    /// // The resulting tensor will have dimensions [3, 2].
    /// let permuted = tensor.permute([1, 0]);
    /// println!("{permuted}");
    /// ```
    pub fn permute<Dim>(self, axes: [Dim; D]) -> Tensor<D, K>
    where
        Dim: AsIndex,
    {
        let mut no_op = true;
        let mut fixed_axes = [0; D];
        for (i, axis) in axes.into_iter().enumerate() {
            let dim = unwrap_dim_index(axis.try_dim_index(D), "Permute");
            no_op &= dim == i;
            fixed_axes[i] = dim;
        }

        if no_op {
            self
        } else {
            check!(TensorCheck::permute(D, &fixed_axes));
            Tensor::new(K::permute(self.primitive, &fixed_axes))
        }
    }

    /// Moves the dimension(s) of input at the position(s) in source to the position(s) in destination.
    ///
    /// Other dimensions of input that are not explicitly moved remain in their original order and appear
    /// at the positions not specified in destination.
    ///
    /// # Arguments
    ///
    /// * `src` - The dimension(s) to move. The values must be unique and in the range of the number of dimensions.
    ///   The values can be negative, in which case they are used as an offset from the end.
    ///
    /// * `dst` - Destination positions for each of the original dims. These must also be unique.
    ///   Negative dimensions are counted from the end.
    ///
    /// # Panics
    ///
    /// - If the source and destination dimensions are not of the same length.
    /// - If the source and destination vectors contain duplicate values.
    /// - If the source and destination vectors contain values that are out of bounds.
    ///
    /// # Returns
    ///
    /// The tensor with the dimensions moved.
    ///
    /// # Example
    ///
    /// ```rust
    /// use burn_tensor::Tensor;
    ///
    /// let device = Default::default();
    /// // Create a 3D tensor of shape [3, 2, 1]
    /// let tensor = Tensor::<3>::from_data([[[1.0], [5.0]], [[-2.0], [9.0]], [[3.0], [6.0]]], &device);
    ///
    /// // Move the dimensions 0 and 1:
    /// // [[[1.0], [-2.0], [3.0]], [[5.0], [9.0], [6.0]]]
    /// // The resulting tensor will have dimensions [2, 3, 1].
    /// let moved = tensor.movedim(1, 0);
    /// println!("{moved}");
    /// ```
    ///
    /// # Note
    ///
    /// This is a syntactic sugar for `permute`. It is used widely enough, so we define a separate Op
    /// for it
    pub fn movedim<S1: MovedimArgs, S2: MovedimArgs>(self, src: S1, dst: S2) -> Tensor<D, K> {
        let source_dims = src.into_dim_vec::<D>();
        let destination_dims = dst.into_dim_vec::<D>();

        check!(TensorCheck::movedim_args_length(
            &source_dims,
            &destination_dims
        ));

        let mut m = [-1; D];
        for (&d, &s) in destination_dims.iter().zip(source_dims.iter()) {
            m[d] = s as isize;
        }
        let mut axes: [isize; D] = [0; D];
        let mut source_i = 0;
        for (dest_i, item) in axes.iter_mut().enumerate().take(D) {
            *item = if m[dest_i] != -1 {
                m[dest_i]
            } else {
                while source_dims.contains(&source_i) {
                    source_i += 1;
                }
                let result = source_i as isize;
                source_i += 1;
                result
            };
        }

        self.permute(axes)
    }

    /// Reverse the order of elements in the tensor along the given dimensions.
    ///
    /// # Arguments
    ///
    /// * `axes` - The dimensions to reverse. The values must be unique and in the range of the number of dimensions.
    ///   The values can be negative, in which case they are used as an offset from the end.
    ///
    /// # Returns
    ///
    /// The tensor with the axes flipped.
    ///
    /// # Example
    ///
    /// ```rust
    /// use burn_tensor::Tensor;
    ///
    /// let device = Default::default();
    /// // Create a 2D tensor with dimensions [4, 3]
    /// let tensor = Tensor::<2>::from_data(
    ///     [
    ///         [3.0, 4.9, 2.0],
    ///         [2.0, 1.9, 3.0],
    ///         [4.0, 5.9, 8.0],
    ///         [1.4, 5.8, 6.0],
    ///     ],
    ///     &device,
    /// );
    ///
    /// // Flip the elements in dimensions 0 and 1:
    /// // [[6.0, 5.8, 1.4],
    /// //  [8.0, 5.9, 4.0],
    /// //  [3.0, 1.9, 2.0],
    /// //  [2.0, 4.9, 3.0]]
    /// // The resulting tensor will have dimensions [4, 3].
    /// let flipped = tensor.flip([0, 1]);
    /// println!("{flipped}");
    /// ```
    pub fn flip<const N: usize>(self, axes: [impl AsIndex; N]) -> Tensor<D, K> {
        // Convert the axes to usize without allocating.
        let mut transformed_axes: [usize; N] = [0; N];
        for (i, axis) in axes.into_iter().enumerate() {
            transformed_axes[i] = unwrap_dim_index(axis.try_dim_index(D), "Flip");
        }

        // Check if the axes are valid
        check!(TensorCheck::flip(D, &transformed_axes));

        Tensor::new(K::flip(self.primitive, &transformed_axes))
    }

    /// Flatten the tensor along a given range of dimensions.
    ///
    /// This function collapses the specified range of dimensions into a single dimension,
    /// effectively flattening the tensor in that range.
    ///
    /// # Arguments
    ///
    /// - `start_dim`: The starting dimension of the range to be flattened,
    ///   supports negative indexing.
    /// - `end_dim`: The ending dimension of the range to be flattened (inclusive),
    ///   supports negative indexing.
    ///
    /// # Type Parameters
    ///
    /// - `D2`: The resulting number of dimensions in the flattened tensor.
    ///
    /// # Returns
    ///
    /// A new `Tensor<D2, K>` instance with the specified range of dimensions flattened.
    ///
    /// # Panics
    ///
    /// Panics if the range is invalid or `D2` differs from the flattened rank.
    ///
    /// # Example
    ///
    /// ```rust
    ///
    /// use burn_tensor::{Tensor, Shape};
    ///
    /// let device = Default::default();
    /// // Create a 3D tensor with dimensions [2, 3, 4]
    /// let tensor = Tensor::<3>::ones(Shape::new([2, 3, 4]), &device);
    ///
    /// // Flatten the tensor from dimensions 1 to 2 (inclusive).
    /// // The resulting tensor will have dimensions [2, 12]
    /// let flattened: Tensor<2> = tensor.flatten(1, 2);
    /// println!("{flattened}");
    /// ```
    pub fn flatten<const D2: usize>(
        self,
        start_dim: impl AsIndex,
        end_dim: impl AsIndex,
    ) -> Tensor<D2, K> {
        let start_dim = unwrap_dim_index(start_dim.try_dim_index(D), "Flatten");
        let end_dim = unwrap_dim_index(end_dim.try_dim_index(D), "Flatten");
        check!(TensorCheck::flatten(D, D2, start_dim, end_dim));
        let new_shape = self.shape().flatten_dims(start_dim, end_dim);

        Tensor::new(K::reshape(self.primitive, new_shape))
    }

    /// Squeeze the tensor along all dimensions, removing dimensions
    /// of size one, and effectively reducing the rank of the tensor.
    ///
    /// # Type Parameters
    ///
    ///  - `D2`: The resulting number of dimensions in the squeezed tensor.
    ///
    /// # Returns
    ///
    /// A new `Tensor<D2, K>` instance with the specified dimension removed.
    ///
    /// # Example
    ///
    /// ```rust
    ///
    /// use burn_tensor::{Tensor, Shape};
    ///
    /// let device = Default::default();
    /// // Create a 4D tensor with dimensions [1, 3, 1, 3]
    /// let tensor = Tensor::<4>::from_data(
    ///     [[[[3.0, 4.9, 2.0]], [[2.0, 1.9, 3.0]], [[4.0, 5.9, 8.0]]]],
    ///     &device,
    /// );
    ///
    /// // Squeeze the tensor dimensions.
    /// // The resulting tensor will have dimensions [3, 3].
    /// let squeezed = tensor.squeeze::<2>();
    /// println!("{squeezed}");
    /// ```
    pub fn squeeze<const D2: usize>(self) -> Tensor<D2, K> {
        let new_dims = self
            .shape()
            .iter()
            .filter_map(|&dim| if dim == 1 { None } else { Some(dim) })
            .collect::<Vec<_>>();
        check!(TensorCheck::squeeze_dims_len(Some(D2), new_dims.len()));

        Tensor::new(K::reshape(self.primitive, new_dims.into()))
    }

    /// Squeeze the tensor along the given dimension, removing the specified dimension
    /// of size one, and effectively reducing the rank of the tensor by one.
    ///
    /// # Arguments
    ///
    /// - `dim`: The dimension to be squeezed. Supports negative indexing.
    ///
    /// # Type Parameters
    ///
    ///  - `D2`: The resulting number of dimensions in the squeezed tensor.
    ///
    /// # Panics
    ///
    /// Panics if the axis is invalid, its size differs from 1, or `D2` differs from
    /// the resulting positive rank.
    ///
    /// # Returns
    ///
    /// A new `Tensor<D2, K>` instance with the specified dimension removed.
    ///
    /// # Example
    ///
    /// ```rust
    ///
    /// use burn_tensor::{Tensor, Shape};
    ///
    /// let device = Default::default();
    /// // Create a 3D tensor with dimensions [3, 1, 3]
    /// let tensor = Tensor::<3>::from_data(
    ///     [[[3.0, 4.9, 2.0]], [[2.0, 1.9, 3.0]], [[4.0, 5.9, 8.0]]],
    ///     &device,
    /// );
    ///
    /// // Squeeze the dimension 1.
    /// // The resulting tensor will have dimensions [3, 3].
    /// let squeezed = tensor.squeeze_dim::<2>(1);
    /// println!("{squeezed}");
    /// ```
    pub fn squeeze_dim<const D2: usize>(self, dim: impl AsIndex) -> Tensor<D2, K> {
        let mut shape = self.shape();
        let dim = unwrap_dim_index(dim.try_dim_index(shape.len()), "Squeeze");
        check!(TensorCheck::squeeze(dim, &shape));
        shape.remove(dim);
        check!(TensorCheck::squeeze_dims_len(Some(D2), shape.len()));
        Tensor::new(K::reshape(self.primitive, shape))
    }

    /// Removes the selected singleton dimensions. An empty list selects all singleton
    /// dimensions. Negative indices count from the end of the original shape.
    ///
    /// # Panics
    ///
    /// Panics if an axis is invalid, a selected dimension has size other than one,
    /// or the resulting rank is zero or differs from `D2`.
    ///
    /// # Example
    ///
    /// ```rust
    ///
    /// use burn_tensor::{Tensor, Shape};
    ///
    /// let device = Default::default();
    /// // Create a 4D tensor with dimensions [2, 1, 4, 1]
    /// let tensor = Tensor::<4>::ones(Shape::new([2, 1, 4, 1]), &device);
    ///
    /// // Squeeze the dimensions 1 and 3.
    /// // The resulting tensor will have dimensions [2, 4].
    /// let squeezed: Tensor<2> = tensor.squeeze_dims(&[1, 3]);
    /// println!("{squeezed}");
    /// ```
    pub fn squeeze_dims<const D2: usize>(self, dims: &[impl AsIndex]) -> Tensor<D2, K> {
        let current_dims = self.shape();
        let mut dim_indices: Vec<usize>;

        // Check if dims is empty, if yes then assign dim_indices all single-dimensional entries
        if dims.is_empty() {
            dim_indices = current_dims
                .iter()
                .enumerate()
                .filter_map(|(index, &dim)| if dim == 1 { Some(index) } else { None })
                .collect();
        } else {
            dim_indices = dims
                .iter()
                .map(|dim| unwrap_dim_index(dim.try_dim_index(D), "Squeeze"))
                .collect();
        }

        // Sort indices and remove duplicates
        dim_indices.sort_unstable();
        dim_indices.dedup();

        // Make sure squeeze_dims doesn't result in a tensor with < 1 dimensions
        check!(TensorCheck::squeeze_dims_input(&dim_indices, &current_dims));

        // Calculate new dimensions
        let mut new_dims = Vec::new();
        for (index, &dim_size) in current_dims.iter().enumerate() {
            // Exclude the dimension if it's explicitly marked for squeezing
            if dim_indices.contains(&index) {
                check!(TensorCheck::squeeze(index, &current_dims));
                continue;
            }
            new_dims.push(dim_size);
        }

        // Check that after squeezing, we still respect the D2 size
        check!(TensorCheck::squeeze_dims_len(Some(D2), new_dims.len()));

        Tensor::new(K::reshape(self.primitive, new_dims.into()))
    }

    /// Unsqueeze the current tensor. Create new leading dimensions to fit the given size.
    ///
    /// # Type Parameters
    ///
    ///  - `D2`: The resulting number of dimensions in the unsqueezed tensor.
    ///
    /// # Panics
    ///
    /// If the output size `D2` is smaller than the current number of dimensions.
    ///
    /// # Returns
    ///
    /// A new `Tensor<D2, K>` instance with the specified dimensions added.
    ///
    /// # Example
    ///
    /// ```rust
    /// use burn_tensor::{Tensor, Shape};
    ///
    /// let device = Default::default();
    /// // Create a 2D tensor with dimensions [3, 3]
    /// let tensor = Tensor::<2>::ones(Shape::new([3, 3]), &device);
    /// // Unsqueeze the tensor up to 4 dimensions.
    /// // The resulting tensor will have dimensions [1, 1, 3, 3].
    /// let unsqueezed = tensor.unsqueeze::<4>();
    /// println!("{unsqueezed}");
    /// ```
    pub fn unsqueeze<const D2: usize>(self) -> Tensor<D2, K> {
        check!(TensorCheck::unsqueeze(D, D2));

        let mut dims = [1; D2];
        let num_ones = D2 - D;
        let shape = self.shape();

        dims[num_ones..(D + num_ones)].copy_from_slice(&shape[..D]);

        let shape = Shape::new(dims);
        self.reshape(shape)
    }

    /// Creates a new tensor with a dimension of size one inserted at the specified position.
    ///
    /// Negative dimensions are counted from the end of the valid insertion positions.
    ///
    /// # Example
    ///
    /// ```rust
    /// use burn_tensor::{Tensor, Shape};
    ///
    /// let device = Default::default();
    /// // Create a 2D tensor with dimensions [3, 3]
    /// let tensor = Tensor::<2>::ones(Shape::new([3, 3]), &device);
    /// // Unsqueeze the dimension 1.
    /// // The resulting tensor will have dimensions [3, 1, 3].
    /// let unsqueezed: Tensor<3> = tensor.unsqueeze_dim(1);
    /// println!("{unsqueezed}");
    /// ```
    pub fn unsqueeze_dim<const D2: usize>(self, dim: impl AsIndex) -> Tensor<D2, K> {
        let dim = unwrap_dim_index(dim.try_dim_index(D + 1), "Unsqueeze");
        check!(TensorCheck::unsqueeze_dim(D, D2, dim));

        let mut dims = [1; D2];
        let shape = self.shape();

        dims[0..dim].copy_from_slice(&shape[0..dim]);

        if dim < D {
            dims[dim] = 1;
            dims[(dim + 1)..(D + 1)].copy_from_slice(&shape[dim..]);
        } else {
            dims[dim] = 1;
        }

        let shape = Shape::new(dims);
        self.reshape(shape)
    }

    /// Creates a new tensor with added dimensions of size one inserted at the specified indices.
    /// The indices can be negative, in which case they are counted from the last to the first dimension.
    /// the axes can contain duplicates, in which case the number of dimensions inserted at the index
    /// is the number of duplicates.
    /// # Example
    ///
    /// ```rust
    /// use burn_tensor::{Tensor, Shape};
    ///
    /// let device = Default::default();
    /// // Create a 3D tensor with dimensions [3, 4, 5]
    /// let tensor = Tensor::<3>::ones(Shape::new([3, 4, 5]), &device);
    /// // Unsqueeze the leading dimension (0) once and the trailing dimension (-1) twice.
    /// // The resulting tensor will have dimensions [1, 3, 4, 5, 1, 1].
    /// let unsqueezed: Tensor<6> = tensor.unsqueeze_dims(&[0, -1, -1]);
    /// println!("{unsqueezed}");
    /// ```
    pub fn unsqueeze_dims<const D2: usize>(self, axes: &[impl AsIndex]) -> Tensor<D2, K> {
        let mut new_dims = [1; D2];
        let old_dims = self.shape();
        //for checking if the dimension is in the acceptable range

        //part 1: convert the negative indices to positive
        let mut neg_offset = D2;
        let mut dim_indices = axes
            .iter()
            .map(|d| {
                let d = d.as_index();
                // check if the dimension is in the acceptable range
                check!(TensorCheck::unsqueeze_dims(D2, d));
                (if d < 0 {
                    neg_offset -= 1; // handle multiple negative indices (decrease dim value in reverse)
                    d + neg_offset as isize + 1
                } else {
                    d
                }) as usize
            })
            .collect::<Vec<usize>>();

        //sort the indices
        dim_indices.sort_unstable();

        // Per the documented semantics, duplicate axes mean "insert N dims at that index".
        // After sorting, N insertions at position `i` logically occupy positions
        // `i, i+1, ..., i+N-1` in the output, so bump each duplicate to the next slot.
        // Example: sorted `[0, 0, 3]` becomes `[0, 1, 3]`, matching the intent of
        // "two 1s starting at index 0, plus one 1 at index 3".
        for i in 1..dim_indices.len() {
            if dim_indices[i] <= dim_indices[i - 1] {
                dim_indices[i] = dim_indices[i - 1] + 1;
            }
        }

        // Re-validate after normalization: bumping duplicates forward can push the
        // last index past `D2 - 1` (e.g. `[2, 2]` targeting rank 3 normalizes to
        // `[2, 3]`). The per-axis check above only runs on pre-normalization values,
        // so we re-check here to surface a clear `TensorCheck` error instead of
        // letting the copy loop panic on an out-of-bounds `old_dims` read.
        for &dim_index in &dim_indices {
            check!(TensorCheck::unsqueeze_dims(D2, dim_index as isize));
        }

        // Loop over the entries/indices of the `new_dims` array.
        // When the current entry should be 1 from the unsqueeze operation, simply increment
        // the index for `dims_indices` to account for "adding" its entry to `new_dims`.
        // Otherwise, the dim from the current entry of `old_dims` should be copied to `new_dims`.
        let mut dim_indices_curr_idx = 0;
        let mut old_dims_curr_idx = 0;
        for new_dims_curr_idx in 0..D2 {
            // If all indices in `dim_indices` have been processed, then
            // simply copy all the remaining dims from `old_dims` to `new_dims`
            if dim_indices_curr_idx == dim_indices.len() {
                new_dims[new_dims_curr_idx..].copy_from_slice(&old_dims[old_dims_curr_idx..]);
                break;
            }

            if new_dims_curr_idx == dim_indices[dim_indices_curr_idx] {
                dim_indices_curr_idx += 1;
            } else {
                new_dims[new_dims_curr_idx] = old_dims[old_dims_curr_idx];
                old_dims_curr_idx += 1;
            }
        }

        //lastly, create the shape and reshape
        let shape = Shape::new(new_dims);
        self.reshape(shape)
    }

    /// Roll operation along a specific dimension; wrapping around the elements.
    ///
    /// ## Parameters
    ///
    /// - `shift`: The roll extent; supports negative values and wraps around.
    /// - `dim`: The dimension to roll; supports negative indexing.
    ///
    /// ## Returns
    ///
    /// A new tensor with the specified dimension rolled by the given shift amount.
    pub fn roll_dim<Shift, Dim>(self, shift: Shift, dim: Dim) -> Self
    where
        Shift: AsIndex,
        Dim: AsIndex,
    {
        let dim = unwrap_dim_index(dim.try_dim_index(D), "Roll");
        let size = self.shape()[dim];
        if size == 0 {
            // If the dimension is empty, return the tensor as is.
            return self;
        }

        let shift = wrap_index(shift, size);
        if shift == 0 {
            // If the shift is zero, return the tensor as is.
            return self;
        }

        self.unchecked_roll_dim(shift, dim)
    }

    /// Internal implementation of `roll_dim` that does not canonicalize dimensions or shifts.
    ///
    /// ## Parameters
    ///
    /// - `shift`: The number of positions to shift; must be (0 < shift < size).
    /// - `dim`: The dimension to roll; must be a valid index for the tensor's shape.
    ///
    /// ## Returns
    ///
    /// A new tensor with the specified dimension rolled by the given shift amount.
    #[inline(always)]
    fn unchecked_roll_dim(self, shift: usize, dim: usize) -> Self {
        #[cfg(debug_assertions)]
        {
            let size = self.shape()[dim];
            assert!(
                0 < shift && shift < size,
                "Expected: 0 < shift < size: found shift={shift}, size={size}",
            );
            assert!(
                dim < self.shape().num_dims(),
                "Expected: dim < num_dims: found dim={dim}, num_dims={size}",
            );
        }

        let split = self.shape()[dim] - shift;
        Tensor::cat(
            vec![
                self.clone().slice_dim(dim, split..),
                self.slice_dim(dim, ..split),
            ],
            dim,
        )
    }

    /// Roll operation.
    ///
    /// Note: unlike ``pytorch``, `dims` and `shifts` must have the same length.
    ///
    /// A given `dim` may be rolled multiple times, and the shifts will be applied sequentially.
    ///
    /// ## Parameters
    ///
    /// - `shifts`: A slice of shifts corresponding to each dimension;
    ///   supports negative values and wraps around.
    /// - `dims`: A slice of dimensions to roll; supports negative indexing.
    ///
    /// ## Returns
    ///
    /// A new tensor with the specified dimensions rolled by the given shifts.
    pub fn roll<Shift, Dim>(self, shifts: &[Shift], dims: &[Dim]) -> Self
    where
        Shift: AsIndex,
        Dim: AsIndex,
    {
        assert_eq!(
            dims.len(),
            shifts.len(),
            "Dimensions and shifts must align; found dims={dims:#?}, shifts={shifts:#?}",
        );

        // This is a fair amount of complexity, which could be replaced
        // by a simple canonicalization of `dims` and wrapping of `shifts`.
        // The work is done here to ensure that any roll operation
        // which could be a no-op is a no-op; simplifying the accounting
        // needed by backend-specific implementations of the inner roll op.

        let item_count = dims.len();

        let shape = self.shape();

        // Accumulate the effective shifts for each dimension.
        let mut accumulated_shifts: Vec<isize> = vec![0; shape.len()];
        for i in 0..item_count {
            let dim = unwrap_dim_index(dims[i].try_dim_index(D), "Roll");
            accumulated_shifts[dim] += shifts[i].as_index();
        }

        // Do this after we've checked the validity of `dims` and `shifts`.
        if self.shape().num_elements() == 0 {
            // If the tensor is empty, return it as is.
            return self;
        }

        // Wrap the accumulated shifts, and filter out empty dimensions.
        let mut effective_dims: Vec<usize> = Vec::with_capacity(item_count);
        let mut effective_shifts: Vec<usize> = Vec::with_capacity(item_count);
        for dim in 0..shape.len() {
            // `wrap_index` should inline, and has a fast-exit path for zero shifts.
            let shift = wrap_index(accumulated_shifts[dim], shape[dim]);
            if shift == 0 {
                continue;
            }

            effective_dims.push(dim);
            effective_shifts.push(shift);
        }

        // If no shifts are needed, return the original tensor.
        if effective_shifts.is_empty() {
            return self;
        }

        // At this point:
        // - `dims` contains the effective dimensions to roll, in index order,
        // - `shifts` contains the effective usize shifts for each dimension.
        // - Every shift is non-zero, and less than the size of the corresponding dimension.
        self.unchecked_roll(&effective_shifts, &effective_dims)
    }

    /// `roll` internal implementation.
    ///
    /// ## Parameters
    ///
    /// - `shifts`: A slice of shifts corresponding to each dimension;
    ///   must be non-empty, the same length as `dims`, and all ``1..<size>``.
    /// - `dims`: A slice of dimensions to roll; must be non-empty;
    ///   the same length as `shifts`, and must not contain repeats.
    ///
    /// ## Panics
    ///
    /// Panics if the shifts and dimensions do not align, or if dimensions contain repeats.
    ///
    /// ## Returns
    ///
    /// A new tensor with the specified dimensions rolled by the given shifts.
    #[inline(always)]
    fn unchecked_roll(self, shifts: &[usize], dims: &[usize]) -> Self {
        #[cfg(debug_assertions)]
        {
            assert!(!shifts.is_empty());
            assert_eq!(
                shifts.len(),
                dims.len(),
                "Shifts and dimensions must align; found {} shifts and {} dims",
                shifts.len(),
                dims.len()
            );

            let mut unique_dims = dims.to_vec();
            unique_dims.dedup();

            assert_eq!(
                unique_dims.len(),
                dims.len(),
                "Dimensions must not contain repeats; found {} unique dims and {} total dims",
                unique_dims.len(),
                dims.len()
            )
        }

        let x = self.unchecked_roll_dim(shifts[0], dims[0]);

        if dims.len() == 1 {
            x
        } else {
            x.unchecked_roll(&shifts[1..], &dims[1..])
        }
    }

    /// Returns a tensor containing the elements selected from the given slices.
    ///
    /// This method provides flexible tensor slicing with support for various range types,
    /// negative indices, and stepped slicing. The method accepts both single slices and
    /// arrays of slices, with the [`s!`] macro providing convenient syntax for complex patterns.
    ///
    /// # Arguments
    ///
    /// * `slices` - Can be:
    ///   - A single range for 1D slicing (e.g., `0..5`, `..`, `2..`)
    ///   - An array of ranges (e.g., `[0..2, 1..4]`)
    ///   - The [`s!`] macro output for advanced slicing with steps
    ///   - a `&Vec<Slice>` or `&[Slice]`
    ///
    /// # Behavior
    ///
    /// - Supports partial and full slicing in any number of dimensions
    /// - Handles negative indices by wrapping from the end (-1 is the last element)
    /// - Automatically clamps ranges that exceed tensor dimensions
    /// - Supports stepped slicing for selecting every nth element
    /// - Negative steps reverse the selection order
    ///
    /// # Panics
    ///
    /// - If the number of slices exceeds the tensor's dimensions
    /// - If a range is descending (e.g., 2..1) or empty (e.g., 1..1) without negative step
    /// - If a step is zero
    ///
    /// # Examples
    ///
    /// ```rust
    /// use burn_tensor::{Tensor, Shape, s};
    ///
    /// let device = Default::default();
    ///
    /// // Single dimension slicing - no brackets needed!
    /// let tensor = Tensor::<1, burn_tensor::Int>::arange(0..10, &device);
    /// let slice = tensor.clone().slice(2..8);  // Simple range
    /// assert_eq!(slice.try_into_vec_as::<i32>().unwrap(), vec![2, 3, 4, 5, 6, 7]);
    ///
    /// // Using s! macro for single dimension with step
    /// let slice = tensor.clone().slice(s![0..10;2]);  // Every 2nd element
    /// assert_eq!(slice.try_into_vec_as::<i32>().unwrap(), vec![0, 2, 4, 6, 8]);
    ///
    /// // Reverse a dimension with negative step
    /// let slice = tensor.slice(s![..;-1]);  // Reverse entire tensor
    /// assert_eq!(slice.try_into_vec_as::<i32>().unwrap(), vec![9, 8, 7, 6, 5, 4, 3, 2, 1, 0]);
    ///
    /// // Multi-dimensional slicing
    /// let tensor = Tensor::<2>::ones(Shape::new([4, 6]), &device);
    ///
    /// // Array syntax for simple ranges
    /// let slice = tensor.clone().slice([1..3, 2..5]);
    /// assert_eq!(slice.dims(), [2, 3]);
    ///
    /// // Advanced multi-dimensional with s! macro
    /// let slice = tensor.clone().slice(s![0..4;2, ..;-1]);  // Every 2nd row, reverse columns
    /// assert_eq!(slice.dims(), [2, 6]);
    ///
    /// // Complex 3D example with mixed slice types
    /// let tensor = Tensor::<3>::ones(Shape::new([4, 6, 8]), &device);
    /// let slice = tensor.slice(s![1..3, ..;2, -3..]);  // Rows 1-2, every 2nd col, last 3 depth
    /// assert_eq!(slice.dims(), [2, 3, 3]);
    ///
    /// // Using negative indices
    /// let tensor = Tensor::<2>::ones(Shape::new([4, 6]), &device);
    /// let slice = tensor.slice(s![-2.., ..-1]);  // Last 2 rows, all but last column
    /// assert_eq!(slice.dims(), [2, 5]);
    /// ```
    ///
    /// # See Also
    ///
    /// - [`s!`] - The recommended macro for creating complex slice specifications
    /// - [`slice_assign`](Self::slice_assign) - Assign values to a slice
    /// - [`slice_fill`](Self::slice_fill) - Fill a slice with a constant value
    /// - [`slice_dim`](Self::slice_dim) - Slice a single dimension
    ///
    /// [`s!`]: crate::s!
    pub fn slice<S>(self, slices: S) -> Self
    where
        S: SliceArg,
    {
        let shape = self.shape();
        let slices = slices.into_slices(&shape);

        // Validate slices
        check!(TensorCheck::slice(&shape, &slices));

        // Calculate output shape and check for empty slices
        let mut output_dims = shape.clone();
        for (dim, slice) in slices.iter().enumerate() {
            output_dims[dim] = slice.output_size(shape[dim]);
        }

        // Return empty tensor if any dimension is 0 (empty slice)
        if output_dims.contains(&0) {
            return Self::new(K::empty(output_dims, &self.device(), self.creation_dtype()));
        }
        Self::new(K::slice(self.primitive, &slices))
    }

    /// Assigns values to a slice of the tensor and returns the updated tensor.
    ///
    /// This method supports advanced slicing with steps, including negative steps for reverse
    /// assignment. Like `slice`, it accepts both single slices and arrays, with the [`s!`] macro
    /// providing powerful syntax for complex patterns.
    ///
    /// # Arguments
    ///
    /// * `slices` - Slice specification (same format as `slice` method)
    /// * `values` - Tensor with values to assign (must match slice dimensions)
    ///
    /// # Panics
    ///
    /// - If slices exceed tensor dimensions
    /// - If values dimensions don't match the selected slice shape
    /// - If a step is zero
    ///
    /// # Examples
    ///
    /// ```rust
    /// use burn_tensor::{Tensor, s};
    ///
    /// let device = Default::default();
    ///
    /// // Simple assignment to a sub-region
    /// let mut tensor = Tensor::<2>::zeros([4, 6], &device);
    /// let values = Tensor::<2>::ones([2, 3], &device);
    /// tensor = tensor.slice_assign([1..3, 2..5], values);
    /// // Now tensor[1..3, 2..5] contains ones
    ///
    /// // Single dimension assignment with step
    /// let mut tensor = Tensor::<1>::zeros([10], &device);
    /// let values = Tensor::<1>::ones([5], &device);
    /// tensor = tensor.slice_assign(s![0..10;2], values);
    /// // Now every 2nd element is 1: [1, 0, 1, 0, 1, 0, 1, 0, 1, 0]
    ///
    /// // Reverse assignment with negative step
    /// let mut tensor = Tensor::<1>::from_data([0.0, 1.0, 2.0, 3.0, 4.0], &device);
    /// let values = Tensor::<1>::from_data([10.0, 11.0, 12.0, 13.0, 14.0], &device);
    /// tensor = tensor.slice_assign(s![..;-1], values);
    /// // Assigns in reverse: [14, 13, 12, 11, 10]
    ///
    /// // Complex multi-dimensional assignment
    /// let mut tensor = Tensor::<3>::zeros([4, 6, 8], &device);
    /// let values = Tensor::<3>::ones([2, 3, 3], &device);
    /// tensor = tensor.slice_assign(s![0..4;2, ..;2, -3..], values);
    /// // Assigns to every 2nd row, every 2nd column, last 3 in depth
    ///
    /// // Mixed syntax example
    /// let mut tensor = Tensor::<2>::zeros([8, 8], &device);
    /// let pattern = Tensor::<2>::ones([4, 4], &device);
    /// tensor = tensor.slice_assign(s![..;2, ..;2], pattern);
    /// // Creates a checkerboard pattern with ones
    /// ```
    ///
    /// # See Also
    ///
    /// - [`s!`] - The recommended macro for creating complex slice specifications
    /// - [`slice`](Self::slice) - Extract a slice from a tensor
    /// - [`slice_fill`](Self::slice_fill) - Fill a slice with a constant value
    ///
    /// [`s!`]: crate::s!
    pub fn slice_assign<S>(self, slices: S, values: Self) -> Self
    where
        S: SliceArg,
    {
        let shape = self.shape();
        let slices = slices.into_slices(&shape);

        // Check if any slice produces 0 elements (empty assignment).
        // Empty assignments are no-ops and would cause issues in backend implementations.
        let is_empty_assignment = slices
            .iter()
            .enumerate()
            .any(|(i, slice)| slice.output_size(shape[i]) == 0);

        if is_empty_assignment {
            return self;
        }

        check!(TensorCheck::slice_assign(&shape, &values.shape(), &slices));

        Self::new(K::slice_assign(self.primitive, &slices, values.primitive))
    }

    /// Fills a slice of the tensor with a constant value and returns the updated tensor.
    ///
    /// Like other slice methods, accepts both single slices and arrays. However, this method
    /// currently **does not support stepped slicing** - use [`slice_assign`](Self::slice_assign)
    /// with a constant tensor for stepped patterns.
    ///
    /// # Arguments
    ///
    /// * `slices` - Slice specification (same format as `slice` method, but no steps)
    /// * `value` - The value to fill the slice with
    ///
    /// # Panics
    ///
    /// - If slices exceed tensor dimensions
    /// - If any slice has a step != 1 (not yet supported)
    ///
    /// # Examples
    ///
    /// ```rust
    /// use burn_tensor::{Tensor, s};
    ///
    /// let device = Default::default();
    ///
    /// // Simple fill for a single dimension
    /// let mut tensor = Tensor::<1>::zeros([10], &device);
    /// tensor = tensor.slice_fill(2..5, 1.0);
    /// // Now tensor is [0, 0, 1, 1, 1, 0, 0, 0, 0, 0]
    ///
    /// // Multi-dimensional fill
    /// let mut tensor = Tensor::<2>::zeros([4, 6], &device);
    /// tensor = tensor.slice_fill([1..3, 2..5], -1.0);
    /// // Fills the rectangle at rows 1-2, columns 2-4 with -1
    ///
    /// // Using negative indices
    /// let mut tensor = Tensor::<1>::zeros([10], &device);
    /// tensor = tensor.slice_fill(-3.., 2.0);
    /// // Fills the last 3 elements with 2.0
    ///
    /// // Complex multi-dimensional example
    /// let mut tensor = Tensor::<3>::ones([4, 6, 8], &device);
    /// tensor = tensor.slice_fill(s![1..3, .., -2..], 0.0);
    /// // Sets rows 1-2, all columns, last 2 in depth to 0
    ///
    /// // Stepped slicing is supported
    /// let mut tensor = Tensor::<1>::zeros([10], &device);
    /// tensor = tensor.slice_fill(s![0..10;2], 1.0);
    /// // Now every 2nd element is 1: [1, 0, 1, 0, 1, 0, 1, 0, 1, 0]
    /// ```
    ///
    /// # See Also
    ///
    /// - [`s!`] - The macro for creating slice specifications with steps
    /// - [`slice`](Self::slice) - Extract a slice from a tensor
    /// - [`slice_assign`](Self::slice_assign) - Assign tensor values to a slice
    ///
    /// [`s!`]: crate::s!
    pub fn slice_fill<S, E: Element>(self, slices: S, value: E) -> Self
    where
        S: SliceArg,
    {
        let shape = self.shape();
        let slices = slices.into_slices(&shape);

        check!(TensorCheck::slice(&shape, &slices));

        let slice_shape = shape.slice(&slices).unwrap();
        let value = Tensor::<1, K>::from_data([value], (&self.device(), self.dtype()));
        let value = value.expand(slice_shape);
        self.slice_assign(&slices, value)
    }

    /// Returns a new tensor with the specified dimension sliced.
    ///
    /// # Arguments
    ///
    /// * `dim`: The dimension to slice. Supports negative indexing.
    /// * `slice`: The slice specification for the dimension. Can be a range (e.g., `2..5`),
    ///   slice with step (via `s!` macro, e.g., `s![0..10;2]`), or any type that implements `Into<Slice>`.
    ///
    /// # Returns
    ///
    /// A new tensor with the specified dimension sliced.
    ///
    /// # Panics
    ///
    /// If the slice is out of bounds for the specified dimension.
    ///
    /// # Examples
    ///
    /// ```rust
    /// # use burn_tensor::{Tensor, s};
    /// #
    /// # fn example() {
    /// #     let device = Default::default();
    ///     let tensor = Tensor::<3>::zeros([3, 4, 5], &device);
    ///
    ///     // Simple range slicing
    ///     let sliced = tensor.clone().slice_dim(1, 1..3);
    ///     assert_eq!(sliced.shape().as_slice(), [3, 2, 5]);
    ///
    ///     // Slicing with step - take every 2nd element
    ///     let sliced = tensor.clone().slice_dim(2, s![0..5;2]);
    ///     assert_eq!(sliced.shape().as_slice(), [3, 4, 3]); // Takes indices 0, 2, 4
    ///
    ///     // Reverse slicing with negative step
    ///     let sliced = tensor.clone().slice_dim(1, s![..;-1]);
    ///     assert_eq!(sliced.shape().as_slice(), [3, 4, 5]); // Reverses dimension 1
    ///
    ///     // Select from index 2 with step 3
    ///     let sliced = tensor.clone().slice_dim(0, s![2..;3]);
    ///     assert_eq!(sliced.shape().as_slice(), [1, 4, 5]); // Takes only index 2
    ///
    ///     // Select single index (reduces dimension to size 1)
    ///     let sliced = tensor.slice_dim(0, 1);
    ///     assert_eq!(sliced.shape().as_slice(), [1, 4, 5]);
    /// # }
    /// ```
    ///
    /// # See Also
    ///
    /// - [`slice`](Self::slice) - Slice multiple dimensions simultaneously
    /// - [`s!`] - The macro for creating complex slice specifications
    ///
    /// [`s!`]: crate::s!
    pub fn slice_dim<S>(self, dim: impl AsIndex, slice: S) -> Self
    where
        S: Into<Slice>,
    {
        let dim = unwrap_dim_index(dim.try_dim_index(D), "Slice");
        let slice: Slice = slice.into();

        let mut slices = vec![Slice::full(); D];
        slices[dim] = slice;

        self.slice(&slices)
    }

    /// Returns a new tensor selecting a dimension index, and then squeezing that dim.
    ///
    /// This is defined as equivalent to `t.slice_dim(dim, index).squeeze_dim::<D2>(dim)`
    ///
    /// # Arguments
    /// * `dim`: The dimension to slice. Supports negative indexing.
    /// * `index`: the dimension index. Supports negative indexing.
    ///
    /// # Example
    /// ```rust
    /// use burn_tensor::{Tensor, TensorData, s};
    ///
    /// let device = Default::default();
    /// let tensor = Tensor::<2>::from_data(
    ///     [
    ///         [1.0, 2.0, 3.0],
    ///         [4.0, 5.0, 6.0],
    ///     ],
    ///     &device,
    /// );
    ///
    /// let row1 : Tensor<1> = tensor.clone().select_dim(0, 1);
    /// row1
    ///     .to_data()
    ///     .assert_eq(&TensorData::from([4.0, 5.0, 6.0]), false);
    ///
    /// let col1 : Tensor<1> = tensor.clone().select_dim(1, 1);
    /// col1
    ///     .to_data()
    ///     .assert_eq(&TensorData::from([2.0, 5.0]), false);
    /// ```
    pub fn select_dim<const D2: usize>(
        self,
        dim: impl AsIndex,
        index: impl AsIndex,
    ) -> Tensor<D2, K> {
        let index = index.as_index();
        self.slice_dim(dim, index).squeeze_dim(dim)
    }

    /// Returns the device of the current tensor.
    pub fn device(&self) -> Device {
        let device = K::device(&self.primitive);
        #[cfg(all(feature = "capture", feature = "std"))]
        let device = crate::inference::trace::device(device);
        device
    }

    /// Moves the tensor to the target device's compute resource.
    ///
    /// Boolean values and storage dtype are preserved when the destination supports that storage.
    /// Otherwise, boolean tensors use the destination's configured bool storage dtype.
    ///
    /// This operation preserves the tensor's autodiff association and gradient-checkpointing
    /// strategy; the target device's autodiff configuration isn't applied. Tensors newly created
    /// on a device inherit its configuration, while tensors moved to that device retain their
    /// existing one. Change it explicitly with [`autodiff`](Tensor::autodiff),
    /// [`without_autodiff`](Tensor::without_autodiff), or
    /// `Tensor::with_gradient_checkpointing_strategy`.
    ///
    /// For tracked floating-point tensors, `to_device` is a recorded operation, including when
    /// the target is the current device. Its output is a non-leaf tensor and cannot retain its
    /// own gradient: calling `require_grad()` on it panics. To create a new leaf on the destination,
    /// use `tensor.to_device(device).detach().require_grad()`, which severs the source connection.
    /// Supported transfers between compute backends preserve the graph connection; backward
    /// transfers gradients to the original source device.
    /// Distributed backward currently requires every distributed parameter to use the same
    /// backend as the loss. Incompatible graphs panic before synchronization or gradient
    /// computation begins.
    ///
    /// Transfers between different compute backends currently read values into host memory as
    /// [`TensorData`] and upload them to the destination backend. This also applies to gradients
    /// transferred during backward and can incur synchronization and data-copy overhead.
    ///
    /// # Panics
    ///
    /// Panics when the backend doesn't support the requested transfer, including transfers to a
    /// capture device with autodiff enabled.
    #[must_use]
    pub fn to_device(self, device: &Device) -> Self {
        let source = self.device();
        #[cfg(all(feature = "capture", feature = "autodiff", feature = "std"))]
        if source.is_autodiff()
            && source == *device
            && matches!(
                self.primitive.as_dispatch().kind.concrete(),
                burn_dispatch::DispatchTensorKind::Capture(_)
            )
        {
            if burn_dispatch::Dispatch::is_tracked(self.primitive.as_dispatch()) {
                // Even an identity transfer creates a non-leaf on the tape.
                return Self::new(K::to_device(self.primitive, device));
            }
            // A layer can align its running statistics to the input device. Symbolic tensors
            // already in this training scope stay there without a cross-backend transfer.
            return self;
        }
        let target_device = device.clone().with_autodiff_context_from(&source);
        Self::new(K::to_device(self.primitive, &target_device))
    }

    /// Select tensor elements along the given dimension corresponding to the given indices.
    ///
    /// # Arguments
    ///
    /// * `dim` - The dimension to select from. Supports negative indexing.
    /// * `indices` - The indices of the elements to select.
    ///
    /// # Example
    ///
    /// ```rust
    /// use burn_tensor::{Tensor, Int};
    ///
    /// let device = Default::default();
    /// let tensor = Tensor::<2>::from_data([[1.0, -2.0, 3.0], [4.0, 5.0, 6.0]], &device);
    /// let indices = Tensor::<1, Int>::from_data([0], &device);
    /// let tensor = tensor.select(0, indices);
    /// println!("{tensor}");
    /// //  [[1.0, -2.0, 3.0]]
    /// ```
    pub fn select(self, dim: impl AsIndex, indices: Tensor<1, Int>) -> Self {
        let dim = unwrap_dim_index(dim.try_dim_index(D), "Select");
        Self::new(K::select(self.primitive, dim, indices.primitive))
    }

    /// Assign the selected elements along the given dimension corresponding to the given indices
    /// from the value tensor to the original tensor using the requested update operation.
    ///
    /// # Note
    /// - `IndexingUpdateOp::Add` accumulates values at the selected positions (`+=`).
    /// - `IndexingUpdateOp::Assign` replaces values at the selected positions (`=`), when
    ///   supported by the backend.
    /// - `IndexingUpdateOp::Mul` multiplies values at the selected positions (`*=`), when
    ///   supported by the backend.
    /// - For booleans, `Add` and `Max` are logical or, and `Mul` and `Min` are logical and.
    ///
    /// When `indices` contains duplicate entries, behavior varies by operation:
    /// - For `Add`, accumulation is supported, though results may be non-deterministic on GPU
    ///   backends.
    /// - For `Assign`, duplicate indices result in undefined behavior for both the forward result
    ///   and the backward gradients.
    /// - For `Mul`, duplicate indices are multiplied in an unspecified order and backward
    ///   gradients are undefined.
    /// - For `Min` and `Max`, duplicate indices are reduced to the minimum/maximum over all
    ///   contributions, but the backward gradients are undefined.
    ///
    /// For deterministic results and correct gradient calculation across all operations,
    /// `indices` should contain unique entries.
    ///
    /// # Arguments
    ///
    /// * `dim` - The dimension along which to select. Supports negative indexing.
    /// * `indices` - The indices to select from the tensor.
    /// * `values` - The values to assign to the selected indices.
    /// * `update` - The operation used to update the existing values at the indexed positions.
    ///
    /// # Example
    ///
    /// Example using a 3D tensor:
    ///
    /// With `IndexingUpdateOp::Add`:
    ///
    /// `input[indices[i], j, k] += values[i, j, k]; // dim = 0`
    /// `input[i, indices[j], k] += values[i, j, k]; // dim = 1`
    /// `input[i, j, indices[k]] += values[i, j, k]; // dim = 2`
    ///
    /// With `IndexingUpdateOp::Assign`, when supported by the backend, the same indexed locations
    /// are replaced instead:
    ///
    /// `input[indices[i], j, k] = values[i, j, k]; // dim = 0`
    /// `input[i, indices[j], k] = values[i, j, k]; // dim = 1`
    /// `input[i, j, indices[k]] = values[i, j, k]; // dim = 2`
    ///
    /// With `IndexingUpdateOp::Mul`, when supported by the backend, the selected values are
    /// multiplied instead:
    ///
    /// `input[indices[i], j, k] *= values[i, j, k]; // dim = 0`
    /// `input[i, indices[j], k] *= values[i, j, k]; // dim = 1`
    /// `input[i, j, indices[k]] *= values[i, j, k]; // dim = 2`
    ///
    /// # Warning
    ///
    /// Not all backends have runtime bound checks for the indices, so make sure they are valid.
    /// Otherwise, out of bounds indices could lead to unexpected results instead of panicking.
    ///
    /// # Panics
    /// If the backend doesn't support the requested update operation.
    pub fn select_assign(
        self,
        dim: impl AsIndex,
        indices: Tensor<1, Int>,
        values: Tensor<D, K>,
        update: IndexingUpdateOp,
    ) -> Self {
        let dim = unwrap_dim_index(dim.try_dim_index(D), "Select Assign");
        check!(TensorCheck::select_assign(
            D,
            dim,
            &indices.shape(),
            &values.shape()
        ));

        Self::new(K::select_assign(
            self.primitive,
            dim,
            indices.primitive,
            values.primitive,
            update,
        ))
    }

    /// Update the given tensor with the value tensor where the mask is true.
    ///
    /// This is similar to [mask_fill](Tensor::mask_fill), however the value is a tensor instead of
    /// a scalar.
    ///
    /// # Panics
    ///
    /// Panics if the input, mask, and value cannot be broadcast to a common shape.
    ///
    /// # Example
    ///
    /// ```rust
    /// use burn_tensor::{Tensor, Shape, Bool};
    ///
    /// let device = Default::default();
    /// let tensor = Tensor::<2>::from_data([[1.0, -2.0, 3.0], [5.0, 9.0, 6.0]], &device);
    /// let mask = Tensor::<2, Bool>::from_data([[true, false, true], [false, true, false]], &device);
    /// let value = Tensor::<2>::from_data([[2.0, 3.0, 4.0], [1.0, 2.0, 3.0]], &device);
    /// let tensor = tensor.mask_where(mask, value);
    /// println!("{tensor}");
    /// // [[2.0, -2.0, 4.0], [5.0, 2.0, 6.0]]
    /// ```
    pub fn mask_where(self, mask: Tensor<D, Bool>, value: Self) -> Self {
        check!(TensorCheck::mask_where(
            &self.shape(),
            &mask.shape(),
            &value.shape()
        ));
        Self::new(K::mask_where(
            self.primitive,
            mask.primitive,
            value.primitive,
        ))
    }

    /// Update the given tensor with the value where the mask is true.
    ///
    /// This is similar to [mask_where](Tensor::mask_where), however the value is a scalar instead of
    /// a tensor.
    ///
    /// # Panics
    ///
    /// Panics if the input and mask cannot be broadcast to a common shape.
    ///
    /// # Example
    ///
    /// ```rust
    /// use burn_tensor::{Tensor, Shape, Bool};
    ///
    /// let device = Default::default();
    /// let tensor = Tensor::<2>::from_data([[1.0, -2.0, 3.0], [5.0, 9.0, 6.0]], &device);
    /// let mask = Tensor::<2, Bool>::from_data([[true, false, true], [false, true, false]], &device);
    /// let tensor = tensor.mask_fill(mask, 3.0);
    /// println!("{tensor}");
    /// // [[3.0, -2.0, 3.0], [5.0, 3.0, 6.0]]
    /// ```
    pub fn mask_fill<E: ElementConversion>(self, mask: Tensor<D, Bool>, value: E) -> Self {
        check!(TensorCheck::Ok.binary_ops_ew_shape("Mask Fill", &self.shape(), &mask.shape()));
        let value = Scalar::new(value, &self.dtype());
        Self::new(K::mask_fill(self.primitive, mask.primitive, value))
    }

    /// Selects the elements of the tensor where `mask` is `true`, returned as a 1D tensor in the
    /// order of the flattened input tensor.
    ///
    /// The mask must have the same shape as the tensor. Unlike `torch.masked_select`, the mask is
    /// not broadcast against the tensor.
    ///
    /// # Notes
    ///
    /// The number of selected elements is data-dependent, so this synchronizes with the device,
    /// consistent with [`argwhere`](Tensor::argwhere) and [`nonzero`](Tensor::nonzero). On backends
    /// without a native implementation, this reads the entire mask back to the host and computes
    /// the indices on the CPU; on lazy backends, it also forces the execution of pending
    /// operations.
    ///
    /// This makes each call a synchronization point between the host and the device: prefer
    /// calling it once on final results (e.g. filtering predictions) rather than inside
    /// performance-critical loops.
    ///
    /// On an autodiff backend, gradients flow back to the selected elements; positions where
    /// `mask` is `false` receive a zero gradient.
    ///
    /// # Panics
    ///
    /// - If `mask` does not have the same shape as the tensor.
    /// - If the mask data cannot be read synchronously (e.g. on wasm); use
    ///   [`mask_select_async`](Tensor::mask_select_async) instead.
    ///
    /// # Example
    ///
    /// ```rust
    /// use burn_tensor::{Tensor, Bool};
    ///
    /// let device = Default::default();
    /// let tensor = Tensor::<2>::from_data([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], &device);
    /// let mask = Tensor::<2, Bool>::from_data([[true, false, true], [false, true, false]], &device);
    /// let selected = tensor.mask_select(mask);
    /// println!("{selected}");
    /// // [1.0, 3.0, 5.0]
    /// ```
    pub fn mask_select(self, mask: Tensor<D, Bool>) -> Tensor<1, K> {
        crate::try_read_sync(self.mask_select_async(mask)).expect(
            "Failed to read tensor data synchronously. Try using mask_select_async instead.",
        )
    }

    /// Selects the elements of the tensor where `mask` is `true`, returned as a 1D tensor in the
    /// order of the flattened input tensor.
    ///
    /// Asynchronous version of [`mask_select`](Tensor::mask_select), for backends where the
    /// mask cannot be read synchronously (e.g. wasm). The synchronization cost remains; only the
    /// waiting is non-blocking.
    ///
    /// # Panics
    ///
    /// If `mask` does not have the same shape as the tensor.
    pub async fn mask_select_async(self, mask: Tensor<D, Bool>) -> Tensor<1, K> {
        check!(TensorCheck::mask_shape(
            "Mask Select",
            &self.shape(),
            &mask.shape()
        ));
        Tensor::new(K::mask_select(self.primitive, mask.primitive).await)
    }

    /// Replaces elements where `mask` is `true` with consecutive values from `source`
    /// in the same row-major order as [`mask_select`](Self::mask_select).
    /// The output keeps the input shape and all unselected values.
    ///
    /// The mask must have the same shape as the input and `source` must contain exactly
    /// one element per `true` entry. All three tensors must be on the same device.
    /// Quantized tensors are dequantized before assignment, and the input and source
    /// dtypes must match after dequantization.
    ///
    /// On an autodiff backend, gradients flow to `source` at selected positions and to
    /// the input everywhere else.
    ///
    /// Computing the indices synchronizes with the device and may read the entire mask
    /// back to the host. This operation does not support graph capture.
    ///
    /// # Panics
    ///
    /// Panics if the input requirements are violated, no supported integer dtype can
    /// index the flattened input, or the mask cannot be read synchronously (e.g. on
    /// wasm). For asynchronous reads, use [`mask_scatter_async`](Self::mask_scatter_async).
    ///
    /// # Example
    ///
    /// ```rust
    /// use burn_tensor::{Bool, Tensor};
    ///
    /// let tensor = Tensor::<1>::from([1., 2., 3., 4.]);
    /// let mask = Tensor::<1, Bool>::from([false, true, true, false]);
    /// let source = Tensor::<1>::from([10., 20.]);
    /// let output = tensor.mask_scatter(mask, source);
    /// // [1., 10., 20., 4.]
    /// ```
    pub fn mask_scatter(self, mask: Tensor<D, Bool>, source: Tensor<1, K>) -> Self {
        crate::try_read_sync(self.mask_scatter_async(mask, source)).expect(
            "Failed to read tensor data synchronously. Try using mask_scatter_async instead.",
        )
    }

    /// Asynchronous version of [`mask_scatter`](Self::mask_scatter) for backends where
    /// the mask cannot be read synchronously (e.g. wasm). The same input requirements
    /// apply, and the result and gradients are identical.
    ///
    /// Reading the mask still synchronizes with the device and may copy the entire mask
    /// to the host. This operation does not support graph capture.
    ///
    /// # Panics
    ///
    /// Panics if the input requirements are violated or no supported integer dtype
    /// can index the flattened input.
    pub async fn mask_scatter_async(self, mask: Tensor<D, Bool>, source: Tensor<1, K>) -> Self {
        check!(TensorCheck::mask_scatter(&self, &mask, &source));
        let shape = self.shape();
        let flat_shape = [shape.num_elements()];
        let indices = mask.reshape(flat_shape).flat_indices().await;
        let count = indices.dims()[0];
        check!(TensorCheck::mask_scatter_source(source.len(), count));

        // A packed axis may no longer exist after flattening.
        let flat = Self::new(self.primitive.dequantize()).reshape(flat_shape);
        let output = if count == 0 {
            // scatter_nd rejects empty indices. Keep the empty source in the autodiff graph.
            flat.scatter(0, indices.squeeze_dim(1), source, IndexingUpdateOp::Assign)
        } else {
            flat.scatter_nd(indices, source, IndexingUpdateOp::Assign)
        };
        output.reshape(shape)
    }

    /// Gather tensor elements corresponding to the given indices from the specified dim.
    /// The dimension supports negative indexing.
    ///
    /// Example using a 3D tensor:
    ///
    /// `output[i, j, k] = input[indices[i, j, k], j, k]; // dim = 0`
    /// `output[i, j, k] = input[i, indices[i, j, k], k]; // dim = 1`
    /// `output[i, j, k] = input[i, j, indices[i, j, k]]; // dim = 2`
    ///
    /// # Notes
    ///
    /// The index tensor must not be larger than the original tensor on any dimension except the
    /// specified dim (`indices.shape[d] <= tensor.shape[d]` for `d != dim`), like PyTorch's
    /// `gather`. The output has the shape of the index tensor.
    ///
    /// # Warning
    /// Not all backends have runtime bound checks for the indices, so make sure they are valid.
    /// Otherwise, out of bounds indices could lead to unexpected results instead of panicking.
    pub fn gather(self, dim: impl AsIndex, indices: Tensor<D, Int>) -> Self {
        let dim = unwrap_dim_index(dim.try_dim_index(D), "Gather");
        check!(TensorCheck::gather(dim, &self.shape(), &indices.shape()));

        Self::new(K::gather(dim, self.primitive, indices.primitive))
    }

    /// Assign the gathered elements corresponding to the given indices along the specified dimension
    /// from the value tensor to the original tensor using the requested update operation.
    ///
    /// Example using a 3D tensor:
    ///
    /// With `IndexingUpdateOp::Add`:
    ///
    /// `input[indices[i, j, k], j, k] += values[i, j, k]; // dim = 0`
    /// `input[i, indices[i, j, k], k] += values[i, j, k]; // dim = 1`
    /// `input[i, j, indices[i, j, k]] += values[i, j, k]; // dim = 2`
    ///
    /// With `IndexingUpdateOp::Assign`, when supported by the backend, the same indexed locations
    /// are replaced instead:
    ///
    /// `input[indices[i, j, k], j, k] = values[i, j, k]; // dim = 0`
    /// `input[i, indices[i, j, k], k] = values[i, j, k]; // dim = 1`
    /// `input[i, j, indices[i, j, k]] = values[i, j, k]; // dim = 2`
    ///
    /// With `IndexingUpdateOp::Mul`, when supported by the backend, the indexed values are
    /// multiplied instead:
    ///
    /// `input[indices[i, j, k], j, k] *= values[i, j, k]; // dim = 0`
    /// `input[i, indices[i, j, k], k] *= values[i, j, k]; // dim = 1`
    /// `input[i, j, indices[i, j, k]] *= values[i, j, k]; // dim = 2`
    ///
    /// # Arguments
    /// * `dim` - The axis along which to scatter elements. Supports negative indexing.
    /// * `indices` - The indices of the elements to scatter.
    /// * `values` - The values to scatter into the tensor.
    /// * `update` - The operation used to update the existing values at the indexed positions.
    ///
    /// # Notes
    ///
    /// The index tensor must not be larger than the original tensor on any dimension except the
    /// specified one (`indices.shape[d] <= tensor.shape[d]` for `d != dim`), like PyTorch's
    /// `scatter`; only the positions it covers are updated. The value and index tensors must
    /// have the same shape.
    ///
    /// For booleans, `Add` and `Max` are logical or, and `Mul` and `Min` are logical and.
    ///
    /// When `indices` contains duplicate entries, behavior varies by operation:
    /// - For `Add`, accumulation is supported, though results may be non-deterministic on GPU
    ///   backends.
    /// - For `Assign`, duplicate indices result in undefined behavior for both the forward result
    ///   and the backward gradients.
    /// - For `Mul`, duplicate indices are multiplied in an unspecified order and backward
    ///   gradients are undefined.
    /// - For `Min` and `Max`, duplicate indices are reduced to the minimum/maximum over all
    ///   contributions, but the backward gradients are undefined.
    ///
    /// For deterministic results and correct gradient calculation across all operations,
    /// `indices` should contain unique entries.
    ///
    /// Other references to the input tensor will not be modified by this operation.
    ///
    /// # Warning
    /// Not all backends have runtime bound checks for the indices, so make sure they are valid.
    /// Otherwise, out of bounds indices could lead to unexpected results instead of panicking.
    ///
    /// # Panics
    /// If the backend doesn't support the requested update operation.
    pub fn scatter(
        self,
        dim: impl AsIndex,
        indices: Tensor<D, Int>,
        values: Self,
        update: IndexingUpdateOp,
    ) -> Self {
        let dim = unwrap_dim_index(dim.try_dim_index(D), "Scatter");
        check!(TensorCheck::scatter(
            dim,
            &self.shape(),
            &indices.shape(),
            &values.shape()
        ));

        Self::new(K::scatter(
            dim,
            self.primitive,
            indices.primitive,
            values.primitive,
            update,
        ))
    }

    /// Multi-dimensional scatter: update the tensor at locations given by `indices` using the specified `update` operation.
    ///
    /// The size of `indices`'s last axis (call it `K`) indexes the leading `K` dims of `self`;
    /// the batch shape `indices.shape[0..M-1]` is preserved. `values` has shape
    /// `indices.shape[0..M-1] ++ self.shape[K..D]`. Constraints: `K <= D` and `M >= 1`.
    ///
    /// # Arguments
    /// * `indices` - The indices of the elements to scatter.
    /// * `values` - The values to scatter into the tensor.
    /// * `update` - The operation used to update the existing values at the indexed positions (e.g., add).
    ///
    /// # Note
    ///
    /// For booleans, `Add` and `Max` are logical or, and `Mul` and `Min` are logical and.
    ///
    /// When `indices` contains duplicate entries, behavior varies by operation:
    /// - For `Add`, every update contributes to the result. On GPUs the order of addition
    ///   may vary, which can affect floating-point rounding.
    /// - For other operations (`Assign`, `Mul`, `Min`, `Max`), duplicate indices result in
    ///   undefined behavior for both the forward result and the backward gradients.
    ///
    /// For deterministic results and correct gradient calculation across all operations,
    /// `indices` should contain unique entries.
    ///
    /// # Warning
    ///
    /// Not all backends have runtime bound checks for the indices, so make sure they are valid.
    /// Otherwise, out of bounds indices could lead to unexpected results instead of panicking.
    pub fn scatter_nd<const M: usize, const DV: usize>(
        self,
        indices: Tensor<M, Int>,
        values: Tensor<DV, K>,
        update: IndexingUpdateOp,
    ) -> Self {
        check!(TensorCheck::scatter_nd(
            &self.shape(),
            &indices.shape(),
            &values.shape()
        ));
        Self::new(K::scatter_nd(
            self.primitive,
            indices.primitive,
            values.primitive,
            update,
        ))
    }

    /// Multi-dimensional gather: collect slices from `self` at multi-index locations
    /// specified by `indices`.
    ///
    /// The size of `indices`'s last axis (call it `K`) indexes the leading `K` dims of `self`;
    /// the batch shape `indices.shape[0..M-1]` is preserved. The output has shape
    /// `indices.shape[0..M-1] ++ self.shape[K..D]`. Constraints: `K <= D` and `M >= 1`.
    ///
    /// # Warning
    ///
    /// Not all backends have runtime bound checks for the indices, so make sure they are valid.
    /// Otherwise, out of bounds indices could lead to unexpected results instead of panicking.
    pub fn gather_nd<const M: usize, const DV: usize>(
        self,
        indices: Tensor<M, Int>,
    ) -> Tensor<DV, K> {
        check!(TensorCheck::gather_nd(D, &indices.shape(), DV));
        Tensor::new(K::gather_nd(self.primitive, indices.primitive))
    }

    /// Converts the data of the current tensor.
    ///
    /// # Note
    ///
    /// For better performance, prefer using a [Transaction](crate::Transaction) when reading multiple
    /// tensors at once. This may improve laziness, especially if executed on a different
    /// thread in native environments.
    ///
    /// # Returns
    ///
    /// The tensor data.
    ///
    /// # Panics
    ///
    /// Panics if the backend fails to read the tensor data or the platform doesn't support
    /// synchronous readback.
    #[track_caller]
    pub fn into_data(self) -> TensorData {
        self.try_into_data().expect(
            "Error while reading data: use `try_into_data` instead to catch the error at runtime",
        )
    }

    /// Converts the data of the current tensor and returns any error that might have occurred since the
    /// last time the device was synchronized.
    ///
    /// # Note
    ///
    /// For better performance, prefer using a [Transaction](crate::Transaction) when reading multiple
    /// tensors at once. This may improve laziness, especially if executed on a different
    /// thread in native environments.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to read the tensor data.
    ///
    /// # Panics
    ///
    /// Panics if the platform doesn't support synchronous readback.
    pub fn try_into_data(self) -> Result<TensorData, ExecutionError> {
        try_into_data_sync_impl(self.primitive, K::KIND)
    }

    /// Converts the data of the current tensor.
    ///
    /// # Note
    ///
    /// For better performance, prefer using a [Transaction](crate::Transaction) when reading multiple
    /// tensors at once. This may improve laziness, especially if executed on a different
    /// thread in native environments.
    ///
    /// # Returns
    ///
    /// The tensor data.
    ///
    /// # Panics
    ///
    /// Panics if the backend fails to read the tensor data or the platform doesn't support
    /// synchronous readback.
    #[track_caller]
    pub fn to_data(&self) -> TensorData {
        self.try_to_data().expect(
            "Error while reading data: use `try_to_data` instead to catch the error at runtime",
        )
    }

    /// Converts the data of the current tensor.
    ///
    /// # Note
    ///
    /// For better performance, prefer using a [Transaction](crate::Transaction) when reading multiple
    /// tensors at once. This may improve laziness, especially if executed on a different
    /// thread in native environments.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to read the tensor data.
    ///
    /// # Panics
    ///
    /// Panics if the platform doesn't support synchronous readback.
    pub fn try_to_data(&self) -> Result<TensorData, ExecutionError> {
        self.clone().try_into_data()
    }

    /// Submits an asynchronous read of this tensor and returns a future resolving to its data.
    ///
    /// # Guarantees
    ///
    /// - The backend read is started on this call before the returned future is polled.
    pub fn into_data_async(
        self,
    ) -> impl Future<Output = Result<TensorData, ExecutionError>> + Send {
        into_data_async_impl(self.primitive, K::KIND)
    }

    /// Submits an asynchronous read of this tensor without consuming it and returns a future
    /// resolving to its data.
    ///
    /// # Guarantees
    ///
    /// - The backend read is started on this call before the returned future is polled.
    pub fn to_data_async(&self) -> impl Future<Output = Result<TensorData, ExecutionError>> + Send {
        into_data_async_impl(self.primitive.clone(), K::KIND)
    }

    /// Copies the tensor data to host memory and converts it to the dtype represented by `E`.
    ///
    /// The conversion is a no-op if the dtype is the same as the current dtype.
    ///
    /// See: [`Tensor::try_to_data_as`].
    ///
    /// # Returns
    /// A `TensorData` with dtype `E::dtype()`.
    ///
    /// # Panics
    ///
    /// Panics if synchronous readback isn't supported, tensor execution or storage access fails,
    /// or the data can't be converted to `E`.
    #[track_caller]
    pub fn to_data_as<E: Element>(&self) -> TensorData {
        self.try_to_data_as::<E>()
            .unwrap_or_else(|err| panic!("Failed to read tensor data: {err}"))
    }

    /// Copies the tensor data to host memory and converts it to the dtype represented by `E`.
    ///
    /// By contract, this will yield the same result as
    /// `tensor.try_to_data()?.try_cast_as::<E>()`.
    ///
    /// The conversion is a no-op if the dtype is the same as the current dtype.
    ///
    /// # Errors
    ///
    /// Returns an error if tensor execution or storage access fails, or the data can't be
    /// converted to `E`.
    ///
    /// # Panics
    ///
    /// Panics if the platform doesn't support synchronous readback.
    pub fn try_to_data_as<E: Element>(&self) -> Result<TensorData, TensorReadError> {
        Ok(self.try_to_data()?.try_cast_as::<E>()?)
    }

    /// Copies the tensor data to a host [`Vec<E>`], converting the dtype when necessary.
    ///
    /// By contract, this will yield the same result as
    /// `tensor.try_to_data_as::<E>()?.try_to_vec::<E>()`.
    ///
    /// # Errors
    ///
    /// Returns an error if tensor execution or storage access fails, or the data can't be
    /// converted to `E`.
    ///
    /// # Panics
    ///
    /// Panics if the platform doesn't support synchronous readback.
    pub fn try_to_vec_as<E: Element>(&self) -> Result<Vec<E>, TensorReadError> {
        Ok(self.try_to_data_as::<E>()?.try_to_vec()?)
    }

    /// Copies the tensor data to host memory and converts it to `dtype`.
    ///
    /// The conversion is a no-op if the dtype is the same as the current dtype.
    ///
    /// See: [`Tensor::try_to_data_dtype`].
    ///
    /// # Returns
    /// A `TensorData` with the requested `dtype`.
    ///
    /// # Panics
    ///
    /// Panics if synchronous readback isn't supported, tensor execution or storage access fails,
    /// or the data can't be converted to `dtype`.
    #[track_caller]
    pub fn to_data_dtype(&self, dtype: DType) -> TensorData {
        self.try_to_data_dtype(dtype)
            .unwrap_or_else(|err| panic!("Failed to read tensor data as {dtype:?}: {err}"))
    }

    /// Copies the tensor data to host memory and converts it to `dtype`.
    ///
    /// By contract, this will yield the same result as
    /// `tensor.try_to_data()?.try_cast(dtype)`.
    ///
    /// The conversion is a no-op if the dtype is the same as the current dtype.
    ///
    /// # Errors
    ///
    /// Returns an error if tensor execution or storage access fails, or the data can't be
    /// converted to `dtype`.
    ///
    /// # Panics
    ///
    /// Panics if the platform doesn't support synchronous readback.
    pub fn try_to_data_dtype(&self, dtype: DType) -> Result<TensorData, TensorReadError> {
        Ok(self.try_to_data()?.try_cast(dtype)?)
    }

    /// Reads the tensor data into host memory and converts it to the dtype represented by `E`.
    ///
    /// The conversion is a no-op if the dtype is the same as the current dtype.
    ///
    /// See: [`Tensor::try_into_data_as`].
    ///
    /// # Returns
    /// A `TensorData` with dtype `E::dtype()`.
    ///
    /// # Panics
    ///
    /// Panics if synchronous readback isn't supported, tensor execution or storage access fails,
    /// or the data can't be converted to `E`.
    #[track_caller]
    pub fn into_data_as<E: Element>(self) -> TensorData {
        self.try_into_data_as::<E>()
            .unwrap_or_else(|err| panic!("Failed to read tensor data: {err}"))
    }

    /// Reads the tensor data into host memory and converts it to the dtype represented by `E`.
    ///
    /// By contract, this will yield the same result as
    /// `tensor.try_into_data()?.try_cast_as::<E>()`.
    ///
    /// The conversion is a no-op if the dtype is the same as the current dtype.
    ///
    /// # Errors
    ///
    /// Returns an error if tensor execution or storage access fails, or the data can't be
    /// converted to `E`.
    ///
    /// # Panics
    ///
    /// Panics if the platform doesn't support synchronous readback.
    pub fn try_into_data_as<E: Element>(self) -> Result<TensorData, TensorReadError> {
        Ok(self.try_into_data()?.try_cast_as::<E>()?)
    }

    /// Reads the tensor data into a host [`Vec<E>`], converting the dtype when necessary.
    ///
    /// By contract, this will yield the same result as
    /// `tensor.try_into_data_as::<E>()?.try_into_vec::<E>()`.
    ///
    /// # Errors
    ///
    /// Returns an error if tensor execution or storage access fails, or the data can't be
    /// converted to `E`.
    ///
    /// # Panics
    ///
    /// Panics if the platform doesn't support synchronous readback.
    pub fn try_into_vec_as<E: Element>(self) -> Result<Vec<E>, TensorReadError> {
        Ok(self.try_into_data_as::<E>()?.try_into_vec::<E>()?)
    }

    /// Reads the tensor data into host memory and converts it to `dtype`.
    ///
    /// The conversion is a no-op if the dtype is the same as the current dtype.
    ///
    /// See: [`Tensor::try_into_data_dtype`].
    ///
    /// # Returns
    /// A `TensorData` with the requested `dtype`.
    ///
    /// # Panics
    ///
    /// Panics if synchronous readback isn't supported, tensor execution or storage access fails,
    /// or the data can't be converted to `dtype`.
    #[track_caller]
    pub fn into_data_dtype(self, dtype: DType) -> TensorData {
        self.try_into_data_dtype(dtype)
            .unwrap_or_else(|err| panic!("Failed to read tensor data as {dtype:?}: {err}"))
    }

    /// Reads the tensor data into host memory and converts it to `dtype`.
    ///
    /// By contract, this will yield the same result as
    /// `tensor.try_into_data()?.try_cast(dtype)`.
    ///
    /// The conversion is a no-op if the dtype is the same as the current dtype.
    ///
    /// # Errors
    ///
    /// Returns an error if tensor execution or storage access fails, or the data can't be
    /// converted to `dtype`.
    ///
    /// # Panics
    ///
    /// Panics if the platform doesn't support synchronous readback.
    pub fn try_into_data_dtype(self, dtype: DType) -> Result<TensorData, TensorReadError> {
        Ok(self.try_into_data()?.try_cast(dtype)?)
    }

    /// Create a tensor from the given data on the given device.
    ///
    /// For `Float` and `Int` tensors, the dtype follows the
    /// [creation options](TensorCreationOptions). Without an explicit `dtype`, it defaults to the
    /// [device settings](crate::DeviceSettings), so `Int` tensors created from `i64` data use the
    /// device's default int dtype unless a dtype is passed explicitly. `Bool` tensors always use
    /// the device's default bool storage.
    ///
    /// # Example
    ///
    /// ```rust
    /// use burn_tensor::{DType, Int, Tensor, TensorData};
    ///
    /// let device = Default::default();
    /// let data = TensorData::new(vec![1i64, 2], [2]);
    ///
    /// // The device's default int dtype is used (I32 on Flex), not the data dtype.
    /// let tensor = Tensor::<1, Int>::from_data(data.clone(), &device);
    ///
    /// // Pass the dtype explicitly to create an I64 tensor from the same data.
    /// let tensor = Tensor::<1, Int>::from_data(data, (&device, DType::I64));
    /// ```
    pub fn from_data<T>(data: T, options: impl Into<TensorCreationOptions>) -> Self
    where
        T: Into<TensorData>,
    {
        let data = data.into();
        check!(TensorCheck::creation_ops(
            Some(D),
            "From Data",
            data.shape()
        ));

        // Use the given dtype when provided, otherwise default device dtype
        let opt = options.into();
        let dtype = opt.resolve_dtype::<K>();

        Self::new(K::from_data(data, &opt.device, dtype))
    }

    /// Repeat the tensor along the given dimension.
    ///
    /// The output tensor has the same shape, except along the given dimension.
    ///
    /// # Arguments
    /// - `dim`: The dimension to repeat. Supports negative indexing.
    /// - `times`: The number of times to repeat the tensor along the given dimension in the new tensor.
    ///
    /// # Returns
    ///
    /// A new tensor with the given dimension repeated `times` times.
    ///
    /// # Example
    ///
    /// ```rust
    /// use burn_tensor::Tensor;
    ///
    /// let device = Default::default();
    /// // Create a 2D tensor with dimensions [3, 2]
    /// let tensor = Tensor::<2>::from_data([[3.0, 4.9], [2.0, 1.9], [4.0, 5.9]], &device);
    ///
    /// // Repeat the tensor along the dimension 0 twice.
    /// // [[3.0, 4.9], [2.0, 1.9], [4.0, 5.9], [3.0, 4.9], [2.0, 1.9], [4.0, 5.9]]
    /// // The resulting tensor will have dimensions [6, 2].
    /// let repeated = tensor.repeat_dim(0, 2);
    /// println!("{repeated}");
    /// ```
    pub fn repeat_dim(self, dim: impl AsIndex, times: usize) -> Self {
        let dim = unwrap_dim_index(dim.try_dim_index(D), "Repeat");
        if times > 0 {
            Self::new(K::repeat_dim(self.primitive, dim, times))
        } else {
            let shape = self.shape().repeat(dim, times).unwrap();
            Self::new(K::empty(shape, &self.device(), self.creation_dtype()))
        }
    }

    /// Repeat the tensor along the given dimensions.
    /// # Arguments
    /// - `sizes`: Borrowed slice of the number of times to repeat each dimension.
    ///
    /// # Returns
    ///
    /// A new tensor with the given dimensions repeated `times` times.
    ///
    /// # Panics
    ///
    /// If `sizes` contains more elements than the number of dimensions.
    ///
    /// # Example
    ///
    /// ```rust
    ///
    /// use burn_tensor::Tensor;
    ///
    /// let device = Default::default();
    /// // Create a 2D tensor with dimensions [3, 2]
    /// let tensor = Tensor::<2>::from_data([[3.0, 4.9], [2.0, 1.9], [4.0, 5.9]], &device);
    ///
    /// // Repeat the tensor along the dimension 0 twice and the dimension 0 once.
    /// // [[3.0, 4.9], [2.0, 1.9], [4.0, 5.9], [3.0, 4.9], [2.0, 1.9], [4.0, 5.9]]
    /// // The resulting tensor will have dimensions [6, 2].
    /// let repeated = tensor.repeat(&[2, 1]);
    /// ```
    pub fn repeat(self, sizes: &[usize]) -> Self {
        if sizes.contains(&0) {
            let mut shape = self.shape();
            for (dim, &times) in sizes.iter().enumerate() {
                shape = shape.repeat(dim, times).unwrap();
            }

            return Self::new(K::empty(shape, &self.device(), self.creation_dtype()));
        }

        let mut tensor = self;
        for (dim, &times) in sizes.iter().enumerate() {
            if times > 1 {
                tensor = tensor.repeat_dim(dim, times);
            }
        }
        tensor
    }

    /// Applies element-wise equal comparison.
    ///
    /// # Returns
    /// A boolean tensor that is `true` where input is equal to `other` and `false` elsewhere.
    ///
    /// # Panics
    ///
    /// If the two tensors don't have the same shape.
    ///
    /// # Example
    ///
    /// ```rust
    /// use burn_tensor::Tensor;
    ///
    /// let device = Default::default();
    /// let t1 = Tensor::<2>::from_data([[2.0, 4.9], [2.0, 1.9], [4.0, 5.9]], &device);
    /// let t2 = Tensor::<2>::from_data([[3.0, 4.9], [2.0, 1.9], [4.0, 5.9]], &device);
    /// // Compare the elements of the two 2D tensors with dimensions [3, 2].
    /// // [[false, true], [true, true], [true, true]]
    /// let equal = t1.equal(t2);
    /// println!("{equal}");
    /// ```
    pub fn equal(self, other: Self) -> Tensor<D, Bool> {
        check!(TensorCheck::binary_ops_ew("Equal", &self, &other));
        Tensor::new(K::equal(self.primitive, other.primitive))
    }

    /// Applies element-wise non-equality comparison.
    ///
    /// # Returns
    /// A boolean tensor that is `true` where input is not equal to `other` and `false` elsewhere.
    ///
    /// # Panics
    ///
    /// If the two tensors don't have the same shape.
    ///
    /// # Example
    ///
    /// ```rust
    /// use burn_tensor::Tensor;
    ///
    /// let device = Default::default();
    /// let t1 = Tensor::<2>::from_data([[2.0, 4.9], [2.0, 1.9], [4.0, 5.9]], &device);
    /// let t2 = Tensor::<2>::from_data([[3.0, 4.9], [2.0, 1.9], [4.0, 5.9]], &device);
    /// // Compare the elements of the two 2D tensors for inequality.
    /// // [[true, false], [false, false], [false, false]]
    /// let not_equal = t1.not_equal(t2);
    /// println!("{not_equal}");
    /// ```
    pub fn not_equal(self, other: Self) -> Tensor<D, Bool> {
        check!(TensorCheck::binary_ops_ew("NotEqual", &self, &other));
        Tensor::new(K::not_equal(self.primitive, other.primitive))
    }

    /// Applies element wise equal comparison and returns a boolean tensor.
    ///
    /// # Arguments
    ///
    /// * `other` - The scalar to compare.
    ///
    /// # Example
    ///
    /// ```rust
    /// use burn_tensor::{Tensor, Shape};
    ///
    /// let device = Default::default();
    /// let tensor = Tensor::<2>::from_data([[1.0, -2.0, 3.0], [5.0, 9.0, 6.0]], &device);
    /// let tensor = tensor.equal_scalar(3.0);
    /// println!("{tensor}");
    /// // [[false, false, true], [false, false, false]]
    /// ```
    pub fn equal_scalar<E: Element>(self, other: E) -> Tensor<D, Bool> {
        let other = Scalar::new(other, &self.dtype());
        Tensor::new(K::equal_scalar(self.primitive, other))
    }

    /// Applies element wise non-equality comparison and returns a boolean tensor.
    ///
    /// # Arguments
    ///
    /// * `other` - The scalar to compare.
    ///
    /// # Example
    ///
    /// ```rust
    /// use burn_tensor::{Tensor, Shape};
    ///
    /// let device = Default::default();
    /// let tensor = Tensor::<2>::from_data([[1.0, -2.0, 3.0], [5.0, 9.0, 6.0]], &device);
    /// let tensor = tensor.not_equal_scalar(3.0);
    /// println!("{tensor}");
    /// // [[true, true, false], [true, true, true]]
    /// ```
    pub fn not_equal_scalar<E: Element>(self, other: E) -> Tensor<D, Bool> {
        let other = Scalar::new(other, &self.dtype());
        Tensor::new(K::not_equal_scalar(self.primitive, other))
    }

    /// Alias for [equal_scalar](Self::equal_scalar).
    pub fn equal_elem<E: Element>(self, other: E) -> Tensor<D, Bool> {
        self.equal_scalar(other)
    }

    /// Alias for [not_equal_scalar](Self::not_equal_scalar).
    pub fn not_equal_elem<E: Element>(self, other: E) -> Tensor<D, Bool> {
        self.not_equal_scalar(other)
    }

    /// Concatenates all tensors into a new one along the given dimension.
    /// The dimension supports negative indexing.
    ///
    /// # Panics
    ///
    /// - If `dim` is higher than the rank.
    /// - If `tensors` is an empty vector.
    /// - If all tensors don't have the same shape (the dimension `dim` is ignored).
    ///
    /// # Example
    ///
    /// ```rust
    /// use burn_tensor::Tensor;
    ///
    /// let device = Default::default();
    /// let t1 = Tensor::<2>::from_data([[3.0, 4.9, 2.0, 1.0], [2.0, 1.9, 3.0, 1.0]], &device);
    /// let t2 = Tensor::<2>::from_data([[4.0, 5.9, 8.0], [1.4, 5.8, 6.0]], &device);
    ///
    /// // Concatenate the two tensors with shapes [2, 4] and [2, 3] along the dimension 1.
    /// // [[3.0, 4.9, 2.0, 1.0, 4.0, 5.9, 8.0], [2.0, 1.9, 3.0, 1.0, 1.4, 5.8, 6.0]]
    /// // The resulting tensor will have shape [2, 7].
    /// let concat = Tensor::cat(vec![t1, t2], 1);
    /// println!("{concat}");
    /// ```
    pub fn cat(tensors: Vec<Self>, dim: impl AsIndex) -> Self {
        let dim = unwrap_dim_index(dim.try_dim_index(D), "Cat");
        check!(TensorCheck::cat(tensors.as_slice(), dim));

        // Filter out tensors with size 0 along the concatenation dimension.
        // Empty tensors don't contribute to the output and would cause issues
        // in backend implementations (e.g., division by zero in slice_assign).
        // Safety: TensorCheck::cat ensures tensors is non-empty
        let first_tensor = tensors.first().unwrap();
        let device = first_tensor.device();
        let dtype = first_tensor.creation_dtype();
        let mut shape = first_tensor.shape();

        let non_empty_primitives: Vec<_> = tensors
            .into_iter()
            .filter(|t| t.shape()[dim] > 0)
            .map(|t| t.primitive)
            .collect();

        // If all tensors were empty, return an empty tensor with size 0 on concat dim
        if non_empty_primitives.is_empty() {
            shape[dim] = 0;
            return Self::new(K::empty(shape, &device, dtype));
        }

        Self::new(K::cat(non_empty_primitives, dim))
    }

    /// Concatenates all tensors into a new one along a new dimension.
    /// The dimension supports negative indexing.
    ///
    /// # Panics
    ///
    /// - If all tensors don't have the same shape.
    /// - If the given dimension is outside the `D + 1` valid insertion positions.
    ///
    /// # Example
    ///
    /// ```rust
    /// use burn_tensor::Tensor;
    ///
    /// let device = Default::default();
    /// let t1 = Tensor::<2>::from_data([[3.0, 4.9, 2.0], [2.0, 1.9, 3.0]], &device);
    /// let t2 = Tensor::<2>::from_data([[4.0, 5.9, 8.0], [1.4, 5.8, 6.0]], &device);
    /// let t3 = Tensor::<2>::from_data([[4.0, 5.9, 8.0], [1.4, 5.8, 6.0]], &device);
    ///
    /// // Concatenate the three tensors with shape [2, 3] along a new dimension, 0.
    /// // [[[3.0, 4.9, 2.0], [2.0, 1.9, 3.0]],
    /// //  [[4.0, 5.9, 8.0], [1.4, 5.8, 6.0]],
    /// //  [[4.0, 5.9, 8.0], [1.4, 5.8, 6.0]]]
    /// // The resulting tensor will have shape [3, 2, 3].
    /// let stacked= Tensor::stack::<3>(vec![t1, t2, t3], 0);
    /// println!("{stacked}");
    /// ```
    pub fn stack<const D2: usize>(tensors: Vec<Tensor<D, K>>, dim: impl AsIndex) -> Tensor<D2, K> {
        let dim = unwrap_dim_index(dim.try_dim_index(D + 1), "Stack");
        check!(TensorCheck::stack(&tensors, dim, D2));
        let tensors = tensors.into_iter().map(|t| t.unsqueeze_dim(dim)).collect();
        Tensor::<D2, K>::cat(tensors, dim)
    }

    /// Iterate over slices of tensors alongside a given dimension.
    /// The dimension supports negative indexing.
    ///
    /// # Panics
    ///
    /// If given dimension is greater than or equal to tensor rank.
    ///
    /// # Returns
    ///
    /// A tensor iterator.
    ///
    /// # Example
    ///
    /// ```rust
    /// use burn_tensor::Tensor;
    ///  let device = Default::default();
    ///  let tensor = Tensor::<2>::from_data([[3.0, 4.9, 2.0], [2.0, 1.9, 3.0]], &device);
    ///  // Given a 2D tensor with dimensions [2, 3], iterate over slices of tensors along the dimension 0.
    ///  let iter = tensor.iter_dim(0);
    ///  for (i,tensor) in iter.enumerate() {
    ///    println!("Tensor {}: {}", i, tensor);
    ///    // Tensor 0: Tensor { data: [[3.0, 4.9, 2.0]], ... }
    ///    // Tensor 1: Tensor { data: [[2.0, 1.9, 3.0]], ... }
    /// }
    /// ```
    pub fn iter_dim(self, dim: impl AsIndex) -> DimIter<D, K> {
        let dim = unwrap_dim_index(dim.try_dim_index(D), "Iter Dim");
        DimIter::new(self, dim)
    }

    /// Returns a new tensor with the given dimension narrowed to the given range.
    /// The dimension supports negative indexing.
    ///
    /// # Panics
    ///
    /// - If the dimension is greater than the number of dimensions of the tensor.
    /// - If the given range exceeds the number of elements on the given dimension.
    ///
    /// # Returns
    ///
    /// A new tensor with the given dimension narrowed to the given range.
    ///
    /// # Example
    ///
    /// ```rust
    /// use burn_tensor::Tensor;
    ///
    /// let device = Default::default();
    /// // Create a 2D tensor with dimensions [4, 3]
    /// let tensor = Tensor::<2>::from_data(
    ///     [
    ///         [3.0, 4.9, 2.0],
    ///         [2.0, 1.9, 3.0],
    ///         [6.0, 1.5, 7.0],
    ///         [3.0, 4.9, 9.0],
    ///     ],
    ///     &device,
    /// );
    /// // Narrow the tensor along the dimension 0, keeping 3 elements starting from index 1.
    /// // [[2.0, 1.9, 3.0], [6.0, 1.5, 7.0], [3.0, 4.9, 9.0]]
    /// // The resulting tensor will have dimensions [3, 3].
    /// let narrowed = tensor.narrow(0, 1, 3);
    /// println!("{narrowed}");
    /// ```
    pub fn narrow(self, dim: impl AsIndex, start: usize, length: usize) -> Self {
        let dim = unwrap_dim_index(dim.try_dim_index(D), "Narrow");
        let dims = self.dims();
        check!(TensorCheck::narrow(&dims, dim, start, length));

        let ranges: [Range<usize>; D] = dims
            .iter()
            .enumerate()
            .map(|(i, d)| {
                if i == dim {
                    start..(start + length)
                } else {
                    0..*d
                }
            })
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();

        Self::slice(self, ranges)
    }

    /// Attempts to split the tensor into a specified number of chunks along a given dimension.
    /// The dimension supports negative indexing.
    /// May return less chunks than requested if the tensor size is not divisible by the number of chunks.
    ///
    /// When the given dimension is evenly divisible by the number of chunks, the chunks will be of equal size.
    /// Otherwise all chunks will be of equal size except for the last one.
    ///
    /// # Panics
    ///
    /// If the dimension is greater than the number of dimensions of the tensor.
    ///
    /// # Returns
    /// A vector of tensors.
    ///
    /// # Example
    ///
    /// ```rust
    /// use burn_tensor::Tensor;
    ///
    /// let device = Default::default();
    /// // Create a 2D tensor with dimensions [4, 3]
    /// let tensor = Tensor::<2>::from_data(
    ///     [
    ///         [3.0, 4.9, 2.0],
    ///         [2.0, 1.9, 3.0],
    ///         [6.0, 1.5, 7.0],
    ///         [3.0, 4.9, 9.0],
    ///     ],
    ///     &device,
    /// );
    /// // Split the tensor along the dimension 1 into 2 chunks.
    /// // The first chuck will have shape [4, 2]:
    /// // [[3.0, 4.9], [2.0, 1.9], [6.0, 1.5], [3.0, 4.9]]
    /// // The second chunk will have shape [4, 1]:
    /// // [[2.0], [3.0], [7.0], [9.0]]
    /// let chunks = tensor.chunk(2, 1);
    /// println!("{chunks:?}");
    /// ```
    pub fn chunk(self, chunks: usize, dim: impl AsIndex) -> Vec<Self> {
        let dim = unwrap_dim_index(dim.try_dim_index(D), "Chunk");
        let size = self.shape()[dim];
        if size < chunks {
            return (0..size)
                .map(|i| Self::narrow(self.clone(), dim, i, 1))
                .collect();
        }

        // Every chunk holds `ceil(size / chunks)` elements except the last one, which holds the
        // rest. When `chunks - 1` full chunks already cover the dimension (e.g. 6 elements into 4
        // chunks of 2), fewer chunks are returned rather than an empty or out-of-range one.
        self.split(size.div_ceil(chunks), dim)
    }

    /// Splits the tensor into chunks of a specified size along a given dimension.
    /// The dimension supports negative indexing.
    /// Each chunk is a view of the original tensor.
    ///
    /// If the tensor size along the given dimension is not divisible by `split_size`,
    /// then the last chunk will be smaller.
    ///
    /// # Panics
    ///
    /// If the specified dimension to split along is greater than the number of dimensions of the tensor.
    ///
    /// # Returns
    ///
    /// A vector of tensors.
    ///
    /// # Example
    /// ```rust
    /// use burn_tensor::Tensor;
    ///
    /// let device = Default::default();
    /// // Create a 1D tensor with 5 elements
    /// let tensor = Tensor::<1>::from_data([0.0, 1.0, 2.0, 3.0, 4.0], &device);
    /// // Split the tensor into chunks of size 2 along dimension 0
    /// let chunks = tensor.split(2, 0);
    /// // The result is a vector of tensors:
    /// // [Tensor([0.0, 1.0]), Tensor([2.0, 3.0]), Tensor([4.0])]
    /// println!("{:?}", chunks);
    /// ```
    pub fn split(self, split_size: usize, dim: impl AsIndex) -> Vec<Self> {
        let dim = unwrap_dim_index(dim.try_dim_index(D), "Split");
        check!(TensorCheck::split(&self.shape(), split_size, dim));
        let size = self.shape()[dim];
        let mut tensors = Vec::new();

        let mut start = 0;
        while start < size {
            let length = usize::min(split_size, size - start);
            tensors.push(Self::narrow(self.clone(), dim, start, length));
            start += length;
        }

        tensors
    }

    /// Splits the tensor into chunks with the specified sizes along a given dimension.
    /// The dimension supports negative indexing.
    /// Each chunk is a view of the original tensor.
    ///
    /// The sizes of the chunks are specified in the `split_sizes` vector. The sum of the sizes
    /// in `split_sizes` must equal the size of the tensor along the specified dimension.
    ///
    /// # Panics
    ///
    /// If the specified dimension to split along is greater than the number of dimensions of the tensor or
    /// if the sum of `dim_sizes` does not equal the size of the tensor along `dim`.
    ///
    /// # Returns
    ///
    /// A vector of tensors.
    ///
    /// # Example
    /// ```rust
    /// use burn_tensor::Tensor;
    ///
    /// let device = Default::default();
    /// // Create a 1D tensor with 5 elements
    /// let tensor = Tensor::<1>::from_data([0.0, 1.0, 2.0, 3.0, 4.0], &device);
    /// // Split the tensor into chunks with sizes [2, 3] along dimension 0
    /// let chunks = tensor.split_with_sizes(vec![2, 3], 0);
    /// // The result is a vector of tensors:
    /// // [Tensor([0.0, 1.0]), Tensor([2.0, 3.0, 4.0])]
    /// println!("{:?}", chunks);
    /// ```
    pub fn split_with_sizes(self, split_sizes: Vec<usize>, dim: impl AsIndex) -> Vec<Self> {
        let dim = unwrap_dim_index(dim.try_dim_index(D), "Split With Sizes");
        check!(TensorCheck::split_with_sizes(
            &self.shape(),
            &split_sizes,
            dim
        ));
        let mut tensors = Vec::new();

        let mut start = 0;
        for length in split_sizes {
            if length == 0 {
                continue;
            }
            tensors.push(Self::narrow(self.clone(), dim, start, length));
            start += length;
        }

        tensors
    }

    /// Tests if any element in the `tensor` evaluates to True.
    ///
    /// # Arguments
    ///
    /// * `tensor` - The tensor to test. All input tensor types (Float, Int, Bool) are supported.
    ///
    /// # Returns
    ///
    /// A boolean tensor `Tensor<1, Bool>` containing a single element, True if any element in the input tensor
    /// evaluates to True, False otherwise.
    ///
    /// # Example
    ///
    /// ```rust
    /// use burn_tensor::{Tensor, Bool};
    ///
    /// let device = Default::default();
    /// let tensor = Tensor::<2, Bool>::from_data([[true,false,true],[false,true,false]], &device);
    /// let tensor_two = Tensor::<2, Bool>::from_data([[false,false,false],[false,false,false]], &device);
    ///
    /// // Given a 2D tensor with dimensions [2, 3], test if any element in the tensor evaluates to True.
    /// let any_tensor = tensor.any();
    /// println!("{}", any_tensor);
    /// // Tensor { data: [true], ... }
    ///
    /// // Given a 2D tensor with dimensions [2, 3], test if any element in the tensor evaluates to True.
    /// let any_tensor_two = tensor_two.any();
    /// println!("{}", any_tensor_two);
    /// // Tensor { data: [false], ... }
    /// ```
    pub fn any(self) -> Tensor<1, Bool> {
        Tensor::new(K::any(self.primitive))
    }

    /// Tests if any element in the `tensor` evaluates to True along a given dimension `dim`.
    ///
    /// # Arguments
    ///
    /// * `tensor` - The tensor to test. All input tensor types (Float, Int, Bool) are supported.
    /// * `dim` - The axis along which to test. Supports negative indexing.
    ///
    /// # Returns
    ///
    /// A boolean tensor `Tensor<D, Bool>` with the same shape as input `tensor`, except in the `dim` axis
    /// where the size is 1. The elem in the `dim` axis is True if any element along this dim in the input
    /// evaluates to True, False otherwise.
    ///
    /// # Example
    ///
    /// ```rust
    /// use burn_tensor::{Tensor, Bool};
    ///
    /// let device = Default::default();
    /// let tensor =
    ///     Tensor::<2, Bool>::from_data([[true, false, false], [false, true, false]], &device);
    /// // Check if any element in the tensor evaluates to True along the dimension 1.
    /// // [[true], [true]],
    /// let any_dim = tensor.clone().any_dim(1);
    /// println!("{any_dim}");
    /// ```
    pub fn any_dim(self, dim: impl AsIndex) -> Tensor<D, Bool> {
        let dim = unwrap_dim_index(dim.try_dim_index(D), "Any");
        Tensor::new(K::any_dim(self.primitive, dim))
    }

    /// Tests if all elements in the `tensor` evaluate to True.
    ///
    /// # Arguments
    ///
    /// * `tensor` - The tensor to test. All input tensor types (Float, Int, Bool) are supported.
    ///
    /// # Returns
    ///
    /// A boolean tensor `Tensor<1, Bool>` with a single element, True if all elements in the input tensor
    /// evaluate to True, False otherwise.
    ///
    /// # Example
    ///
    /// ```rust
    /// use burn_tensor::{Tensor, Bool};
    ///
    /// let device = Default::default();
    /// let tensor =
    ///     Tensor::<2, Bool>::from_data([[true, false, true], [true, true, true]], &device);
    /// // Check if all elements in the tensor evaluate to True (which is not the case).
    /// // [false]
    /// let all = tensor.all();
    /// println!("{all}");
    /// ```
    pub fn all(self) -> Tensor<1, Bool> {
        Tensor::new(K::all(self.primitive))
    }

    /// Tests if all elements in the `tensor` evaluate to True along a given dimension `dim`.
    ///
    /// # Arguments
    ///
    /// * `tensor` - The tensor to test. All input tensor types (Float, Int, Bool) are supported.
    /// * `dim` - The axis along which to test. Supports negative indexing.
    ///
    /// # Returns
    ///
    /// A boolean tensor `Tensor<D, Bool>` with the same shape as input `tensor`, except in the `dim` axis
    /// where the size is 1. The elem in the `dim` axis is True if all elements along this dim in the input
    /// evaluates to True, False otherwise.
    ///
    /// # Example
    ///
    /// ```rust
    /// use burn_tensor::{Tensor, Bool};
    ///
    /// let device = Default::default();
    /// let tensor =
    ///     Tensor::<2, Bool>::from_data([[true, true, false], [true, true, true]], &device);
    /// // Check if all elements in the tensor evaluate to True along the dimension 1.
    /// // [[true, true, false]]
    /// let all_dim = tensor.clone().all_dim(0);
    /// println!("{all_dim}");
    /// ```
    pub fn all_dim(self, dim: impl AsIndex) -> Tensor<D, Bool> {
        let dim = unwrap_dim_index(dim.try_dim_index(D), "All");
        Tensor::new(K::all_dim(self.primitive, dim))
    }

    /// Convert the tensor into a scalar.
    ///
    /// # Panics
    ///
    /// - If the tensor doesn't have exactly one element.
    /// - If synchronous readback isn't supported or the backend fails to read the tensor data.
    /// - If the data can't be converted to `E`.
    ///
    /// # Returns
    ///
    /// The scalar value of the tensor.
    ///
    /// # Example
    ///
    /// ```rust
    /// use burn_tensor::Tensor;
    ///
    /// let device = Default::default();
    /// let tensor = Tensor::<2>::from_data([[3.0]], &device);
    /// // Convert the tensor with a single element into a scalar.
    /// let scalar: f32 = tensor.into_scalar();
    /// println!("{scalar}");
    /// ```
    #[track_caller]
    pub fn into_scalar<E: Element>(self) -> E {
        self.try_into_scalar::<E>().expect(
            "Error while reading data: use `try_into_scalar` instead to catch the error at runtime",
        )
    }

    /// Converts the tensor into a scalar and returns any error that occurred since the
    /// last time the device was synchronized.
    ///
    /// # Errors
    ///
    /// Returns an error if the tensor doesn't contain exactly one element, the backend fails to
    /// read its data, or the data can't be converted to `E`.
    ///
    /// # Panics
    ///
    /// Panics if the platform doesn't support synchronous readback.
    ///
    /// # Returns
    ///
    /// The scalar value of the tensor.
    pub fn try_into_scalar<E: Element>(self) -> Result<E, TensorReadError> {
        self.try_into_data()?.try_into_scalar()
    }

    /// Convert the tensor into a scalar asynchronously.
    ///
    /// # Panics
    ///
    /// Panics if the tensor doesn't contain exactly one element or its data can't be converted
    /// to `E`.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to read the tensor data.
    pub async fn into_scalar_async<E: Element>(self) -> Result<E, ExecutionError> {
        check!(TensorCheck::into_scalar(&self.shape()));
        let data = self.into_data_async().await?;
        Ok(data
            .try_into_scalar()
            .unwrap_or_else(|err| panic!("Failed to convert tensor data to a scalar: {err}")))
    }

    /// Try to convert the tensor into a scalar asynchronously.
    ///
    /// # Errors
    ///
    /// Returns an error if the tensor doesn't contain exactly one element, the backend fails to
    /// read its data, or the data can't be converted to `E`.
    pub async fn try_into_scalar_async<E: Element>(self) -> Result<E, TensorReadError> {
        self.into_data_async().await?.try_into_scalar()
    }

    /// Broadcast the tensor to the given shape.
    ///
    /// Only singleton dimensions can be expanded to a larger size. Other dimensions must have the same size
    /// (which can be inferred with `-1`).
    ///
    /// # Arguments
    ///
    /// * `shape` - The shape to broadcast the tensor to.
    ///   Can contain -1 for dimensions that should be inferred.
    ///   The number of elements in the shape must be greater or equal as
    ///   the number of dimensions of the tensor.
    ///
    /// # Panics
    ///
    /// If the tensor cannot be broadcasted to the given shape.
    ///
    /// # Returns
    ///
    /// A new tensor with the given shape.
    ///
    /// # Example
    ///
    /// ```rust
    /// use burn_tensor::Tensor;
    ///
    /// let device = Default::default();
    /// // Create a 2D tensor with dimensions [3, 1]
    /// let tensor = Tensor::<2>::from_data([[1.], [2.], [3.]], &device);
    /// // Expand the tensor to a new shape [3, 4]
    /// // [[1.0, 1.0, 1.0, 1.0], [2.0, 2.0, 2.0, 2.0], [3.0, 3.0, 3.0, 3.0]]
    /// let expanded = tensor.expand([3, 4]);
    /// println!("{}", expanded);
    /// ```
    pub fn expand<const D2: usize, S: BroadcastArgs<D, D2>>(self, shape: S) -> Tensor<D2, K> {
        let shape = shape.into_shape(&self.shape());
        check!(TensorCheck::expand(
            Some(D2),
            "Expand",
            &self.shape(),
            &shape,
        ));

        Tensor::<D2, K>::new(K::expand(self.primitive, shape))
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
    /// * `dim` - the dimension to unfold.
    /// * `size` - the size of each unfolded window.
    /// * `step` - the step between each window.
    ///
    /// # Returns
    ///
    /// A tensor view with the shape ``[pre=..., windows, post=..., size]``.
    pub fn unfold<const D2: usize, I: AsIndex>(
        self,
        dim: I,
        size: usize,
        step: usize,
    ) -> Tensor<D2, K> {
        let dim = unwrap_dim_index(dim.try_dim_index(D), "Unfold");
        check!(TensorCheck::unfold(D, D2));
        Tensor::<D2, K>::new(K::unfold(self.primitive, dim, size, step))
    }
}

impl<K> Tensor<1, K>
where
    K: Basic,
{
    /// Returns the size of the tensor's only dimension, including zero for an empty tensor.
    #[expect(
        clippy::len_without_is_empty,
        reason = "This accessor is shorthand for reading the sole dimension of a rank-1 tensor"
    )]
    pub fn len(&self) -> usize {
        self.dims()[0]
    }
}

/// Iterator given by (Tensor::iter_dim).
pub struct DimIter<const D: usize, K>
where
    K: Basic,
{
    start: usize,
    end: usize,
    dim: usize,
    ranges: [Range<usize>; D],
    tensor: Tensor<D, K>,
}

impl<const D: usize, K: Basic> Iterator for DimIter<D, K> {
    type Item = Tensor<D, K>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.start >= self.end {
            return None;
        }

        let mut ranges = self.ranges.clone();
        ranges[self.dim] = self.start..(self.start + 1);

        let slice = self.tensor.clone().slice(ranges);
        self.start += 1;

        Some(slice)
    }
}

impl<const D: usize, K: Basic> ExactSizeIterator for DimIter<D, K> {
    fn len(&self) -> usize {
        self.end - self.start
    }
}

impl<const D: usize, K: Basic> DoubleEndedIterator for DimIter<D, K> {
    fn next_back(&mut self) -> Option<Self::Item> {
        if self.start >= self.end {
            return None;
        }

        let mut ranges = self.ranges.clone();
        ranges[self.dim] = (self.end - 1)..self.end;

        let slice = self.tensor.clone().slice(ranges);
        self.end = self.end.saturating_sub(1);

        Some(slice)
    }
}

impl<const D: usize, K: Basic> DimIter<D, K> {
    fn new(tensor: Tensor<D, K>, dim: usize) -> Self {
        let dims = tensor.dims();
        let ranges = dims
            .iter()
            .map(|&dim| 0..dim)
            .collect::<Vec<Range<usize>>>();
        let ranges: [Range<usize>; D] = ranges.try_into().unwrap();
        Self {
            end: dims[dim],
            ranges,
            start: 0,
            dim,
            tensor,
        }
    }
}

struct DataIterFmt {
    data: TensorData,
    precision: Option<usize>,
}

fn fmt_float<E: Element>(elem: E, precision: Option<usize>) -> String {
    match precision {
        Some(p) => format!("{elem:.p$}"),
        None => fmt_elem(elem),
    }
}

fn fmt_elem<E: Element>(elem: E) -> String {
    format!("{elem:?}")
}

// TODO: refactor display
impl DataIterFmt {
    fn next(&self) -> String {
        match self.data.dtype() {
            DType::F64 => fmt_float(self.next_elem::<f64>(), self.precision),
            DType::F32 | DType::Flex32 => fmt_float(self.next_elem::<f32>(), self.precision),
            DType::F16 => fmt_float(self.next_elem::<burn_std::f16>(), self.precision),
            DType::BF16 => fmt_float(self.next_elem::<burn_std::bf16>(), self.precision),
            DType::I64 => fmt_elem(self.next_elem::<i64>()),
            DType::I32 => fmt_elem(self.next_elem::<i32>()),
            DType::I16 => fmt_elem(self.next_elem::<i16>()),
            DType::I8 => fmt_elem(self.next_elem::<i8>()),
            DType::U64 => fmt_elem(self.next_elem::<u64>()),
            DType::U32 => fmt_elem(self.next_elem::<u32>()),
            DType::U16 => fmt_elem(self.next_elem::<u16>()),
            DType::U8 => fmt_elem(self.next_elem::<u8>()),
            DType::Bool(store) => match store {
                burn_std::BoolStore::Native => fmt_elem(self.next_elem::<bool>()),
                burn_std::BoolStore::U8 => fmt_elem(self.next_elem::<u8>().to_bool()),
                burn_std::BoolStore::U32 => fmt_elem(self.next_elem::<u32>().to_bool()),
            },
            // Never panic: quantized tensors are displayed as metadata only.
            DType::QFloat(_) => String::from("<quantized>"),
        }
    }

    fn next_elem<E: Element>(&self) -> E {
        self.data.iter::<E>().next().unwrap()
    }
}

// The Display-formatting recursion used to live as generic methods on
// `Tensor<D, K>` here. It has been outlined to non-generic free functions
// (`display_fmt_*`, `slice_bridge_by_kind`, `push_newline_indent_impl`) below,
// so it is compiled exactly once inside `burn-tensor` instead of being
// re-monomorphized for every `(D, K)` in downstream crates. That outlining is
// the difference between a ~7s and a ~0.5s incremental release rebuild for a
// program that just calls `println!("{tensor}")`.

#[derive(Clone, Debug)]
/// Options for Tensor pretty printing
pub struct PrintOptions {
    /// number of elements to start summarizing tensor
    pub threshold: usize,

    /// number of starting elements and ending elements to display
    pub edge_items: usize,

    /// Precision for floating point numbers
    pub precision: Option<usize>,
}

static PRINT_OPTS: RwLock<PrintOptions> = RwLock::new(PrintOptions::const_default());

impl PrintOptions {
    /// Print options with default values
    pub const fn const_default() -> Self {
        Self {
            threshold: 1000,
            edge_items: 3,
            precision: None,
        }
    }
}

impl Default for PrintOptions {
    fn default() -> Self {
        Self::const_default()
    }
}

/// Set print options
pub fn set_print_options(options: PrintOptions) {
    let mut print_opts = PRINT_OPTS.write();
    *print_opts = options;
}

/// Pretty print tensors
impl<const D: usize, K> core::fmt::Display for Tensor<D, K>
where
    K: Basic,
{
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        display_fmt_impl(&self.primitive, K::KIND, K::name(), f)
    }
}

/// Trait used for movedim arguments
pub trait MovedimArgs {
    /// Converts into a set of dimensions `Vec<usize>` for the `tensor.movedim()` function
    fn into_dim_vec<const D: usize>(self) -> Vec<usize>;
}

impl<I: AsIndex> MovedimArgs for Vec<I> {
    fn into_dim_vec<const D: usize>(self) -> Vec<usize> {
        let set = self
            .into_iter()
            .map(|dim| unwrap_dim_index(dim.try_dim_index(D), "Movedim"))
            .collect::<Vec<usize>>();
        check!(TensorCheck::movedim_args_vec(D, &set));

        set
    }
}

macro_rules! impl_movedim_args {
    ($($ty:ty),*) => {
        $(
            impl MovedimArgs for $ty {
                fn into_dim_vec<const D: usize>(self) -> Vec<usize> {
                    vec![unwrap_dim_index(self.try_dim_index(D), "Movedim")]
                }
            }
        )*
    };
}

impl_movedim_args!(usize, isize, i64, u64, i32, u32, i16, u16, i8, u8);

/// Arguments to [`Tensor::reshape`].
///
/// Arrays contain literal sizes, including zeros, and may use `-1` to infer one dimension.
/// A [`Shape`] is an already-resolved result containing only concrete dimension sizes.
/// [`ZeroDimPlaceholders`] opts an array into copying input dimensions at zero entries.
pub trait ReshapeArgs<const D2: usize>: Debug {
    /// Resolves and validates the output dimensions against `source`.
    fn into_shape<const D: usize>(self, source: Shape) -> Shape;
}

impl<const D2: usize, I: AsIndex> ReshapeArgs<D2> for [I; D2] {
    fn into_shape<const D: usize>(self, source: Shape) -> Shape {
        let args = self.map(|dim| dim.as_index());
        check!(TensorCheck::reshape_args(&source, &args));

        let mut dims = args.map(|dim| if dim == -1 { 1 } else { dim as usize });
        if let Some(index) = args.iter().position(|&dim| dim == -1) {
            let known_size = reshape_size(&dims);
            check!(TensorCheck::reshape_infer(&source, &args, known_size));
            dims[index] = reshape_size(&source) / known_size;
        }

        ReshapeArgs::<D2>::into_shape::<D>(Shape::new(dims), source)
    }
}

/// A reshape array whose zero entries copy the corresponding input dimensions.
///
/// Positive values remain literal sizes, and `-1` infers one dimension. This opts into ONNX's
/// `allowzero=0` semantics; ordinary arrays passed to [`Tensor::reshape`] treat zeros literally.
/// Copied dimensions may themselves be zero. Inference is ambiguous if any resolved dimension
/// other than `-1` is zero.
#[derive(Debug, Clone, Copy)]
pub struct ZeroDimPlaceholders<I, const D: usize>(pub [I; D]);

impl<const D2: usize, I: AsIndex> ReshapeArgs<D2> for ZeroDimPlaceholders<I, D2> {
    fn into_shape<const D: usize>(self, source: Shape) -> Shape {
        let mut args = self.0.map(|dim| dim.as_index());
        check!(TensorCheck::reshape_placeholders(&source, &args));
        for (index, dim) in args.iter_mut().enumerate() {
            if *dim == 0 {
                *dim = source[index].as_index();
            }
        }
        ReshapeArgs::<D2>::into_shape::<D>(args, source)
    }
}

impl<const D2: usize> ReshapeArgs<D2> for Shape {
    fn into_shape<const D: usize>(self, source: Shape) -> Shape {
        check!(TensorCheck::reshape(Some(D2), &source, &self));
        self
    }
}

/// Trait used for broadcast arguments.
pub trait BroadcastArgs<const D1: usize, const D2: usize> {
    /// Converts to a shape.
    fn into_shape(self, shape: &Shape) -> Shape;
}

impl<const D1: usize, const D2: usize> BroadcastArgs<D1, D2> for Shape {
    fn into_shape(self, _shape: &Shape) -> Shape {
        self
    }
}

impl<const D1: usize, const D2: usize, E: AsIndex> BroadcastArgs<D1, D2> for [E; D2] {
    // Passing -1 as the size for a dimension means not changing the size of that dimension.
    fn into_shape(self, shape: &Shape) -> Shape {
        if self.len() < shape.num_dims() {
            panic!(
                "Broadcast arguments must be greater than the number of dimensions! got {}, need at least {}",
                self.len(),
                shape.num_dims()
            );
        }

        // Zip the two shapes in reverse order and replace -1 with the actual dimension value.
        let new_shape: Vec<_> = self
            .iter()
            .rev()
            .map(|x| {
                let primitive = x.as_index();
                if primitive < -1 || primitive == 0 {
                    panic!(
                        "Broadcast arguments must be positive or -1! Got {}",
                        primitive
                    );
                }
                primitive
            })
            .zip(shape.iter().rev().chain(repeat(&0)).take(self.len())) // Pad the original shape with 0s
            .map(|(x, &y)| if x == -1 { y } else { x as usize })
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();

        if new_shape.contains(&0) {
            panic!(
                "Cannot substitute -1 for a non-existing dimension! Got {:?}",
                new_shape
            );
        }

        let new_shape: [usize; D2] = new_shape.try_into().unwrap();

        Shape::from(new_shape)
    }
}

impl<const D: usize, K> Serialize for Tensor<D, K>
where
    K: Basic,
{
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let data = self.to_data();
        data.serialize(serializer)
    }
}

impl<'de, const D: usize, K> Deserialize<'de> for Tensor<D, K>
where
    K: Basic,
{
    fn deserialize<De: Deserializer<'de>>(deserializer: De) -> Result<Self, De::Error> {
        let tensor = Tensor::from_data(TensorData::deserialize(deserializer)?, &Device::default());
        Ok(tensor)
    }
}

/// Non-generic outline of `into_data_async`. Submits the readback synchronously on call and
/// returns the backend's read future without an extra `async` state machine.
fn into_data_async_impl(
    primitive: BridgeTensor,
    kind: Kind,
) -> impl Future<Output = Result<TensorData, ExecutionError>> + Send {
    match kind {
        Kind::Float => <Float as BasicOps>::into_data_async(primitive),
        Kind::Int => <Int as BasicOps>::into_data_async(primitive),
        Kind::Bool => <Bool as BasicOps>::into_data_async(primitive),
    }
}

fn slice_bridge_by_kind(p: BridgeTensor, slices: &[Slice], kind: Kind) -> BridgeTensor {
    match kind {
        Kind::Float => <Float as BasicOps>::slice(p, slices),
        Kind::Int => <Int as BasicOps>::slice(p, slices),
        Kind::Bool => <Bool as BasicOps>::slice(p, slices),
    }
}

#[allow(clippy::too_many_arguments)]
fn display_fmt_inner(
    primitive: &BridgeTensor,
    kind: Kind,
    acc: &mut String,
    depth: usize,
    multi_index: &mut [usize],
    range: (usize, usize),
    precision: Option<usize>,
    dims: &[usize],
) {
    let (start, end) = range;
    let rank = dims.len();
    for i in start..end {
        if i > 0 {
            acc.push_str(", ");
        }
        multi_index[depth] = i;
        let slices: Vec<Slice> = (0..rank)
            .map(|d| Slice::from((multi_index[d] as i64)..((multi_index[d] + 1) as i64)))
            .collect();
        let sliced = slice_bridge_by_kind(primitive.clone(), &slices, kind);
        let data = burn_std::reader::try_read_sync(into_data_async_impl(sliced, kind));
        if let Some(Ok(data)) = data {
            let elem = DataIterFmt { data, precision }.next();
            acc.push_str(&elem);
        } else {
            acc.push_str("<Tensor data not available>");
        }
    }
}

fn push_newline_indent_impl(acc: &mut String, indent: usize) {
    acc.push('\n');
    for _ in 0..indent {
        acc.push(' ');
    }
}

#[allow(clippy::too_many_arguments)]
fn display_fmt_outer(
    primitive: &BridgeTensor,
    kind: Kind,
    acc: &mut String,
    depth: usize,
    multi_index: &mut [usize],
    print_options: &PrintOptions,
    summarize: bool,
    range: (usize, usize),
    dims: &[usize],
) {
    let (start, end) = range;
    for i in start..end {
        if i > start {
            acc.push(',');
            push_newline_indent_impl(acc, depth + 1);
        }
        acc.push('[');
        multi_index[depth] = i;
        display_fmt_recursive(
            primitive,
            kind,
            acc,
            depth + 1,
            multi_index,
            print_options,
            summarize,
            dims,
        );
        acc.push(']');
    }
}

#[allow(clippy::too_many_arguments)]
fn display_fmt_recursive(
    primitive: &BridgeTensor,
    kind: Kind,
    acc: &mut String,
    depth: usize,
    multi_index: &mut [usize],
    print_options: &PrintOptions,
    summarize: bool,
    dims: &[usize],
) {
    let edge_items = print_options.edge_items;

    if depth == 0 {
        acc.push('[');
    }

    if depth == dims.len() - 1 {
        if summarize && dims[depth] > 2 * edge_items {
            display_fmt_inner(
                primitive,
                kind,
                acc,
                depth,
                multi_index,
                (0, edge_items),
                print_options.precision,
                dims,
            );
            acc.push_str(", ...");
            display_fmt_inner(
                primitive,
                kind,
                acc,
                depth,
                multi_index,
                (dims[depth] - edge_items, dims[depth]),
                print_options.precision,
                dims,
            );
        } else {
            display_fmt_inner(
                primitive,
                kind,
                acc,
                depth,
                multi_index,
                (0, dims[depth]),
                print_options.precision,
                dims,
            );
        }
    } else if summarize && dims[depth] > 2 * edge_items {
        display_fmt_outer(
            primitive,
            kind,
            acc,
            depth,
            multi_index,
            print_options,
            summarize,
            (0, edge_items),
            dims,
        );
        acc.push(',');
        push_newline_indent_impl(acc, depth + 1);
        acc.push_str("...");
        push_newline_indent_impl(acc, depth + 1);
        display_fmt_outer(
            primitive,
            kind,
            acc,
            depth,
            multi_index,
            print_options,
            summarize,
            (dims[depth] - edge_items, dims[depth]),
            dims,
        );
    } else {
        display_fmt_outer(
            primitive,
            kind,
            acc,
            depth,
            multi_index,
            print_options,
            summarize,
            (0, dims[depth]),
            dims,
        );
    }

    if depth == 0 {
        acc.push(']');
    }
}

fn display_fmt_impl(
    primitive: &BridgeTensor,
    kind: Kind,
    kind_name: &str,
    f: &mut core::fmt::Formatter<'_>,
) -> core::fmt::Result {
    writeln!(f, "Tensor {{")?;
    {
        // Quantized tensors show metadata only (like candle): values are codes with scales,
        // so use `dequantize()` for values or `to_data()` for the stored codes.
        if primitive.is_qfloat() {
            writeln!(f, "  data:  <quantized, use .dequantize() to view values>,")?;
        } else {
            let mut po = { PRINT_OPTS.read().clone() };
            if let Some(precision) = f.precision() {
                po.precision = Some(precision);
            }
            let shape = primitive.shape();
            let dims: Vec<usize> = shape.iter().copied().collect();
            let mut acc = String::new();
            let mut multi_index = vec![0; dims.len()];
            let num_elements: usize = dims.iter().product();
            let summarize = num_elements > po.threshold;
            display_fmt_recursive(
                primitive,
                kind,
                &mut acc,
                0,
                &mut multi_index,
                &po,
                summarize,
                &dims,
            );
            writeln!(f, "  data:")?;
            write!(f, "{acc}")?;
            writeln!(f, ",")?;
        }
    }
    writeln!(f, "  shape:  {},", primitive.shape())?;
    let device = match kind {
        Kind::Float => <Float as BasicOps>::device(primitive),
        Kind::Int => <Int as BasicOps>::device(primitive),
        Kind::Bool => <Bool as BasicOps>::device(primitive),
    };
    writeln!(f, "  device:  {:?},", device)?;
    writeln!(f, "  kind:  {:?},", kind_name)?;
    let dtype = primitive.dtype();
    writeln!(f, "  dtype:  {:?},", dtype.name())?;
    if let DType::QFloat(scheme) = dtype {
        writeln!(f, "  scheme:  {scheme:?},")?;
    }
    write!(f, "}}")
}

fn try_into_data_sync_impl(
    primitive: BridgeTensor,
    kind: Kind,
) -> Result<TensorData, ExecutionError> {
    crate::try_read_sync(into_data_async_impl(primitive, kind)).expect(
        "Failed to read tensor data synchronously.
        This can happen on platforms that don't support blocking futures like WASM.
        If possible, try using into_data_async instead.",
    )
}

#[cfg(feature = "capture")]
impl<const D: usize, K: Basic> burn_capture::CaptureTensor for Tensor<D, K> {
    fn capture_id(&self) -> burn_capture::TensorId {
        #[allow(unreachable_patterns)]
        match &self.primitive.as_dispatch().kind {
            burn_dispatch::DispatchTensorKind::Capture(backend_tensor) => match backend_tensor {
                burn_dispatch::BackendTensor::Float(tensor) => tensor.id(),
                burn_dispatch::BackendTensor::Int(tensor) => tensor.id(),
                burn_dispatch::BackendTensor::Bool(tensor) => tensor.id(),
                burn_dispatch::BackendTensor::Quantized(tensor) => tensor.id(),
            },
            _ => panic!("Tensor is not allocated on CaptureBackend"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn_std::SliceOps;

    use crate::Slice;
    use crate::quantization::QuantScheme;

    use crate::s;

    #[test]
    fn rank_one_tensor_length() {
        let device = Device::default();
        let tensor = Tensor::<1, Bool>::from_data([true, false, false], &device);
        let empty = Tensor::<1, Bool>::empty([0], &device);

        assert_eq!(tensor.len(), 3);
        assert_eq!(empty.len(), 0);
    }

    #[test]
    fn slice_range_single_dim_leading() {
        let shape = Shape::new([8, 4]);

        // Half-open range
        let slices = shape.clone().into_slices([0..5]);
        assert_eq!(slices[0].to_range(8), 0..5);
        let slices = shape.clone().into_slices([-3..-1]);
        assert_eq!(slices[0].to_range(8), 5..7);

        // Inclusive range
        let slices = shape.clone().into_slices([0..=4]);
        assert_eq!(slices[0].to_range(8), 0..5);
        let slices = shape.clone().into_slices([-2..=-1]);
        assert_eq!(slices[0].to_range(8), 6..8);

        // Unbounded start
        let slices = shape.clone().into_slices([..3]);
        assert_eq!(slices[0].to_range(8), 0..3);
        let slices = shape.clone().into_slices([..-5]);
        assert_eq!(slices[0].to_range(8), 0..3);

        // Unbounded end
        let slices = shape.clone().into_slices([5..]);
        assert_eq!(slices[0].to_range(8), 5..8);
        let slices = shape.clone().into_slices([-3..]);
        assert_eq!(slices[0].to_range(8), 5..8);

        // Full range
        let slices = shape.into_slices([..]);
        assert_eq!(slices[0].to_range(8), 0..8);
    }

    #[test]
    fn test_negative_slice_indices() {
        // Test negative indices conversion
        let slice: Slice = (-3..-1).into();
        assert_eq!(slice.start, -3);
        assert_eq!(slice.end, Some(-1));

        // Test to_range conversion with size 8
        let range = slice.to_range(8);
        assert_eq!(range, 5..7);

        // Test with shape slice
        let shape = Shape::new([8, 4]);
        let result = shape.clone().into_slices([-3..-1]);
        assert_eq!(result[0].to_range(8), 5..7);

        // Test more negative index cases
        let slice2: Slice = (-5..).into();
        assert_eq!(slice2.to_range(10), 5..10);

        let slice3: Slice = (..-2).into();
        assert_eq!(slice3.to_range(10), 0..8);

        // Test with s! macro - single dimension returns Slice directly
        let slice4 = s![-3..-1];
        assert_eq!(slice4.start, -3);
        assert_eq!(slice4.end, Some(-1));
    }

    #[test]
    fn slice_range_multi_dim() {
        let shape = Shape::new([8, 4]);

        // Multiple ways to provide ranges
        let slices = shape.clone().into_slices([0..5, 0..4]);
        assert_eq!(slices[0].to_range(8), 0..5);
        assert_eq!(slices[1].to_range(4), 0..4);

        let slices = shape.clone().into_slices([0.., 0..]);
        assert_eq!(slices[0].to_range(8), 0..8);
        assert_eq!(slices[1].to_range(4), 0..4);

        let slices = shape.clone().into_slices([0..=7, 0..=3]);
        assert_eq!(slices[0].to_range(8), 0..8);
        assert_eq!(slices[1].to_range(4), 0..4);

        let slices = shape.clone().into_slices([0..5, 0..3]);
        assert_eq!(slices[0].to_range(8), 0..5);
        assert_eq!(slices[1].to_range(4), 0..3);

        let slices = shape.into_slices([0.., 0..]);
        assert_eq!(slices[0].to_range(8), 0..8);
        assert_eq!(slices[1].to_range(4), 0..4);
    }

    #[test]
    fn slice_range_multi_dim_index() {
        let shape = Shape::new([8, 4]);

        // Indices (single integer) should also convert to correct range
        let slices = shape.clone().into_slices([0, 2]);
        assert_eq!(slices[0].to_range(8), 0..1);
        assert_eq!(slices[1].to_range(4), 2..3);

        let slices = shape.into_slices([-1, -1]);
        assert_eq!(slices[0].to_range(8), 7..8);
        assert_eq!(slices[1].to_range(4), 3..4);
    }

    #[test]
    fn slice_range_multi_dim_heterogeneous() {
        // Slice macro `s![]` can be used to provide different range types
        let shape = Shape::new([8, 4, 2]);
        let slice = s![0..5, .., -1];
        let slices = shape.into_slices(slice);
        assert_eq!(slices[0].to_range(8), 0..5);
        assert_eq!(slices[1].to_range(4), 0..4);
        assert_eq!(slices[2].to_range(2), 1..2);

        let shape = Shape::new([8, 4, 2, 3]);
        let slice = s![..=4, 0..=3, .., -2..];
        let slices = shape.into_slices(slice);
        assert_eq!(slices[0].to_range(8), 0..5);
        assert_eq!(slices[1].to_range(4), 0..4);
        assert_eq!(slices[2].to_range(2), 0..2);
        assert_eq!(slices[3].to_range(3), 1..3);

        let shape = Shape::new([3, 4]);
        let slice = s![1..-1, ..];
        let slices = shape.into_slices(slice);
        assert_eq!(slices[0].to_range(3), 1..2);
        assert_eq!(slices[1].to_range(4), 0..4);
    }

    #[test]
    fn data_iter_fmt_formats_quantized_as_placeholder() {
        let data = TensorData::quantized(
            vec![-127i8, 0, 64, 127],
            [4],
            QuantScheme::default(),
            &[0.1],
            None,
        );
        assert_eq!(
            DataIterFmt {
                data,
                precision: None
            }
            .next(),
            "<quantized>"
        );
    }
}
