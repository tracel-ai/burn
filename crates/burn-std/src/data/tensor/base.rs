use core::f32;

use alloc::format;
use alloc::vec::Vec;
use bytemuck::checked::CheckedCastError;
use rand::Rng;
use thiserror::Error;

use crate::Scalar;
use crate::distribution::Distribution;
use crate::element::{Element, ElementConversion};
use crate::tensor::DType;
use crate::{
    AccessError, BoolStore, Bytes, ExecutionError, QuantScheme, QuantValue, QuantizedBytes, Reader,
    Shape, Writer, bf16, f16, flex32,
};

use serde::{Deserialize, Serialize};

/// Errors that can occur while accessing or converting [`TensorData`].
#[derive(Debug, Error, PartialEq, Eq)]
pub enum DataError {
    /// Host access to the underlying storage failed.
    #[error("Failed to access TensorData storage: {0}")]
    StorageAccess(#[from] AccessError),

    /// The stored bytes aren't a valid representation of the requested element type.
    #[error("TensorData storage is invalid for the requested element type: {0}")]
    InvalidRepresentation(CheckedCastError),

    /// The stored dtype doesn't match the requested dtype.
    #[error("Expected data type {expected:?}, but got {actual:?}")]
    DTypeMismatch {
        /// The expected storage DType.
        expected: DType,

        /// The actual storage DType.
        actual: DType,
    },

    /// Unsupported data conversion.
    #[error("Unsupported data conversion from {from:?} to {to:?}")]
    UnsupportedConversion {
        /// The source DType.
        from: DType,

        /// The destination DType.
        to: DType,
    },

    /// The byte storage doesn't match the number of elements described by the shape.
    #[error("TensorData shape describes {expected} element(s), but storage contains {actual}")]
    ElementCountMismatch {
        /// The number of elements described by the shape.
        expected: usize,

        /// The number of elements present in storage.
        actual: usize,
    },

    /// The byte storage length doesn't match the size implied by the shape and dtype.
    #[error(
        "Shape {:?} with dtype {dtype:?} is invalid for input of size {len} bytes",
        shape.as_slice()
    )]
    InvalidByteLength {
        /// The shape describing the tensor.
        shape: Shape,

        /// The storage DType.
        dtype: DType,

        /// The number of bytes present in storage.
        len: usize,
    },

    /// The quantized storage layout is invalid or cannot be represented for the tensor shape.
    #[error("Quantized layout for shape {:?} and dtype {dtype:?} is invalid", shape.as_slice())]
    InvalidQuantizedLayout {
        /// The shape describing the tensor.
        shape: Shape,

        /// The quantized storage dtype.
        dtype: DType,
    },

    /// The encoded parts of a quantized tensor do not fit its shape and scheme.
    #[error(transparent)]
    QuantizedParts(#[from] crate::tensor::quantization::QuantizedPartsError),
}

/// Errors that can occur while reading host data from a tensor.
#[derive(Debug, Error)]
pub enum TensorReadError {
    /// Tensor execution failed while reading the data from the device.
    #[error(transparent)]
    Execution(#[from] ExecutionError),

    /// The resulting [`TensorData`] could not satisfy the requested data operation.
    #[error(transparent)]
    Data(#[from] DataError),

    /// The tensor shape does not satisfy the read operation's element-count requirement.
    #[error("Expected {expected} tensor element(s), but got {actual}")]
    InvalidShape {
        /// The required number of elements.
        expected: usize,

        /// The actual number of elements.
        actual: usize,
    },
}

impl DataError {
    /// Creates a [`DataError::DTypeMismatch`] for the requested element type `E`.
    pub(super) fn dtype_mismatch_as<E: Element>(actual: DType) -> Self {
        Self::DTypeMismatch {
            expected: E::dtype(),
            actual,
        }
    }
}

/// Data structure for tensors.
///
/// The byte length of the storage always matches the size implied by the shape and dtype. Element
/// values aren't validated on construction; the checked accessors reject invalid representations.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "TensorDataDe")]
pub struct TensorData {
    /// The values of the tensor (as bytes).
    pub(in crate::data) bytes: Bytes,

    /// The shape of the tensor.
    #[serde(with = "shape_inner")]
    pub(in crate::data) shape: Shape,

    /// The data type of the tensor.
    pub(in crate::data) dtype: DType,
}

/// Unvalidated wire form of [`TensorData`], used so that deserialization enforces the same
/// byte-length invariant as the constructors instead of trusting the encoded shape.
#[derive(Deserialize)]
struct TensorDataDe {
    bytes: Bytes,
    #[serde(with = "shape_inner")]
    shape: Shape,
    dtype: DType,
}

impl TryFrom<TensorDataDe> for TensorData {
    type Error = DataError;

    fn try_from(data: TensorDataDe) -> Result<Self, Self::Error> {
        TensorData::try_from_bytes(data.bytes, data.shape, data.dtype)
    }
}

// For backward compatibility with shape `Vec<usize>`
mod shape_inner {
    use crate::SmallVec;

    use super::*;

    pub fn serialize<S: serde::Serializer>(
        shape: &Shape,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        shape.as_slice().serialize(serializer)
    }

    pub fn deserialize<'de, D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Shape, D::Error> {
        let dims = SmallVec::<[usize; _]>::deserialize(deserializer)?;
        Ok(Shape::new_raw(dims))
    }
}

impl TensorData {
    /// Creates a new tensor data structure.
    pub fn new<E: Element, S: Into<Shape>>(value: Vec<E>, shape: S) -> Self {
        // Ensure shape is valid
        let shape = shape.into();
        Self::check_data_len(&value, &shape);

        Self {
            bytes: Bytes::from_elems(value),
            shape,
            dtype: E::dtype(),
        }
    }

    /// Creates a new quantized tensor data structure.
    pub fn quantized<E: Element, S: Into<Shape>>(
        value: Vec<E>,
        shape: S,
        scheme: QuantScheme,
        qparams: &[f32],
        coarser: Option<&[f32]>,
    ) -> Self {
        let shape = shape.into();
        Self::check_data_len(&value, &shape);

        let q_bytes = QuantizedBytes::new(value, shape.clone(), scheme, qparams, coarser);

        Self {
            bytes: q_bytes.bytes,
            shape,
            dtype: DType::QFloat(q_bytes.scheme),
        }
    }

    /// Creates a quantized tensor data structure from bytes already in the encoding of
    /// `scheme` (unlike [`TensorData::quantized`] that takes unpacked values as plain Rust types).
    ///
    /// # Errors
    ///
    /// [`DataError::QuantizedParts`] when a part's length disagrees with `shape` and `scheme`.
    pub fn from_quantized_parts<S: Into<Shape>>(
        codes: Bytes,
        scales: &[u8],
        coarser: Option<&[u8]>,
        shape: S,
        scheme: QuantScheme,
    ) -> Result<Self, DataError> {
        let q_bytes = QuantizedBytes::from_parts(codes, scales, coarser, shape, scheme)?;
        Self::try_from_bytes(q_bytes.bytes, q_bytes.shape, DType::QFloat(q_bytes.scheme))
    }

    /// Creates a new tensor data structure from raw bytes.
    ///
    /// # Panics
    ///
    /// Panics if the byte length doesn't match the shape and dtype, or the quantized scheme is
    /// invalid for the shape. See [`TensorData::try_from_bytes`] for the fallible version.
    #[track_caller]
    pub fn from_bytes<S: Into<Shape>>(bytes: Bytes, shape: S, dtype: DType) -> Self {
        match Self::try_from_bytes(bytes, shape, dtype) {
            Ok(data) => data,
            Err(err) => panic!("{err}"),
        }
    }

    /// Creates a new tensor data structure from raw bytes stored in a vector.
    ///
    /// Prefer [`TensorData::new`] or [`TensorData::quantized`] over this method unless you are
    /// certain that the element values are valid for `dtype`; only the length is checked.
    ///
    /// # Panics
    ///
    /// Panics if the byte length doesn't match the shape and dtype, or the quantized scheme is
    /// invalid for the shape. See [`TensorData::try_from_bytes_vec`] for the fallible version.
    #[track_caller]
    pub fn from_bytes_vec<S: Into<Shape>>(bytes: Vec<u8>, shape: S, dtype: DType) -> Self {
        Self::from_bytes(Bytes::from_bytes_vec(bytes), shape, dtype)
    }

    /// Creates a new tensor data structure from raw bytes.
    ///
    /// # Errors
    ///
    /// Returns [`DataError::InvalidByteLength`] if the byte length doesn't match the storage
    /// layout described by the shape and dtype, including quantized schemes.
    /// Returns [`DataError::InvalidQuantizedLayout`] if a quantized storage layout is invalid for
    /// the shape or its size overflows.
    ///
    /// The element values themselves aren't validated here (e.g. a `bool` byte other than 0 or
    /// 1); the checked accessors ([`TensorData::as_slice`], [`TensorData::try_to_vec`],
    /// [`TensorData::try_view`]) reject invalid representations.
    pub fn try_from_bytes<S: Into<Shape>>(
        bytes: Bytes,
        shape: S,
        dtype: DType,
    ) -> Result<Self, DataError> {
        let shape = shape.into();
        // `dtype.size()` is not the stored width of quantized data (packed values plus appended
        // scales), so quantized dtypes use their storage scheme to determine the byte length.
        // Products are checked because untrusted shapes and schemes can overflow `usize`.
        let expected = match dtype {
            DType::QFloat(scheme) => {
                match crate::tensor::quantization::try_quantized_data_len(&scheme, &shape) {
                    Some(expected) => Some(expected),
                    None => return Err(DataError::InvalidQuantizedLayout { shape, dtype }),
                }
            }
            _ => checked_numel(&shape).and_then(|numel| numel.checked_mul(dtype.size())),
        };

        if expected != Some(bytes.len()) {
            return Err(DataError::InvalidByteLength {
                shape,
                dtype,
                len: bytes.len(),
            });
        }

        Ok(Self {
            bytes,
            shape,
            dtype,
        })
    }

    /// Creates a new tensor data structure from raw bytes stored in a vector.
    ///
    /// # Errors
    ///
    /// See [`TensorData::try_from_bytes`].
    pub fn try_from_bytes_vec<S: Into<Shape>>(
        bytes: Vec<u8>,
        shape: S,
        dtype: DType,
    ) -> Result<Self, DataError> {
        Self::try_from_bytes(Bytes::from_bytes_vec(bytes), shape, dtype)
    }

    /// Builds tensor data without validating it, so tests can exercise the defensive checks
    /// on storage that the public constructors reject.
    #[cfg(test)]
    pub(crate) fn from_bytes_unchecked<S: Into<Shape>>(
        bytes: Bytes,
        shape: S,
        dtype: DType,
    ) -> Self {
        Self {
            bytes,
            shape: shape.into(),
            dtype,
        }
    }

    /// Returns the shape of the tensor data.
    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    /// Returns the data type of the tensor data.
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Returns the underlying byte storage.
    pub fn bytes(&self) -> &Bytes {
        &self.bytes
    }

    /// Consumes the tensor data and returns its byte storage, shape and data type.
    pub fn into_parts(self) -> (Bytes, Shape, DType) {
        (self.bytes, self.shape, self.dtype)
    }

    /// Gives `f` mutable access to the byte storage of every item at once, e.g. to move it into
    /// staging memory in a single batch.
    ///
    /// # Panics
    ///
    /// Panics if `f` changes the length of any storage. Items whose length changed are replaced
    /// with empty data first, and the same happens if `f` panics, so no item is left with a
    /// length that disagrees with its shape.
    #[track_caller]
    pub fn with_bytes_mut<'a, R>(
        data: impl IntoIterator<Item = &'a mut TensorData>,
        f: impl FnOnce(Vec<&mut Bytes>) -> R,
    ) -> R {
        let mut guard = LengthGuard::new(data.into_iter().collect());
        let out = f(guard.data.iter_mut().map(|data| &mut data.bytes).collect());
        let changed = guard.reset_changed();
        assert!(!changed, "TensorData byte storage length must not change");
        out
    }

    // Check that the input vector contains a correct number of elements
    fn check_data_len<E: Element>(data: &[E], shape: &Shape) {
        let expected_data_len = numel(shape);
        let num_data = data.len();
        assert_eq!(
            expected_data_len, num_data,
            "Shape {shape:?} is invalid for input of size {num_data:?}",
        );
    }

    /// Returns the immutable slice view of the tensor data.
    ///
    /// This materializes lazy storage into host-accessible memory when necessary.
    ///
    /// # Errors
    ///
    /// Returns an error if host access fails, the target element type doesn't match the stored
    /// type, or the stored byte representation is invalid for `E`.
    pub fn as_slice<E: Element>(&self) -> Result<&[E], DataError> {
        if self.matches_target_dtype::<E>() {
            bytemuck::checked::try_cast_slice(self.bytes.read(Reader::new())?)
                .map_err(DataError::InvalidRepresentation)
        } else {
            Err(DataError::dtype_mismatch_as::<E>(self.dtype))
        }
    }

    /// Returns the mutable slice view of the tensor data.
    ///
    /// This materializes lazy storage and performs copy-on-write when necessary.
    ///
    /// # Errors
    ///
    /// Returns an error if host access fails, the target element type doesn't match the stored
    /// type, or the stored byte representation is invalid for `E`.
    pub fn as_mut_slice<E: Element>(&mut self) -> Result<&mut [E], DataError> {
        if self.matches_target_dtype::<E>() {
            bytemuck::checked::try_cast_slice_mut(self.bytes.write(Writer::new())?)
                .map_err(DataError::InvalidRepresentation)
        } else {
            Err(DataError::dtype_mismatch_as::<E>(self.dtype))
        }
    }

    pub(super) fn matches_target_dtype<E: Element>(&self) -> bool {
        let target_dtype = E::dtype();
        match self.dtype {
            DType::Bool(BoolStore::U8) => {
                matches!(target_dtype, DType::U8 | DType::Bool(BoolStore::U8))
            }
            DType::Bool(BoolStore::U32) => {
                matches!(target_dtype, DType::U32 | DType::Bool(BoolStore::U32))
            }
            dtype => dtype == target_dtype,
        }
    }

    /// Returns the rank (the number of dimensions).
    pub fn rank(&self) -> usize {
        self.shape.len()
    }

    /// Returns the total number of elements of the tensor data.
    pub fn num_elements(&self) -> usize {
        numel(&self.shape)
    }

    /// Populates the data with random values.
    pub fn random<E: Element, R: Rng, S: Into<Shape>>(
        shape: S,
        distribution: Distribution,
        rng: &mut R,
    ) -> Self {
        let shape = shape.into();
        let num_elements = numel(&shape);
        let mut data = Vec::with_capacity(num_elements);

        for _ in 0..num_elements {
            data.push(E::random(distribution, rng));
        }

        TensorData::new(data, shape)
    }

    /// Populates the data with random values of the requested dtype.
    ///
    /// Boolean values are sampled as `bool` and encoded using the requested storage type.
    ///
    /// # Panics
    ///
    /// Panics if `dtype` is [`DType::QFloat`] or the distribution is invalid for the element type.
    pub fn random_dtype<R: Rng, S: Into<Shape>>(
        shape: S,
        distribution: Distribution,
        rng: &mut R,
        dtype: DType,
    ) -> Self {
        match dtype {
            DType::F64 => Self::random::<f64, _, _>(shape, distribution, rng),
            DType::F32 => Self::random::<f32, _, _>(shape, distribution, rng),
            DType::Flex32 => Self::random::<flex32, _, _>(shape, distribution, rng),
            DType::F16 => Self::random::<f16, _, _>(shape, distribution, rng),
            DType::BF16 => Self::random::<bf16, _, _>(shape, distribution, rng),
            DType::I64 => Self::random::<i64, _, _>(shape, distribution, rng),
            DType::I32 => Self::random::<i32, _, _>(shape, distribution, rng),
            DType::I16 => Self::random::<i16, _, _>(shape, distribution, rng),
            DType::I8 => Self::random::<i8, _, _>(shape, distribution, rng),
            DType::U64 => Self::random::<u64, _, _>(shape, distribution, rng),
            DType::U32 => Self::random::<u32, _, _>(shape, distribution, rng),
            DType::U16 => Self::random::<u16, _, _>(shape, distribution, rng),
            DType::U8 => Self::random::<u8, _, _>(shape, distribution, rng),
            DType::Bool(_) => {
                Self::random::<bool, _, _>(shape, distribution, rng).convert_dtype(dtype)
            }
            DType::QFloat(_) => {
                panic!("Cannot create random tensor data with quantized dtype {dtype:?}")
            }
        }
    }

    /// Populates the data with zeros.
    pub fn zeros<E: Element, S: Into<Shape>>(shape: S) -> TensorData {
        Self::full(shape, 0.elem::<E>())
    }

    /// Populates the data with zeros of the requested dtype.
    ///
    /// # Panics
    ///
    /// Panics if `dtype` is [`DType::QFloat`].
    pub fn zeros_dtype<S: Into<Shape>>(shape: S, dtype: DType) -> Self {
        Self::full_dtype(shape, 0, dtype)
    }

    /// Populates the data with ones.
    pub fn ones<E: Element, S: Into<Shape>>(shape: S) -> TensorData {
        Self::full(shape, 1.elem::<E>())
    }

    /// Populates the data with ones of the requested dtype.
    ///
    /// # Panics
    ///
    /// Panics if `dtype` is [`DType::QFloat`].
    pub fn ones_dtype<S: Into<Shape>>(shape: S, dtype: DType) -> Self {
        Self::full_dtype(shape, 1, dtype)
    }

    /// Populates the data with the given value
    pub fn full<E: Element, S: Into<Shape>>(shape: S, fill_value: E) -> TensorData {
        let shape = shape.into();
        let num_elements = numel(&shape);
        let mut data = Vec::<E>::with_capacity(num_elements);
        for _ in 0..num_elements {
            data.push(fill_value)
        }

        TensorData::new(data, shape)
    }

    /// Populates the data with the given value of the requested dtype.
    ///
    /// # Panics
    ///
    /// Panics if `dtype` is [`DType::QFloat`].
    pub fn full_dtype<E: Into<Scalar>, S: Into<Shape>>(
        shape: S,
        fill_value: E,
        dtype: DType,
    ) -> TensorData {
        let fill_value = fill_value.into();
        match dtype {
            DType::F64 => Self::full::<f64, _>(shape, fill_value.elem()),
            DType::F32 => Self::full::<f32, _>(shape, fill_value.elem()),
            DType::Flex32 => Self::full::<flex32, _>(shape, fill_value.elem()),
            DType::F16 => Self::full::<f16, _>(shape, fill_value.elem()),
            DType::BF16 => Self::full::<bf16, _>(shape, fill_value.elem()),
            DType::I64 => Self::full::<i64, _>(shape, fill_value.elem()),
            DType::I32 => Self::full::<i32, _>(shape, fill_value.elem()),
            DType::I16 => Self::full::<i16, _>(shape, fill_value.elem()),
            DType::I8 => Self::full::<i8, _>(shape, fill_value.elem()),
            DType::U64 => Self::full::<u64, _>(shape, fill_value.elem()),
            DType::U32 => Self::full::<u32, _>(shape, fill_value.elem()),
            DType::U16 => Self::full::<u16, _>(shape, fill_value.elem()),
            DType::U8 => Self::full::<u8, _>(shape, fill_value.elem()),
            DType::Bool(BoolStore::Native) => Self::full::<bool, _>(shape, fill_value.elem()),
            DType::Bool(BoolStore::U8) => {
                Self::full::<u8, _>(shape, fill_value.elem()).into_bool_u8()
            }
            DType::Bool(BoolStore::U32) => {
                Self::full::<u32, _>(shape, fill_value.elem()).into_bool_u32()
            }
            DType::QFloat(_) => {
                panic!("Cannot create full tensor data with quantized dtype {dtype:?}")
            }
        }
    }

    // Unchecked, used to overwrite the dtype
    pub(super) fn into_bool_u8(mut self) -> Self {
        self.dtype = DType::Bool(BoolStore::U8);
        self
    }

    // Unchecked, used to overwrite the dtype
    pub(super) fn into_bool_u32(mut self) -> Self {
        self.dtype = DType::Bool(BoolStore::U32);
        self
    }

    /// Returns the data as a slice of bytes.
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Returns the bytes representation of the data.
    pub fn into_bytes(self) -> Bytes {
        self.bytes
    }
}

/// Resets every item whose byte length no longer matches the length it had when the guard was
/// created, including when dropped during unwinding.
struct LengthGuard<'a> {
    data: Vec<&'a mut TensorData>,
    lens: Vec<usize>,
}

impl<'a> LengthGuard<'a> {
    fn new(data: Vec<&'a mut TensorData>) -> Self {
        let lens = data.iter().map(|data| data.bytes.len()).collect();
        Self { data, lens }
    }

    /// Replaces changed items with empty data and returns whether any changed.
    fn reset_changed(&mut self) -> bool {
        let mut changed = false;
        for (data, len) in self.data.iter_mut().zip(&self.lens) {
            if data.bytes.len() != *len {
                **data = TensorData::new(Vec::<u8>::new(), [0]);
                changed = true;
            }
        }
        changed
    }
}

impl Drop for LengthGuard<'_> {
    fn drop(&mut self) {
        self.reset_changed();
    }
}

/// Number of elements described by `shape`, or `None` if the product overflows `usize`.
fn checked_numel(shape: &[usize]) -> Option<usize> {
    shape
        .iter()
        .try_fold(1usize, |numel, dim| numel.checked_mul(*dim))
}

/// Number of elements described by `shape`.
///
/// Panics if the product overflows `usize`, since a wrapped count could otherwise match a
/// shorter buffer.
fn numel(shape: &[usize]) -> usize {
    match checked_numel(shape) {
        Some(numel) => numel,
        None => panic!("Shape {shape:?} has more elements than fit in usize"),
    }
}

impl<E: Element, const A: usize> From<[E; A]> for TensorData {
    fn from(elems: [E; A]) -> Self {
        TensorData::new(elems.to_vec(), [A])
    }
}

impl<const A: usize> From<[usize; A]> for TensorData {
    fn from(elems: [usize; A]) -> Self {
        TensorData::new(elems.iter().map(|&e| e as i64).collect(), [A])
    }
}

impl From<&[usize]> for TensorData {
    fn from(elems: &[usize]) -> Self {
        let mut data = Vec::with_capacity(elems.len());
        for elem in elems.iter() {
            data.push(*elem as i64);
        }

        TensorData::new(data, [elems.len()])
    }
}

impl<E: Element> From<&[E]> for TensorData {
    fn from(elems: &[E]) -> Self {
        let mut data = Vec::with_capacity(elems.len());
        for elem in elems.iter() {
            data.push(*elem);
        }

        TensorData::new(data, [elems.len()])
    }
}

impl<E: Element, const A: usize, const B: usize> From<[[E; B]; A]> for TensorData {
    fn from(elems: [[E; B]; A]) -> Self {
        let mut data = Vec::with_capacity(A * B);
        for elem in elems.into_iter().take(A) {
            for elem in elem.into_iter().take(B) {
                data.push(elem);
            }
        }

        TensorData::new(data, [A, B])
    }
}

impl<E: Element, const A: usize, const B: usize, const C: usize> From<[[[E; C]; B]; A]>
    for TensorData
{
    fn from(elems: [[[E; C]; B]; A]) -> Self {
        let mut data = Vec::with_capacity(A * B * C);

        for elem in elems.into_iter().take(A) {
            for elem in elem.into_iter().take(B) {
                for elem in elem.into_iter().take(C) {
                    data.push(elem);
                }
            }
        }

        TensorData::new(data, [A, B, C])
    }
}

impl<E: Element, const A: usize, const B: usize, const C: usize, const D: usize>
    From<[[[[E; D]; C]; B]; A]> for TensorData
{
    fn from(elems: [[[[E; D]; C]; B]; A]) -> Self {
        let mut data = Vec::with_capacity(A * B * C * D);

        for elem in elems.into_iter().take(A) {
            for elem in elem.into_iter().take(B) {
                for elem in elem.into_iter().take(C) {
                    for elem in elem.into_iter().take(D) {
                        data.push(elem);
                    }
                }
            }
        }

        TensorData::new(data, [A, B, C, D])
    }
}

impl<Elem: Element, const A: usize, const B: usize, const C: usize, const D: usize, const E: usize>
    From<[[[[[Elem; E]; D]; C]; B]; A]> for TensorData
{
    fn from(elems: [[[[[Elem; E]; D]; C]; B]; A]) -> Self {
        let mut data = Vec::with_capacity(A * B * C * D * E);

        for elem in elems.into_iter().take(A) {
            for elem in elem.into_iter().take(B) {
                for elem in elem.into_iter().take(C) {
                    for elem in elem.into_iter().take(D) {
                        for elem in elem.into_iter().take(E) {
                            data.push(elem);
                        }
                    }
                }
            }
        }

        TensorData::new(data, [A, B, C, D, E])
    }
}
impl core::fmt::Display for TensorData {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let fmt = match self.dtype {
            DType::F64 => format!("{:?}", self.as_slice::<f64>().unwrap()),
            DType::F32 | DType::Flex32 => format!("{:?}", self.as_slice::<f32>().unwrap()),
            DType::F16 => format!("{:?}", self.as_slice::<f16>().unwrap()),
            DType::BF16 => format!("{:?}", self.as_slice::<bf16>().unwrap()),
            DType::I64 => format!("{:?}", self.as_slice::<i64>().unwrap()),
            DType::I32 => format!("{:?}", self.as_slice::<i32>().unwrap()),
            DType::I16 => format!("{:?}", self.as_slice::<i16>().unwrap()),
            DType::I8 => format!("{:?}", self.as_slice::<i8>().unwrap()),
            DType::U64 => format!("{:?}", self.as_slice::<u64>().unwrap()),
            DType::U32 => format!("{:?}", self.as_slice::<u32>().unwrap()),
            DType::U16 => format!("{:?}", self.as_slice::<u16>().unwrap()),
            DType::U8 => format!("{:?}", self.as_slice::<u8>().unwrap()),
            DType::Bool(BoolStore::Native) => format!("{:?}", self.as_slice::<bool>().unwrap()),
            DType::Bool(BoolStore::U8) => format!("{:?}", self.as_slice::<u8>().unwrap()),
            DType::Bool(BoolStore::U32) => format!("{:?}", self.as_slice::<u32>().unwrap()),
            DType::QFloat(scheme) => match scheme {
                QuantScheme {
                    value:
                        QuantValue::Q8F
                        | QuantValue::Q8S
                        // Display sub-byte values as i8
                        | QuantValue::Q4F
                        | QuantValue::Q4S
                        | QuantValue::Q2F
                        | QuantValue::Q2S,
                    ..
                } => {
                    format!("{:?} {scheme:?}", self.iter::<i8>().collect::<Vec<_>>())
                },
                QuantScheme {
                        value:
                            QuantValue::E4M3
                            | QuantValue::E5M2
                            | QuantValue::E2M1
                            | QuantValue::F32
                            | QuantValue::F16
                            | QuantValue::BF16,
                        ..
                    } => {
                        format!("<float-quantized> {scheme:?}")
                    }
                QuantScheme {
                    value: QuantValue::Index8 | QuantValue::Index4 | QuantValue::Index2,
                    ..
                } => {
                    format!("<lookup-quantized> {scheme:?}")
                }
            },
        };
        f.write_str(fmt.as_str())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::*;
    use ::rand::{
        SeedableRng,
        rngs::{StdRng, SysRng},
    };
    use alloc::string::ToString;
    use alloc::vec;
    use core::mem::{MaybeUninit, align_of, size_of};

    #[test]
    #[should_panic(expected = "Cannot create full tensor data with quantized dtype")]
    fn full_dtype_rejects_quantized() {
        TensorData::full_dtype([2, 3], 0, DType::QFloat(Default::default()));
    }

    #[test]
    #[should_panic(expected = "Cannot create random tensor data with quantized dtype")]
    fn random_dtype_rejects_quantized() {
        TensorData::random_dtype(
            [2, 3],
            Distribution::Default,
            &mut StdRng::seed_from_u64(42),
            DType::QFloat(Default::default()),
        );
    }

    #[test]
    fn should_have_rank() {
        let shape = [3, 5, 6];
        let data = TensorData::random::<f32, _, _>(
            shape,
            Distribution::Default,
            &mut StdRng::try_from_rng(&mut SysRng).unwrap(),
        );

        assert_eq!(data.rank(), 3);
    }

    #[test]
    fn into_vec_should_yield_same_value_as_iter() {
        let shape = [3, 5, 6];
        let data = TensorData::random::<f32, _, _>(
            shape,
            Distribution::Default,
            &mut StdRng::try_from_rng(&mut SysRng).unwrap(),
        );

        let expected = data.iter::<f32>().collect::<Vec<f32>>();
        let actual = data.try_into_vec::<f32>().unwrap();

        assert_eq!(expected, actual);
    }

    #[test]
    #[should_panic]
    fn into_vec_should_assert_wrong_dtype() {
        let shape = [3, 5, 6];
        let data = TensorData::random::<f32, _, _>(
            shape,
            Distribution::Default,
            &mut StdRng::try_from_rng(&mut SysRng).unwrap(),
        );

        data.try_into_vec::<i32>().unwrap();
    }

    #[test]
    fn should_have_right_num_elements() {
        let shape = [3, 5, 6];
        let num_elements: usize = shape.iter().product();
        let data = TensorData::random::<f32, _, _>(
            shape,
            Distribution::Default,
            &mut StdRng::try_from_rng(&mut SysRng).unwrap(),
        );

        assert_eq!(num_elements, data.bytes.len() / 4); // f32 stored as u8s
        assert_eq!(num_elements, data.as_slice::<f32>().unwrap().len());
    }

    #[test]
    fn should_have_right_shape() {
        let data = TensorData::from([[3.0, 5.0, 6.0]]);
        assert_eq!(data.shape, shape![1, 3]);

        let data = TensorData::from([[4.0, 5.0, 8.0], [3.0, 5.0, 6.0]]);
        assert_eq!(data.shape, shape![2, 3]);

        let data = TensorData::from([3.0, 5.0, 6.0]);
        assert_eq!(data.shape, shape![3]);
    }

    #[test]
    fn should_convert_bytes_correctly() {
        let mut vector: Vec<f32> = Vec::with_capacity(5);
        vector.push(2.0);
        vector.push(3.0);
        let data1 = TensorData::new(vector, vec![2]);

        let factor = size_of::<f32>() / size_of::<u8>();
        assert_eq!(data1.bytes.len(), 2 * factor);
        assert_eq!(data1.bytes.capacity(), 5 * factor);
    }

    #[test]
    fn should_convert_bytes_correctly_inplace() {
        fn test_precision<E: Element>() {
            let data = TensorData::new((0..32).collect(), [32]);
            let self1 = data.clone().convert::<E>();
            for (i, val) in self1.try_into_vec::<E>().unwrap().into_iter().enumerate() {
                assert_eq!(i as u32, val.elem::<u32>())
            }
        }
        test_precision::<f32>();
        test_precision::<f16>();
        test_precision::<i64>();
        test_precision::<i32>();
    }

    #[test]
    fn should_preserve_flex32_dtype_when_casting_from_f32() {
        let data = TensorData::from([-1.5f32, 0.0, 2.25]);
        let expected = TensorData::from([-1.5, 0.0, 2.25].map(flex32::from_f32));

        let actual = data.clone().try_cast(DType::Flex32).unwrap();
        assert_eq!(actual, expected);
        assert_eq!(data.try_cast_as::<flex32>().unwrap(), expected);
        assert_eq!(
            actual.try_cast(DType::F32).unwrap(),
            TensorData::from([-1.5f32, 0.0, 2.25])
        );
    }

    #[test]
    fn should_preserve_flex32_dtype_when_casting_from_f64() {
        let data = TensorData::from([-1.5f64, 0.0, 2.25]);
        let expected = TensorData::from([-1.5, 0.0, 2.25].map(flex32::from_f32));

        let actual = data.clone().try_cast(DType::Flex32).unwrap();
        assert_eq!(actual, expected);
        assert_eq!(data.try_cast_as::<flex32>().unwrap(), expected);
        assert_eq!(
            actual.try_cast(DType::F32).unwrap(),
            TensorData::from([-1.5f32, 0.0, 2.25])
        );
    }

    #[test]
    fn should_preserve_flex32_dtype_when_constructing_full_data() {
        let actual = TensorData::full_dtype([2, 2], 1.5f32, DType::Flex32);
        let expected = TensorData::full::<flex32, _>([2, 2], 1.5f32.elem());

        assert_eq!(actual, expected);
        assert_eq!(actual.dtype(), DType::Flex32);
    }

    #[test]
    fn should_convert_negative_values_to_bool_store() {
        for store in [BoolStore::U8, BoolStore::U32, BoolStore::Native] {
            let data = TensorData::from([-1i32, 0, 1, -12]).convert_dtype(DType::Bool(store));
            assert_eq!(data.dtype, DType::Bool(store));
            assert_eq!(
                data.iter::<bool>().collect::<Vec<_>>(),
                [true, false, true, true]
            );

            let data = TensorData::from([-1.5f32, 0.0, 0.5]).convert_dtype(DType::Bool(store));
            assert_eq!(data.iter::<bool>().collect::<Vec<_>>(), [true, false, true]);
        }
    }

    fn check_dtype_constructors<E: Element + PartialEq, S: Element>(dtype: DType) {
        let distribution = Distribution::Uniform(0.0, 8.0);
        let random =
            TensorData::random_dtype([2, 3], distribution, &mut StdRng::seed_from_u64(42), dtype);
        let expected =
            TensorData::random::<S, _, _>([2, 3], distribution, &mut StdRng::seed_from_u64(42));
        for (data, values) in [
            (
                TensorData::zeros_dtype([2, 3], dtype),
                vec![0.elem::<E>(); 6],
            ),
            (
                TensorData::ones_dtype([2, 3], dtype),
                vec![1.elem::<E>(); 6],
            ),
            (random, expected.iter::<E>().collect()),
        ] {
            assert_eq!(data.dtype(), dtype);
            assert_eq!(data.shape(), &Shape::new([2, 3]));
            assert_eq!(data.try_into_vec::<E>().unwrap(), values);
        }
    }

    macro_rules! test_dtypes {
    ($test_name:ident, $($dtype:ty),*) => {
        $(
            paste::paste! {
                #[test]
                fn [<$test_name _ $dtype:snake>]() {
                    check_dtype_constructors::<$dtype, $dtype>(<$dtype>::dtype());
                    let full_dtype = TensorData::full_dtype([2, 16], 4, <$dtype>::dtype());
                    let full = TensorData::full::<$dtype, _>([2, 16], 4.elem());
                    assert_eq!(full_dtype, full);
                }
            }
        )*
    };
}

    test_dtypes!(
        should_create_with_dtype,
        bool,
        i8,
        i16,
        i32,
        i64,
        u8,
        u16,
        u32,
        u64,
        f16,
        bf16,
        f32,
        f64,
        flex32
    );

    #[test]
    fn should_create_with_dtype_bool_u8() {
        check_dtype_constructors::<u8, bool>(DType::Bool(BoolStore::U8));
    }

    #[test]
    fn should_create_with_dtype_bool_u32() {
        check_dtype_constructors::<u32, bool>(DType::Bool(BoolStore::U32));
    }

    #[test]
    fn should_serialize_deserialize_tensor_data() {
        let data = TensorData::new(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3]);
        assert_eq!(
            data.as_bytes(),
            [
                0, 0, 128, 63, 0, 0, 0, 64, 0, 0, 64, 64, 0, 0, 128, 64, 0, 0, 160, 64, 0, 0, 192,
                64
            ]
        );
        let serialized = serde_json::to_string(&data).unwrap();
        let deserialized: TensorData = serde_json::from_str(&serialized).unwrap();
        assert_eq!(data, deserialized);
    }

    #[test]
    fn should_deserialize_tensor_data_with_shape_inner() {
        // TensorData `shape` was previously a Vec<usize>.
        let serialized = r#"{
        "bytes": [0, 0, 128, 63, 0, 0, 0, 64, 0, 0, 64, 64, 0, 0, 128, 64, 0, 0, 160, 64, 0, 0, 192, 64],
        "shape": [2, 3],
        "dtype": "F32"
    }"#;

        let data: TensorData = serde_json::from_str(serialized).unwrap();
        assert_eq!(data.shape, shape![2, 3]);
        assert_eq!(
            data.as_slice::<f32>().unwrap(),
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        );
    }

    #[test]
    fn should_not_deserialize_tensor_data_with_shape_larger_than_bytes() {
        // A crafted record whose shape claims 1000 f32 over a 4-byte payload must be rejected,
        // otherwise the resulting tensor reads and writes out of bounds.
        let serialized = r#"{"bytes": [0, 0, 128, 63], "shape": [1000], "dtype": "F32"}"#;

        let err = serde_json::from_str::<TensorData>(serialized).unwrap_err();
        assert!(
            err.to_string().contains("is invalid for input of size"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn should_not_deserialize_tensor_data_with_overflowing_shape() {
        // The dimensions multiply to 2 with a wrapped product, matching the payload, so an
        // unchecked product would accept a shape that claims 2^63 + 1 rows.
        let serialized = r#"{"bytes": [0, 0, 128, 63, 0, 0, 0, 64], "shape": [9223372036854775809, 2], "dtype": "F32"}"#;

        let err = serde_json::from_str::<TensorData>(serialized).unwrap_err();
        assert!(
            err.to_string().contains("is invalid for input of size"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn should_serialize_shape_as_flat_array() {
        // Ensure the new Shape serializes identically to how Vec<usize> used to,
        // i.e. as a flat JSON array, not as an object like `{"dims": [2, 3]}`.
        let data = TensorData::new(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3]);
        let serialized = serde_json::to_string(&data).unwrap();
        let json: serde_json::Value = serde_json::from_str(&serialized).unwrap();
        assert_eq!(json["shape"], serde_json::json!([2, 3]));
    }

    #[test]
    fn test_tensor_data_try_view_dtype_mismatch() {
        let data = TensorData::from([[1.0, 2.0], [3.0, 4.0]]);
        let dtype = data.dtype;

        assert_eq!(
            data.try_view::<i32>().unwrap_err(),
            DataError::DTypeMismatch {
                expected: <i32 as Element>::dtype(),
                actual: dtype,
            }
        );
    }

    #[test]
    #[should_panic(expected = "Expected data type")]
    fn test_tensor_data_expect_view_dtype_mismatch() {
        let data = TensorData::from([[1.0, 2.0], [3.0, 4.0]]);
        let _view = data.view::<i32>();
    }

    #[test]
    fn test_tensor_data_try_mut_view_dtype_mismatch() {
        let mut data = TensorData::from([[1.0, 2.0], [3.0, 4.0]]);

        let result = data.try_mut_view::<i32>();
        assert_eq!(
            result.unwrap_err(),
            DataError::DTypeMismatch {
                actual: data.dtype,
                expected: <i32 as Element>::dtype(),
            }
        );
    }

    #[test]
    fn try_view_validates_storage() {
        let invalid_representation =
            TensorData::from_bytes_unchecked(Bytes::from_bytes_vec(vec![0; 3]), [1], DType::F32);
        assert!(matches!(
            invalid_representation.try_view::<f32>(),
            Err(DataError::InvalidRepresentation(_))
        ));

        let invalid_count =
            TensorData::from_bytes_unchecked(Bytes::from_bytes_vec(vec![0; 8]), [1], DType::F32);
        assert!(matches!(
            invalid_count.try_view::<f32>(),
            Err(DataError::ElementCountMismatch {
                expected: 1,
                actual: 2
            })
        ));

        let invalid_bool = TensorData::from_bytes_vec(vec![2], [1], DType::Bool(BoolStore::Native));
        assert!(matches!(
            invalid_bool.try_view::<bool>(),
            Err(DataError::InvalidRepresentation(_))
        ));
    }

    #[test]
    fn try_from_bytes_rejects_invalid_length() {
        let err = TensorData::try_from_bytes_vec(vec![0; 3], [1], DType::F32).unwrap_err();
        assert_eq!(
            err,
            DataError::InvalidByteLength {
                shape: Shape::from([1]),
                dtype: DType::F32,
                len: 3,
            }
        );

        assert!(TensorData::try_from_bytes_vec(vec![0; 8], [1], DType::F32).is_err());
        assert!(TensorData::try_from_bytes_vec(vec![], [1], DType::F32).is_err());
        assert!(TensorData::try_from_bytes_vec(vec![], [0usize; 0], DType::F32).is_err());
        // Wrapped product of the dimensions matches the payload.
        assert!(
            TensorData::try_from_bytes_vec(vec![0; 8], [usize::MAX / 2 + 2, 2], DType::F32)
                .is_err()
        );
    }

    #[test]
    #[should_panic(expected = "more elements than fit in usize")]
    fn new_rejects_overflowing_shape() {
        // The wrapped product (2) matches the element count.
        let _ = TensorData::new(vec![0.0f32; 2], [usize::MAX / 2 + 2, 2]);
    }

    #[test]
    #[should_panic(expected = "more elements than fit in usize")]
    fn zeros_rejects_overflowing_shape() {
        let _ = TensorData::zeros::<f32, _>([usize::MAX / 2 + 2, 2]);
    }

    #[test]
    fn try_from_bytes_accepts_valid_length() {
        let data = TensorData::try_from_bytes_vec(vec![0; 8], [2], DType::F32).unwrap();
        assert_eq!(data.shape(), &Shape::from([2]));
        assert_eq!(data.dtype(), DType::F32);
        assert_eq!(data.bytes().len(), 8);

        let empty = TensorData::try_from_bytes_vec(vec![], [0, 3], DType::F32).unwrap();
        assert_eq!(empty.num_elements(), 0);

        let scalar = TensorData::try_from_bytes_vec(vec![0; 4], [0usize; 0], DType::F32).unwrap();
        assert_eq!(scalar.rank(), 0);
    }

    #[test]
    #[should_panic(expected = "is invalid for input of size 3 bytes")]
    fn from_bytes_panics_on_invalid_length() {
        let _ = TensorData::from_bytes_vec(vec![0; 3], [1], DType::F32);
    }

    #[test]
    fn try_from_bytes_accepts_quantized_layout() {
        // Quantized storage holds the values followed by the scales, so its length isn't
        // `numel * dtype.size()`.
        let data = TensorData::quantized(vec![0i8; 4], [4], QuantScheme::default(), &[1.0], None);
        let (bytes, shape, dtype) = data.clone().into_parts();
        assert_eq!(
            TensorData::try_from_bytes(bytes, shape, dtype).unwrap(),
            data
        );

        let serialized = serde_json::to_string(&data).unwrap();
        let deserialized: TensorData = serde_json::from_str(&serialized).unwrap();
        assert_eq!(deserialized, data);
    }

    #[test]
    fn packed_quantized_scalar_roundtrips() {
        for store in [QuantStore::PackedU32(0), QuantStore::PackedNative(0)] {
            let scheme = QuantScheme::default()
                .with_store(store)
                .with_value(QuantValue::E2M1);
            let data = TensorData::quantized(vec![1i8], [0usize; 0], scheme, &[0.5], None);

            let serialized = serde_json::to_string(&data).unwrap();
            let deserialized: TensorData = serde_json::from_str(&serialized).unwrap();
            assert_eq!(deserialized, data);
        }
    }

    #[test]
    fn try_from_bytes_rejects_invalid_quantized_lengths_and_schemes() {
        let scheme = QuantScheme::default();
        let valid = TensorData::quantized(vec![0i8; 3], [3], scheme, &[1.0], None);
        let (bytes, shape, dtype) = valid.into_parts();
        assert!(TensorData::try_from_bytes(bytes.clone(), shape.clone(), dtype).is_ok());

        for len in [bytes.len() - 1, bytes.len() + 1] {
            assert!(matches!(
                TensorData::try_from_bytes_vec(vec![0; len], shape.clone(), dtype),
                Err(DataError::InvalidByteLength { .. })
            ));
        }

        let invalid_packed_dim = scheme.with_store(QuantStore::PackedU32(1));
        for shape in [Shape::new([1]), Shape::new([0usize; 0])] {
            assert!(matches!(
                TensorData::try_from_bytes_vec(
                    vec![0; 4],
                    shape,
                    DType::QFloat(invalid_packed_dim)
                ),
                Err(DataError::InvalidQuantizedLayout { .. })
            ));
        }

        assert!(matches!(
            TensorData::try_from_bytes_vec(vec![], [usize::MAX, 2], DType::QFloat(scheme)),
            Err(DataError::InvalidQuantizedLayout { .. })
        ));
    }

    #[test]
    fn try_from_bytes_rejects_blocks_past_the_rank() {
        let past_rank = QuantScheme::default()
            .with_levels([BlockScale::per_block([2, 1], crate::ScaleDtype::F32)]);

        assert!(matches!(
            TensorData::try_from_bytes_vec(vec![0; 8], [1], DType::QFloat(past_rank)),
            Err(DataError::InvalidQuantizedLayout { .. })
        ));
    }

    #[test]
    fn try_from_bytes_takes_a_coarser_level_by_row_at_its_length() {
        let scheme = QuantScheme::mxfp4_row_factored();
        let whole = TensorData::quantized(
            vec![0i8; 2 * 32],
            [2, 32],
            scheme,
            &[1.0, 1.0],
            Some(&[1.0, 1.0]),
        );
        let bytes = whole.as_bytes().to_vec();
        let short = bytes[..bytes.len() - 1].to_vec();

        assert!(TensorData::try_from_bytes_vec(bytes, [2, 32], DType::QFloat(scheme)).is_ok());
        assert!(matches!(
            TensorData::try_from_bytes_vec(short, [2, 32], DType::QFloat(scheme)),
            Err(DataError::InvalidByteLength { .. })
        ));
    }

    #[test]
    fn deserialization_rejects_invalid_quantized_length() {
        let invalid = TensorData::from_bytes_unchecked(
            Bytes::from_bytes_vec(vec![0; 3]),
            [4],
            DType::QFloat(QuantScheme::default().with_store(QuantStore::Native)),
        );
        let serialized = serde_json::to_string(&invalid).unwrap();

        assert!(serde_json::from_str::<TensorData>(&serialized).is_err());
    }

    #[test]
    fn try_from_bytes_accepts_packed_quantized_layout_per_row() {
        let scheme = QuantScheme::default()
            .with_value(QuantValue::Q4S)
            .with_store(QuantStore::PackedU32(0));
        let data = TensorData::quantized(vec![0i8; 9], [3, 3], scheme, &[1.0], None);
        let (bytes, shape, dtype) = data.into_parts();

        // Three rows each occupy one u32 word, followed by the per-tensor f32 scale.
        assert_eq!(bytes.len(), 3 * core::mem::size_of::<u32>() + 4);
        assert!(TensorData::try_from_bytes(bytes.clone(), shape.clone(), dtype).is_ok());
        for len in [bytes.len() - 1, bytes.len() + 1] {
            assert!(matches!(
                TensorData::try_from_bytes_vec(vec![0; len], shape.clone(), dtype),
                Err(DataError::InvalidByteLength { .. })
            ));
        }
    }

    #[test]
    fn try_from_bytes_accepts_zero_sized_quantized_tensors() {
        let per_tensor =
            TensorData::quantized(Vec::<i8>::new(), [0], QuantScheme::default(), &[1.0], None);
        let (bytes, shape, dtype) = per_tensor.into_parts();
        assert_eq!(bytes.len(), 4);
        assert!(TensorData::try_from_bytes(bytes, shape, dtype).is_ok());

        let per_block = QuantScheme::default()
            .with_store(QuantStore::Native)
            .with_levels([BlockScale::per_block([2], crate::ScaleDtype::F32)]);
        let empty = TensorData::quantized(Vec::<i8>::new(), [0], per_block, &[], None);
        let (bytes, shape, dtype) = empty.into_parts();
        assert!(bytes.is_empty());
        assert!(TensorData::try_from_bytes(bytes, shape, dtype).is_ok());
    }

    #[test]
    fn with_bytes_mut_allows_length_preserving_writes() {
        let mut a = TensorData::from([1.0f32, 2.0]);
        let mut b = TensorData::from([3i32]);

        TensorData::with_bytes_mut([&mut a, &mut b], |bytes| {
            assert_eq!(bytes.len(), 2);
            for bytes in bytes {
                bytes.fill(0);
            }
        });

        assert_eq!(a, TensorData::from([0.0f32, 0.0]));
        assert_eq!(b, TensorData::from([0i32]));
    }

    #[test]
    #[should_panic(expected = "length must not change")]
    fn with_bytes_mut_rejects_length_change() {
        let mut data = TensorData::from([1.0f32]);
        TensorData::with_bytes_mut([&mut data], |mut bytes| {
            bytes[0].extend_from_byte_slice(&[0; 4]);
        });
    }

    #[cfg(feature = "std")]
    #[test]
    fn with_bytes_mut_leaves_no_invalid_data_after_unwind() {
        use std::panic::{AssertUnwindSafe, catch_unwind};

        let empty = TensorData::new(Vec::<u8>::new(), [0]);

        // Length change detected after `f` returns.
        let mut changed = TensorData::from([1.0f32]);
        let mut unchanged = TensorData::from([2.0f32]);
        let result = catch_unwind(AssertUnwindSafe(|| {
            TensorData::with_bytes_mut([&mut changed, &mut unchanged], |mut bytes| {
                bytes[0].extend_from_byte_slice(&[0; 4]);
            })
        }));
        assert!(result.is_err());
        assert_eq!(changed, empty);
        assert_eq!(unchanged, TensorData::from([2.0f32]));

        // `f` panics after changing a length.
        let mut data = TensorData::from([1.0f32]);
        let result = catch_unwind(AssertUnwindSafe(|| {
            TensorData::with_bytes_mut([&mut data], |mut bytes| {
                bytes[0].extend_from_byte_slice(&[0; 4]);
                panic!("callback failed");
            })
        }));
        assert!(result.is_err());
        assert_eq!(data, empty);
    }

    #[test]
    fn try_view_propagates_storage_access_failure() {
        use alloc::boxed::Box;

        #[derive(Debug)]
        struct FailingController;

        impl AllocationController for FailingController {
            fn alloc_align(&self) -> usize {
                align_of::<f32>()
            }

            fn property(&self) -> AllocationProperty {
                AllocationProperty::Other
            }

            fn capacity(&self) -> usize {
                size_of::<f32>()
            }

            fn may_alias_mutable_storage(&self) -> bool {
                false
            }

            fn memory(&self, _policy: AccessPolicy) -> Result<&[MaybeUninit<u8>], AccessError> {
                Err(AccessError::Read("test read failure".into()))
            }

            unsafe fn memory_mut(
                &mut self,
                _policy: AccessPolicy,
            ) -> Result<&mut [MaybeUninit<u8>], AccessError> {
                Err(AccessError::Read("test write failure".into()))
            }
        }

        // SAFETY: The controller never exposes its inaccessible storage as initialized memory.
        let bytes =
            unsafe { Bytes::from_controller(Box::new(FailingController), size_of::<f32>()) };
        let data = TensorData::from_bytes(bytes, [1], DType::F32);

        assert!(matches!(
            data.try_view::<f32>(),
            Err(DataError::StorageAccess(AccessError::Read(reason))) if reason == "test read failure"
        ));
    }

    #[test]
    fn try_mut_view_validates_storage() {
        let mut invalid_representation =
            TensorData::from_bytes_unchecked(Bytes::from_bytes_vec(vec![0; 3]), [1], DType::F32);
        assert!(matches!(
            invalid_representation.try_mut_view::<f32>(),
            Err(DataError::InvalidRepresentation(_))
        ));
    }

    #[test]
    fn try_cast_propagates_invalid_storage() {
        let invalid_inplace =
            TensorData::from_bytes_unchecked(Bytes::from_bytes_vec(vec![0; 3]), [1], DType::F32);
        assert!(matches!(
            invalid_inplace.try_cast(DType::I32),
            Err(DataError::InvalidRepresentation(_))
        ));

        let invalid_clone =
            TensorData::from_bytes_unchecked(Bytes::from_bytes_vec(vec![0; 3]), [1], DType::F32);
        assert!(matches!(
            invalid_clone.try_cast(DType::F64),
            Err(DataError::InvalidRepresentation(_))
        ));

        let invalid_count =
            TensorData::from_bytes_unchecked(Bytes::from_bytes_vec(vec![0; 8]), [1], DType::F32);
        assert!(matches!(
            invalid_count.try_cast(DType::F64),
            Err(DataError::ElementCountMismatch {
                expected: 1,
                actual: 2
            })
        ));
    }

    #[test]
    fn try_cast_reports_unsupported_quantized_conversion() {
        let scheme = QuantScheme::default();
        let target = DType::QFloat(scheme);

        assert_eq!(
            TensorData::from([1.0f32]).try_cast(target),
            Err(DataError::UnsupportedConversion {
                from: DType::F32,
                to: target,
            })
        );

        let quantized = TensorData::quantized(vec![0i8], [1], scheme, &[1.0], None);
        assert_eq!(
            quantized.try_cast(DType::F32),
            Err(DataError::UnsupportedConversion {
                from: target,
                to: DType::F32,
            })
        );
    }

    #[test]
    #[should_panic(expected = "Expected data type")]
    fn test_tensor_data_expect_mut_view_dtype_mismatch() {
        let mut data = TensorData::from([[1.0, 2.0], [3.0, 4.0]]);
        let _view = data.mut_view::<i32>();
    }

    #[test]
    fn test_tensor_data_index_view() {
        let data = TensorData::from([[1.0, 2.0], [3.0, 4.0]]);
        let view = data.view::<f64>();

        assert_eq!(view.shape(), &data.shape);

        assert_eq!(view[&[0, 0]], 1.0);
        assert_eq!(view[&[0, 1]], 2.0);
        assert_eq!(view[&[1, 0]], 3.0);
        assert_eq!(view[&[1, 1]], 4.0);
    }

    #[test]
    fn test_tensor_data_index_mut_view() {
        let mut data = TensorData::from([[1.0, 2.0], [3.0, 4.0]]);
        let shape = data.shape.clone();

        let mut view = data.mut_view::<f64>();

        assert_eq!(view.shape(), &shape);

        assert_eq!(view[&[0, 0]], 1.0);
        assert_eq!(view[&[0, 1]], 2.0);
        assert_eq!(view[&[1, 0]], 3.0);
        assert_eq!(view[&[1, 1]], 4.0);

        view[&[0, 0]] = 10.0;
        assert_eq!(view[&[0, 0]], 10.0);
    }

    #[test]
    fn test_to_vec_as() {
        let data = TensorData::from([0.0f32, 1.0, 2.5]);

        // Same-dtype copy.
        assert_eq!(data.try_to_vec_as::<f32>().unwrap(), vec![0.0f32, 1.0, 2.5]);

        // Widening cast (different element size).
        assert_eq!(data.try_to_vec_as::<f64>().unwrap(), vec![0.0f64, 1.0, 2.5]);

        // Float to int cast (same element size) truncates.
        assert_eq!(data.try_to_vec_as::<i32>().unwrap(), vec![0i32, 1, 2]);

        // The source data is borrowed, not consumed.
        data.assert_eq(&TensorData::from([0.0f32, 1.0, 2.5]), true);
    }

    #[test]
    fn test_into_vec_as() {
        let data = TensorData::from([0i32, 1, 2, 3]);

        // Same-dtype conversion.
        assert_eq!(
            data.clone().try_into_vec_as::<i32>().unwrap(),
            vec![0i32, 1, 2, 3]
        );

        // Int to float cast.
        assert_eq!(
            data.clone().try_into_vec_as::<f32>().unwrap(),
            vec![0.0f32, 1.0, 2.0, 3.0]
        );

        // Narrowing int cast.
        assert_eq!(data.try_into_vec_as::<u8>().unwrap(), vec![0u8, 1, 2, 3]);
    }
}
