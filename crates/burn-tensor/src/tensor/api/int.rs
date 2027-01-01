use burn_backend::{ElementConversion, Scalar, ops::IntTensorOps};
use burn_dispatch::Dispatch;
use burn_std::{DType, IntRange, IntRangeArg};

use crate::{
    check,
    check::{TensorCheck, unwrap_checked},
};

use crate::{
    Cast, Device, Float, Int, Shape, Tensor, TensorCreationOptions, TensorData, cartesian_grid,
    ops::BridgeTensor,
};

impl Tensor<1, Int> {
    /// Creates a one-dimensional integer tensor from a bounded range.
    ///
    /// Both `start..end` and `start..=end` are accepted, including `usize` endpoints such as
    /// `0..tensor.dims()[0]`. The copyable `core::range::Range` and
    /// `core::range::RangeInclusive` types are also accepted.
    /// A preconfigured [`IntRange`] uses its own step.
    ///
    /// # Panics
    ///
    /// Panics if an endpoint does not fit in `i64`, an emitted value does not fit the output
    /// dtype, or the length exceeds `usize`.
    pub fn arange(
        range: impl TryInto<IntRange, Error: core::fmt::Display>,
        options: impl Into<TensorCreationOptions>,
    ) -> Self {
        let range = unwrap_checked(range.try_into(), "Arange");
        let opt = options.into();
        let dtype = opt.resolve_dtype::<Int>();
        Tensor::new(arange_impl(range, opt.device, dtype))
    }

    /// Creates a one-dimensional integer tensor from a bounded range with a positive step.
    ///
    /// Accepts the exclusive and inclusive range types supported by [`Self::arange`].
    /// An inclusive endpoint is emitted when the step lands on it.
    ///
    /// # Panics
    ///
    /// Panics if the step is zero, an endpoint does not fit in `i64`, an emitted value does
    /// not fit the output dtype, or the length exceeds `usize`.
    pub fn arange_step(
        range: impl IntRangeArg<Error: core::fmt::Display>,
        step: usize,
        options: impl Into<TensorCreationOptions>,
    ) -> Self {
        let range = unwrap_checked(range.try_into_int_range(step), "Arange Step");
        let opt = options.into();
        let dtype = opt.resolve_dtype::<Int>();
        Tensor::new(arange_step_impl(range, opt.device, dtype))
    }
}

impl<const D: usize> Tensor<D, Int> {
    /// Create a tensor from integers (i32), placing it on a given device.
    ///
    /// # Example
    ///
    /// ```rust
    /// use burn_tensor::{Tensor, Int};
    ///
    /// let device = Default::default();
    /// let _x: Tensor<1, Int> = Tensor::from_ints([1, 2], &device);
    /// let _y: Tensor<2, Int> = Tensor::from_ints([[1, 2], [3, 4]], &device);
    /// ```
    pub fn from_ints<A: Into<TensorData>>(ints: A, device: &Device) -> Self {
        Self::from_data(ints.into().convert::<i32>(), device)
    }

    /// Returns a new tensor with the same shape and device as the current tensor and the data
    /// cast to Float.
    ///
    /// # Example
    ///
    /// ```rust
    /// use burn_tensor::{Int, Tensor};
    ///
    /// let device = Default::default();
    /// let int_tensor = Tensor::<1, Int>::arange(0..5, &device);
    /// let float_tensor = int_tensor.float();
    /// ```
    pub fn float(self) -> Tensor<D, Float> {
        let device = self.device();
        Tensor::new(int_to_float_impl(self.primitive, device))
    }

    /// Generates a cartesian grid for the given tensor shape on the specified device.
    /// The generated tensor is of dimension `D2 = D + 1`, where each element at dimension D contains the cartesian grid coordinates for that element.
    ///
    /// # Arguments
    ///
    /// * `shape` - The shape specifying the dimensions of the tensor.
    /// * `device` - The device to create the tensor on.
    ///
    /// # Panics
    ///
    /// Panics if `D2` is not equal to `D+1`.
    ///
    /// # Examples
    ///
    /// ```rust
    ///    use burn_tensor::Int;
    ///    use burn_tensor::{Shape, Tensor};
    /// let device = Default::default();
    /// let result: Tensor<3, _> = Tensor::<2, Int>::cartesian_grid([2, 3], &device);
    /// println!("{}", result);
    /// ```
    pub fn cartesian_grid<S: Into<Shape>, const D2: usize>(
        shape: S,
        device: &Device,
    ) -> Tensor<D2, Int> {
        cartesian_grid::<S, D, D2>(shape, device)
    }

    /// Applies element wise square operation.
    ///
    #[cfg_attr(doc, doc = r#"$y_i = x_i * x_i$"#)]
    #[cfg_attr(not(doc), doc = "`y_i = x_i * x_i`")]
    pub fn square(self) -> Self {
        Self::new(square_impl(self.primitive))
    }

    /// Applies the bitwise logical and operation with each bit representing the integer.
    pub fn bitwise_and(self, other: Self) -> Self {
        Self::new(bitwise_and_impl(self.primitive, other.primitive))
    }

    /// Applies the bitwise logical or operation with another tensor.
    pub fn bitwise_or(self, other: Self) -> Self {
        Self::new(bitwise_or_impl(self.primitive, other.primitive))
    }

    /// Applies the bitwise logical xor operation with another tensor.
    pub fn bitwise_xor(self, other: Self) -> Self {
        Self::new(bitwise_xor_impl(self.primitive, other.primitive))
    }

    /// Applies the bitwise logical not operation.
    pub fn bitwise_not(self) -> Self {
        Self::new(bitwise_not_impl(self.primitive))
    }

    /// Applies the bitwise logical and operation with each bit in the scalar and the integers in the tensor.
    pub fn bitwise_and_scalar(self, other: impl ElementConversion) -> Self {
        let other = Scalar::new(other, &self.dtype());
        Self::new(bitwise_and_scalar_impl(self.primitive, other))
    }

    /// Applies the bitwise logical or operation with each bit in the scalar and the integers in the tensor.
    pub fn bitwise_or_scalar(self, other: impl ElementConversion) -> Self {
        let other = Scalar::new(other, &self.dtype());
        Self::new(bitwise_or_scalar_impl(self.primitive, other))
    }

    /// Applies bitwise logical xor operation with each bit in the scalar and the integers in the tensor.
    pub fn bitwise_xor_scalar(self, other: impl ElementConversion) -> Self {
        let other = Scalar::new(other, &self.dtype());
        Self::new(bitwise_xor_scalar_impl(self.primitive, other))
    }

    /// Applies the bitwise left shift operation with the integers in the tensor.
    ///
    /// Each shift amount is taken modulo the bit width of the tensor's dtype, like
    /// `wrapping_shl`. For `I32`, `-1` shifts by 31 and `32` shifts by 0.
    pub fn bitwise_left_shift(self, other: Self) -> Self {
        Self::new(bitwise_left_shift_impl(self.primitive, other.primitive))
    }

    /// Applies the bitwise right shift operation with the integers in the tensor.
    pub fn bitwise_right_shift(self, other: Self) -> Self {
        Self::new(bitwise_right_shift_impl(self.primitive, other.primitive))
    }

    /// Applies the bitwise left shift operation with the scalar.
    ///
    /// The shift amount is taken modulo the bit width of the tensor's dtype, like
    /// `wrapping_shl`. For `I32`, `-1` shifts by 31 and `32` shifts by 0.
    ///
    /// # Panics
    ///
    /// Panics if `other` cannot be converted to the tensor's kind of integer, such as a negative
    /// value for an unsigned tensor.
    pub fn bitwise_left_shift_scalar(self, other: impl ElementConversion) -> Self {
        let dtype = self.dtype();
        let other = wrap_shift_amount(Scalar::new(other, &dtype), &dtype);
        Self::new(bitwise_left_shift_scalar_impl(self.primitive, other))
    }

    /// Applies the bitwise right shift operation with the scalar.
    pub fn bitwise_right_shift_scalar(self, other: impl ElementConversion) -> Self {
        let other = Scalar::new(other, &self.dtype());
        Self::new(bitwise_right_shift_scalar_impl(self.primitive, other))
    }

    /// Converts a tensor to the specified data type.
    ///
    /// Supports both within-kind casting (e.g., `IntDType::I64`) and cross-kind casting
    /// (e.g., `FloatDType::F32` to produce a float tensor).
    ///
    /// This is a no-op when casting to the current dtype within the same kind.
    ///
    /// # Example
    ///
    /// ```rust
    /// use burn_tensor::{Tensor, Int, IntDType, FloatDType};
    ///
    /// let device = Default::default();
    /// let int_tensor = Tensor::<1, Int>::arange(0..5, &device);
    ///
    /// // Within-kind cast (int to int)
    /// let i64_tensor = int_tensor.clone().cast(IntDType::I64);
    ///
    /// // Cross-kind cast (int to float)
    /// let float_tensor = int_tensor.cast(FloatDType::F32);
    /// ```
    #[must_use]
    pub fn cast<T: Cast<D, Int>>(self, dtype: T) -> Tensor<D, T::OutputKind> {
        T::cast(self, dtype)
    }
}

// =========================================================================
// Non-generic implementation helpers (outlined from the generic API).
// See the crate-level docs for the rationale behind this pattern.
// =========================================================================

fn arange_impl(range: IntRange, device: Device, dtype: burn_std::DType) -> BridgeTensor {
    let dtype = dtype.into();
    check!(TensorCheck::arange_dtype("Arange", &range, dtype));
    let device = device.as_dispatch();

    // Preserve backend overrides for ordinary unit-step ranges.
    if range.step() == 1
        && let Some(end) = range.start().checked_add_unsigned(range.len() as u64)
    {
        return BridgeTensor::int(Dispatch::int_arange(range.start()..end, device, dtype));
    }

    BridgeTensor::int(Dispatch::int_arange_step(range, device, dtype))
}

fn arange_step_impl(range: IntRange, device: Device, dtype: burn_std::DType) -> BridgeTensor {
    let dtype = dtype.into();
    check!(TensorCheck::arange_dtype("Arange Step", &range, dtype));
    BridgeTensor::int(Dispatch::int_arange_step(
        range,
        device.as_dispatch(),
        dtype,
    ))
}

fn int_to_float_impl(p: BridgeTensor, device: Device) -> BridgeTensor {
    let out_dtype = device.get_or_init_settings().float_dtype;
    BridgeTensor::float(Dispatch::int_into_float(p.into(), out_dtype))
}
fn square_impl(tensor: BridgeTensor) -> BridgeTensor {
    BridgeTensor::int(Dispatch::int_square(tensor.into()))
}
fn bitwise_and_impl(lhs: BridgeTensor, rhs: BridgeTensor) -> BridgeTensor {
    BridgeTensor::int(Dispatch::bitwise_and(lhs.into(), rhs.into()))
}
fn bitwise_or_impl(lhs: BridgeTensor, rhs: BridgeTensor) -> BridgeTensor {
    BridgeTensor::int(Dispatch::bitwise_or(lhs.into(), rhs.into()))
}
fn bitwise_xor_impl(lhs: BridgeTensor, rhs: BridgeTensor) -> BridgeTensor {
    BridgeTensor::int(Dispatch::bitwise_xor(lhs.into(), rhs.into()))
}
fn bitwise_not_impl(p: BridgeTensor) -> BridgeTensor {
    BridgeTensor::int(Dispatch::bitwise_not(p.into()))
}
fn bitwise_and_scalar_impl(p: BridgeTensor, other: Scalar) -> BridgeTensor {
    BridgeTensor::int(Dispatch::bitwise_and_scalar(p.into(), other))
}
fn bitwise_or_scalar_impl(p: BridgeTensor, other: Scalar) -> BridgeTensor {
    BridgeTensor::int(Dispatch::bitwise_or_scalar(p.into(), other))
}
fn bitwise_xor_scalar_impl(p: BridgeTensor, other: Scalar) -> BridgeTensor {
    BridgeTensor::int(Dispatch::bitwise_xor_scalar(p.into(), other))
}
fn bitwise_left_shift_impl(lhs: BridgeTensor, rhs: BridgeTensor) -> BridgeTensor {
    BridgeTensor::int(Dispatch::bitwise_left_shift(lhs.into(), rhs.into()))
}
fn bitwise_right_shift_impl(lhs: BridgeTensor, rhs: BridgeTensor) -> BridgeTensor {
    BridgeTensor::int(Dispatch::bitwise_right_shift(lhs.into(), rhs.into()))
}
/// Reduces a shift amount modulo the bit width of `dtype`, so backends receive one in range.
fn wrap_shift_amount(amount: Scalar, dtype: &DType) -> Scalar {
    let mask = dtype.size() as u64 * 8 - 1;
    match amount {
        Scalar::Int(value) => Scalar::Int(value & mask as i64),
        Scalar::UInt(value) => Scalar::UInt(value & mask),
        other => other,
    }
}
fn bitwise_left_shift_scalar_impl(p: BridgeTensor, other: Scalar) -> BridgeTensor {
    BridgeTensor::int(Dispatch::bitwise_left_shift_scalar(p.into(), other))
}
fn bitwise_right_shift_scalar_impl(p: BridgeTensor, other: Scalar) -> BridgeTensor {
    BridgeTensor::int(Dispatch::bitwise_right_shift_scalar(p.into(), other))
}
