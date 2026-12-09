use crate::{DType, IntDType};
use core::fmt;
use core::ops::{Range, RangeInclusive};
use num_traits::PrimInt;

/// A finite sequence of integers described by its start, positive step, and length.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IntRange {
    start: i64,
    step: u64,
    len: usize,
}

/// A bounded integer range that can be resolved with a step.
pub trait IntRangeArg {
    /// The error from converting the bounds and step into a sequence.
    type Error;

    /// Resolves the range into the values emitted when advancing by `step`.
    ///
    /// # Errors
    ///
    /// Returns an error if an endpoint does not fit in `i64`, the step is zero, or
    /// the number of emitted values exceeds `usize`.
    fn try_into_int_range(self, step: usize) -> Result<IntRange, Self::Error>;
}

/// An invalid bound, step, or length when constructing an integer range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IntRangeError<T> {
    /// An endpoint that does not fit in `i64`.
    Endpoint(T),
    /// A step of zero.
    ZeroStep,
    /// A number of emitted values that exceeds `usize`.
    LengthExceedsUsize(u128),
}

impl<T: fmt::Debug> fmt::Display for IntRangeError<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Endpoint(endpoint) => {
                write!(f, "Range endpoint {endpoint:?} does not fit in i64.")
            }
            Self::ZeroStep => f.write_str("arange step must be non-zero"),
            Self::LengthExceedsUsize(len) => {
                write!(f, "arange length exceeds usize ({len} values)")
            }
        }
    }
}

impl<T: fmt::Debug> core::error::Error for IntRangeError<T> {}

impl<T: PrimInt> IntRangeArg for Range<T> {
    type Error = IntRangeError<T>;

    fn try_into_int_range(self, step: usize) -> Result<IntRange, Self::Error> {
        let start = try_endpoint(self.start)?;
        let end = try_endpoint(self.end)?;
        let span = (i128::from(end) - i128::from(start)).max(0) as u128;
        IntRange::try_from_span(start, span, step)
    }
}

impl<T: PrimInt> IntRangeArg for RangeInclusive<T> {
    type Error = IntRangeError<T>;

    fn try_into_int_range(self, step: usize) -> Result<IntRange, Self::Error> {
        let start = try_endpoint(*self.start())?;
        let end = try_endpoint(*self.end())?;
        let span = if self.is_empty() {
            0
        } else {
            u128::from(end.abs_diff(start)) + 1
        };
        IntRange::try_from_span(start, span, step)
    }
}

impl<T: PrimInt> TryFrom<Range<T>> for IntRange {
    type Error = IntRangeError<T>;

    fn try_from(range: Range<T>) -> Result<Self, Self::Error> {
        range.try_into_int_range(1)
    }
}

impl<T: PrimInt> TryFrom<RangeInclusive<T>> for IntRange {
    type Error = IntRangeError<T>;

    fn try_from(range: RangeInclusive<T>) -> Result<Self, Self::Error> {
        range.try_into_int_range(1)
    }
}

#[rustversion::since(1.96)]
impl<T: PrimInt> IntRangeArg for core::range::Range<T> {
    type Error = IntRangeError<T>;

    fn try_into_int_range(self, step: usize) -> Result<IntRange, Self::Error> {
        Range::from(self).try_into_int_range(step)
    }
}

impl<T: PrimInt> IntRangeArg for core::range::RangeInclusive<T> {
    type Error = IntRangeError<T>;

    fn try_into_int_range(self, step: usize) -> Result<IntRange, Self::Error> {
        RangeInclusive::from(self).try_into_int_range(step)
    }
}

#[rustversion::since(1.96)]
impl<T: PrimInt> TryFrom<core::range::Range<T>> for IntRange {
    type Error = IntRangeError<T>;

    /// # Errors
    ///
    /// Returns an error if an endpoint does not fit in `i64` or the number of
    /// values exceeds `usize`.
    fn try_from(range: core::range::Range<T>) -> Result<Self, Self::Error> {
        range.try_into_int_range(1)
    }
}

impl<T: PrimInt> TryFrom<core::range::RangeInclusive<T>> for IntRange {
    type Error = IntRangeError<T>;

    /// # Errors
    ///
    /// Returns an error if an endpoint does not fit in `i64` or the number of
    /// values exceeds `usize`.
    fn try_from(range: core::range::RangeInclusive<T>) -> Result<Self, Self::Error> {
        range.try_into_int_range(1)
    }
}

fn try_endpoint<T: PrimInt>(endpoint: T) -> Result<i64, IntRangeError<T>> {
    endpoint.to_i64().ok_or(IntRangeError::Endpoint(endpoint))
}

impl IntRange {
    /// Takes every `step`th value from a half-open range.
    ///
    /// # Panics
    ///
    /// Panics if the step is zero or the number of values does not fit in `usize`.
    pub fn new(range: Range<i64>, step: usize) -> Self {
        range
            .try_into_int_range(step)
            .unwrap_or_else(|error| panic!("{error}"))
    }

    /// Constructs a sequence of exactly `len` values, including one ending at `i64::MAX`.
    ///
    /// # Panics
    ///
    /// Panics if the step is zero or the last value exceeds `i64::MAX`.
    pub fn from_parts(start: i64, step: u64, len: usize) -> Self {
        assert_ne!(step, 0, "arange step must be non-zero");
        let distance = len.saturating_sub(1) as u128 * u128::from(step);
        assert!(
            distance <= u128::from(start.abs_diff(i64::MAX)),
            "arange value exceeds i64"
        );
        Self {
            start: if len == 0 { 0 } else { start },
            step: if len <= 1 { 1 } else { step },
            len,
        }
    }

    /// First value, or zero for an empty sequence.
    pub fn start(&self) -> i64 {
        self.start
    }

    /// Distance between successive values, or one for empty and singleton sequences.
    pub fn step(&self) -> u64 {
        self.step
    }

    /// Number of values emitted.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the sequence emits no values.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Iterates over the emitted values in ascending order.
    pub fn iter(&self) -> impl DoubleEndedIterator<Item = i64> + ExactSizeIterator + '_ {
        (0..self.len).map(|index| self.start.wrapping_add_unsigned(index as u64 * self.step))
    }

    /// Returns whether the dtype can represent every emitted value.
    ///
    /// # Guarantees
    ///
    /// Empty ranges fit every integer dtype. Only the first and last emitted values
    /// are needed for nonempty ranges, so this check takes constant time.
    pub fn fits_dtype(&self, dtype: IntDType) -> bool {
        let Some(last) = self.iter().next_back() else {
            return true;
        };
        let max = i128::from(dtype.max_value());
        let min = if DType::from(dtype).is_uint() {
            0
        } else {
            -max - 1
        };
        i128::from(self.start) >= min && i128::from(last) <= max
    }

    /// Checks that the output dtype can represent every emitted value.
    ///
    /// # Panics
    ///
    /// Panics if either the first or last emitted value lies outside the dtype.
    pub fn validate_dtype(&self, dtype: IntDType) {
        assert!(
            self.fits_dtype(dtype),
            "arange values {}..={} cannot be represented in {dtype:?}",
            self.start,
            self.iter()
                .next_back()
                .expect("a range that fails the dtype check emits values"),
        );
    }
}

impl IntRange {
    fn try_from_span<T>(start: i64, span: u128, step: usize) -> Result<Self, IntRangeError<T>> {
        if step == 0 {
            return Err(IntRangeError::ZeroStep);
        }

        let len = span.div_ceil(step as u128);
        let len = usize::try_from(len).map_err(|_| IntRangeError::LengthExceedsUsize(len))?;
        Ok(Self::from_parts(start, step as u64, len))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;

    #[rustversion::since(1.96)]
    #[test]
    fn core_range_excludes_end() {
        let range = core::range::Range::from(2usize..6);
        let unit_step = IntRange::try_from(range).unwrap();
        let stepped = range.try_into_int_range(2).unwrap();

        assert_eq!(unit_step.iter().collect::<Vec<_>>(), [2, 3, 4, 5]);
        assert_eq!(stepped.iter().collect::<Vec<_>>(), [2, 4]);
    }

    #[test]
    fn core_range_inclusive_emits_end_when_step_lands_on_it() {
        let range = core::range::RangeInclusive::from(2..=6);
        let unit_step = IntRange::try_from(range).unwrap();
        let stepped = range.try_into_int_range(2).unwrap();

        assert_eq!(unit_step.iter().collect::<Vec<_>>(), [2, 3, 4, 5, 6]);
        assert_eq!(stepped.iter().collect::<Vec<_>>(), [2, 4, 6]);
    }

    #[test]
    fn rejects_unrepresentable_endpoints() {
        assert_eq!(
            IntRange::try_from(0..u64::MAX),
            Err(IntRangeError::Endpoint(u64::MAX))
        );
        assert_eq!(
            IntRange::try_from(i128::MIN..=0),
            Err(IntRangeError::Endpoint(i128::MIN))
        );
    }

    #[test]
    fn rejects_a_unit_step_range_whose_length_exceeds_usize() {
        assert_eq!(
            IntRange::try_from(i64::MIN..=i64::MAX),
            Err(IntRangeError::LengthExceedsUsize(1u128 << 64))
        );
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn applies_step_before_narrowing_the_inclusive_span() {
        let range = (i64::MIN..=i64::MAX)
            .try_into_int_range(usize::MAX)
            .unwrap();
        assert_eq!(
            range.iter().collect::<alloc::vec::Vec<_>>(),
            [i64::MIN, i64::MAX]
        );
    }

    #[test]
    fn empty_range_has_no_values_to_validate() {
        let range = IntRange::new(-3..-3, 7);
        assert_eq!(range.len, 0);
        range.validate_dtype(IntDType::U32);
    }

    #[test]
    fn fits_dtype_when_only_the_exclusive_bound_is_out_of_range() {
        assert!(IntRange::new(125..130, 5).fits_dtype(IntDType::I8));
    }

    #[test]
    #[should_panic(expected = "arange value exceeds i64")]
    fn rejects_unrepresentable_last_value_from_parts() {
        IntRange::from_parts(i64::MAX - 1, 2, 2);
    }

    #[test]
    #[should_panic(expected = "arange values -1..=0 cannot be represented in U32")]
    fn rejects_negative_unsigned_start() {
        IntRange::new(-1..1, 1).validate_dtype(IntDType::U32);
    }

    #[test]
    #[should_panic(expected = "arange values 125..=128 cannot be represented in I8")]
    fn rejects_unrepresentable_last_value() {
        IntRange::new(125..130, 3).validate_dtype(IntDType::I8);
    }
}
