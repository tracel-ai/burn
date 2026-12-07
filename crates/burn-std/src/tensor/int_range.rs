use crate::{DType, IntDType};
use core::ops::Range;

/// A finite sequence of integers described by its start, positive step, and length.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IntRange {
    start: i64,
    step: usize,
    len: usize,
}

impl IntRange {
    /// Takes every `step`th value from a half-open range.
    ///
    /// # Panics
    ///
    /// Panics if the step is zero or the number of values does not fit in `usize`.
    pub fn new(range: Range<i64>, step: usize) -> Self {
        assert_ne!(step, 0, "arange step must be non-zero");
        let distance = if range.is_empty() {
            0
        } else {
            range.end.abs_diff(range.start)
        };
        let len =
            usize::try_from(distance.div_ceil(step as u64)).expect("arange length exceeds usize");
        Self::from_parts(range.start, step, len)
    }

    /// Constructs a sequence of exactly `len` values, including one ending at `i64::MAX`.
    ///
    /// # Panics
    ///
    /// Panics if the step is zero or the last value exceeds `i64::MAX`.
    pub fn from_parts(start: i64, step: usize, len: usize) -> Self {
        assert_ne!(step, 0, "arange step must be non-zero");
        let distance = len.saturating_sub(1) as u128 * step as u128;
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
    pub fn step(&self) -> usize {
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
        (0..self.len).map(|index| {
            self.start
                .wrapping_add_unsigned(index as u64 * self.step as u64)
        })
    }

    /// Checks that the output dtype can represent every emitted value.
    ///
    /// # Panics
    ///
    /// Panics if either the first or last emitted value lies outside the dtype.
    pub fn validate_dtype(&self, dtype: IntDType) {
        let Some(last) = self.iter().next_back() else {
            return;
        };
        let max = i128::from(dtype.max_value());
        let min = if DType::from(dtype).is_uint() {
            0
        } else {
            -max - 1
        };
        assert!(
            i128::from(self.start) >= min && i128::from(last) <= max,
            "arange values {}..={last} cannot be represented in {dtype:?}",
            self.start,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_range_has_no_values_to_validate() {
        let range = IntRange::new(-3..-3, 7);
        assert_eq!(range.len, 0);
        range.validate_dtype(IntDType::U32);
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
