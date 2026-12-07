use burn_std::{DType, IntDType};
use core::ops::Range;

/// A half-open integer range described by the values it emits.
#[derive(Clone, Copy, Debug)]
pub struct SteppedIntRange {
    /// First value, or zero for an empty range.
    pub start: i64,
    /// Distance between values. Empty and singleton ranges use one.
    pub step: usize,
    /// Number of values emitted.
    pub len: usize,
}

impl SteppedIntRange {
    /// Normalizes the range for device generation and graph replay.
    ///
    /// # Panics
    ///
    /// Panics for a zero step, a length that does not fit the platform, or an
    /// emitted value outside the requested dtype.
    pub fn new(range: Range<i64>, step: usize, dtype: IntDType) -> Self {
        assert_ne!(step, 0, "arange step must be non-zero");
        if range.is_empty() {
            return Self {
                start: 0,
                step: 1,
                len: 0,
            };
        }

        let count = range.end.abs_diff(range.start).div_ceil(step as u64);
        let values = Self {
            start: range.start,
            step: if count == 1 { 1 } else { step },
            len: usize::try_from(count).expect("arange length exceeds usize"),
        };
        let max = i128::from(dtype.max_value());
        let min = if DType::from(dtype).is_uint() {
            0
        } else {
            -max - 1
        };
        let last = values.last();
        assert!(
            i128::from(values.start) >= min && i128::from(last) <= max,
            "arange values {}..={last} cannot be represented in {dtype:?}",
            values.start,
        );
        values
    }

    /// Reconstructs an exclusive bound immediately after the last emitted value.
    pub fn bounds(&self) -> Range<i64> {
        let end = if self.len == 0 {
            self.start
        } else {
            self.last().checked_add(1).expect("arange end exceeds i64")
        };
        self.start..end
    }

    fn last(&self) -> i64 {
        let distance = (self.len as u64 - 1)
            .checked_mul(self.step as u64)
            .expect("arange distance exceeds u64");
        self.start
            .checked_add_unsigned(distance)
            .expect("arange value exceeds i64")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_range_has_no_values_to_validate() {
        let range = SteppedIntRange::new(-3..-3, 7, IntDType::U32);
        assert_eq!(range.len, 0);
        assert_eq!(range.bounds(), 0..0);
    }

    #[test]
    #[should_panic(expected = "arange values -1..=0 cannot be represented in U32")]
    fn rejects_negative_unsigned_start() {
        SteppedIntRange::new(-1..1, 1, IntDType::U32);
    }

    #[test]
    #[should_panic(expected = "arange values 125..=128 cannot be represented in I8")]
    fn rejects_unrepresentable_last_value() {
        SteppedIntRange::new(125..130, 3, IntDType::I8);
    }
}
