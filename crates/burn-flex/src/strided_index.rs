use crate::FlexBuf;
use crate::layout::Layout;
use alloc::vec;
use alloc::vec::Vec;

const STACK_RANK: usize = 8;

/// Iterator that yields linear indices for strided tensor access.
///
/// Handles non-contiguous tensors (including those with negative strides from flip)
/// by computing the correct storage index for each logical element position.
pub struct StridedIter<'a> {
    /// Current storage index (signed to handle negative strides)
    storage_index: isize,
    multi_index: [usize; STACK_RANK],
    multi_index_heap: Vec<usize>,
    // Shape and strides are hoisted out of the layout at construction:
    // `Shape` accessors live in an external crate and don't inline, so
    // going through the layout on every `next()` dominates the
    // per-element cost.
    shape: &'a [usize],
    strides: &'a [isize],
    remaining: usize,
}

impl<'a> StridedIter<'a> {
    /// Create a new strided iterator for the given layout.
    pub fn new(layout: &'a Layout) -> Self {
        let ndims = layout.num_dims();
        let (multi_index, multi_index_heap) = if ndims <= STACK_RANK {
            ([0usize; STACK_RANK], Vec::new())
        } else {
            ([0usize; STACK_RANK], vec![0; ndims])
        };
        Self {
            storage_index: layout.start_offset() as isize,
            multi_index,
            multi_index_heap,
            shape: &layout.shape()[..],
            strides: layout.strides(),
            remaining: layout.num_elements(),
        }
    }

    /// The base of each constant-stride run in logical order, with the length and stride that the
    /// runs share. Singleton axes never change the storage index.
    ///
    /// Apart from [`map_view`](Self::map_view), which is compiled for every operation, so that
    /// this is compiled once.
    #[inline(never)]
    fn runs(layout: &'a Layout) -> (Self, usize, isize) {
        let mut bases = Self::new(layout);
        let (mut len, mut stride) = (1, 1isize);
        if bases.remaining == 0 {
            return (bases, len, stride);
        }
        for d in (0..bases.shape.len()).rev() {
            let size = bases.shape[d];
            if len == 1 {
                stride = bases.strides[d];
            } else if size > 1 && stride.checked_mul(len.cast_signed()) != Some(bases.strides[d]) {
                break;
            }
            len *= size;
            bases.shape = &bases.shape[..d];
            bases.strides = &bases.strides[..d];
        }
        bases.remaining /= len;
        (bases, len, stride)
    }

    /// Map each constant-stride run in logical order, advancing the iterator
    /// only between runs.
    #[inline]
    pub(crate) fn map_view<E: Copy, R: bytemuck::Pod + Send + Sync>(
        layout: &'a Layout,
        src: &[E],
        op: impl Fn(E) -> R,
    ) -> FlexBuf<R> {
        let (bases, len, stride) = Self::runs(layout);
        let numel = bases.remaining * len;
        let mut out = FlexBuf::with_capacity(numel);
        let runs = out.spare_capacity_mut()[..numel].chunks_exact_mut(len);
        for (base, slots) in bases.zip(runs) {
            if stride == 1 {
                for (slot, &x) in slots.iter_mut().zip(&src[base..base + len]) {
                    slot.write(op(x));
                }
            } else {
                for (i, slot) in slots.iter_mut().enumerate() {
                    let at = base.cast_signed() + i.cast_signed() * stride;
                    slot.write(op(src[at.cast_unsigned()]));
                }
            }
        }
        // SAFETY: the runs cover the view, so each of the `numel` slots was written.
        unsafe { out.set_len(numel) };
        out
    }
}

impl Iterator for StridedIter<'_> {
    type Item = usize;

    fn next(&mut self) -> Option<usize> {
        if self.remaining == 0 {
            return None;
        }

        debug_assert!(
            self.storage_index >= 0,
            "StridedIter: negative storage index"
        );
        let idx = self.storage_index as usize;
        self.remaining -= 1;

        let n = self.shape.len();
        if n <= STACK_RANK {
            // Advance multi-index (last dimension first, like odometer)
            for d in (0..n).rev() {
                self.multi_index[d] += 1;
                if self.multi_index[d] < self.shape[d] {
                    self.storage_index += self.strides[d];
                    break;
                }
                // Wrap around this dimension
                self.multi_index[d] = 0;
                self.storage_index -= (self.shape[d] as isize - 1) * self.strides[d];
            }
        } else {
            for d in (0..n).rev() {
                self.multi_index_heap[d] += 1;
                if self.multi_index_heap[d] < self.shape[d] {
                    self.storage_index += self.strides[d];
                    break;
                }
                self.multi_index_heap[d] = 0;
                self.storage_index -= (self.shape[d] as isize - 1) * self.strides[d];
            }
        }

        Some(idx)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}

impl ExactSizeIterator for StridedIter<'_> {}

#[cfg(test)]
mod tests {
    use super::*;
    use burn_std::Shape;

    #[test]
    fn test_contiguous_iteration() {
        let layout = Layout::contiguous(Shape::from(vec![2, 3]));
        let indices: Vec<_> = StridedIter::new(&layout).collect();
        assert_eq!(indices, vec![0, 1, 2, 3, 4, 5]);
    }

    #[test]
    fn test_transposed_iteration() {
        // Original: [[0, 1, 2], [3, 4, 5]] (shape [2, 3], strides [3, 1])
        // Transposed: [[0, 3], [1, 4], [2, 5]] (shape [3, 2], strides [1, 3])
        let layout = Layout::contiguous(Shape::from(vec![2, 3])).transpose(0, 1);
        let indices: Vec<_> = StridedIter::new(&layout).collect();
        assert_eq!(indices, vec![0, 3, 1, 4, 2, 5]);
    }

    #[test]
    fn test_narrowed_iteration() {
        // Original: [[0, 1, 2, 3], [4, 5, 6, 7]] (shape [2, 4])
        // Narrowed dim=1, start=1, len=2: [[1, 2], [5, 6]]
        let layout = Layout::contiguous(Shape::from(vec![2, 4])).narrow(1, 1, 2);
        let indices: Vec<_> = StridedIter::new(&layout).collect();
        assert_eq!(indices, vec![1, 2, 5, 6]);
    }
}
