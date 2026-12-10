//! Preferred tensor layout hint attached during the `StorageLayout` phase: [`LayoutHint`].

/// Preferred axis permutation for an intermediate tensor produced inside a segment.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct LayoutHint {
    /// Axis permutation from logical order to preferred storage order (e.g. `[0, 2, 3, 1]` for
    /// NHWC on a 4D NCHW tensor).
    pub permutation: Vec<usize>,
}
