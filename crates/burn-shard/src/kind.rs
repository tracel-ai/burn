use burn_std::Slice;

/// What an op computes, as far as its sharding can tell: the planner derives an op's rule from
/// its kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpKind<'a> {
    /// Per element: each input has the output's last dims, of length 1 where it broadcasts.
    Elementwise(Linearity),
    /// Reads `dim` of its first input whole and treats every other dim independently, like
    /// softmax or cumsum. Further inputs broadcast against the first, like a norm's weight.
    AlongDim { dim: usize },
    /// Collapses `dims` of its one input.
    Reduction {
        dims: ReducedDims<'a>,
        kind: ReductionKind,
    },
    /// The matmul of its two inputs.
    Matmul,
    /// Drawn from the RNG, with no inputs.
    Random,
    /// Its input read in the output's shape.
    Reshape,
    /// Its input with two dims swapped.
    SwapDims { dim1: usize, dim2: usize },
    /// Its input with its dims in the order of `axes`.
    Permute { axes: &'a [usize] },
    /// The part of its input within `ranges`.
    Slice { ranges: &'a [Slice] },
    /// Its first input with its second written within `ranges`.
    SliceAssign { ranges: &'a [Slice] },
    /// Its inputs laid end to end along `dim`.
    Concat { dim: usize },
    /// Its input broadcast along its dims of length 1, and along new leading dims.
    Expand,
    /// The entries of its first input along `dim` at the indices of its second, which every
    /// member reads whole.
    Select { dim: usize },
    /// Its first input with its third written along `dim` at the indices of its second, which
    /// every member reads whole.
    SelectAssign { dim: usize },
    /// Its first input indexed along `dim` entry by entry by its second, then written with its
    /// third if it has one, like gather and scatter. Every input has the same number of dims.
    Index { dim: usize },
    /// The entries of its first input at the index tuples along its second's last dim, each tuple
    /// addressing its leading dims.
    GatherNd,
    /// Its first input with the entries of its third written at the index tuples along its
    /// second's last dim.
    ScatterNd,
    /// Its input reversed along `axes`.
    Flip { axes: &'a [usize] },
    /// Its input with `padding` before and after each dim.
    Pad { padding: &'a [(usize, usize)] },
    /// Its first input, of batch, channels, height and width, sampled at the points its second
    /// gives each batch entry.
    GridSample,
    /// Made from its output's shape alone, with no inputs, like zeros.
    Creation,
    /// Its first input quantized by the scales of its second, then by its third's per-tensor
    /// scale if it has one. Block scales have the input's dims, one entry per block.
    Quantize,
    /// Attention of a query, key and value, then an optional mask or bias, or both.
    Attention,
    /// Treats each entry of its first `leading` dims independently and reads the others whole,
    /// like a pool over batch and channels. Every input and the output have its first's leading
    /// dims.
    Spatial { leading: usize },
    /// Per element of its first input, each further input a `[C]` tensor holding one entry per
    /// channel of its dim 1, like a batch norm with its statistics.
    PerChannel,
    /// The rows of its first input, a table, at the indices of its second, each row a new last
    /// dim.
    Embedding,
    /// The gradient of an embedding's table, the shape of its first input: the rows of its second
    /// summed at the indices of its third.
    EmbeddingBackward,
    /// A convolution, or one of its gradients, with its channels cut into `groups`. A transposed
    /// one's weight holds its input channels first.
    Conv {
        pass: ConvPass,
        groups: usize,
        transposed: bool,
    },
}

/// What a convolution op computes, which names its inputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConvPass {
    /// The output, from its input, its weight and an optional bias.
    Forward,
    /// The input's gradient, from the input, the weight and the output's gradient.
    InputGrad,
    /// The weight's gradient, from the input, the weight and the output's gradient.
    WeightGrad,
    /// The bias's gradient, from the input, the bias and the output's gradient.
    BiasGrad,
}

/// Which inputs of an elementwise op a partial sum can pass through: its output stays partial
/// only where the op distributes over the sum.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Linearity {
    /// Linear in no input, like relu: a partial input is summed first.
    Nonlinear,
    /// Linear in every input at once: the output stays partial when every input is, like add.
    Linear,
    /// Linear in each input with the others fixed: one partial input among replicated ones
    /// keeps the output partial, like mul.
    Multilinear,
    /// Linear in one input with the others replicated, like a dividend.
    LinearIn { input: usize },
}

/// The dims a reduce op collapses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReducedDims<'a> {
    /// Every dim, down to a single element.
    All,
    /// These dims, each kept with length 1.
    Dims(&'a [usize]),
}

impl ReducedDims<'_> {
    pub fn contains(self, dim: usize) -> bool {
        match self {
            ReducedDims::All => true,
            ReducedDims::Dims(reduced) => reduced.contains(&dim),
        }
    }
}

/// What a reduce op computes, as far as a sharding can tell them apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReductionKind {
    /// The sum of a split dim is the sum of each member's sum.
    Sum,
    /// Linear like a sum, but each member's mean over its own shard is not a summand of the
    /// whole mean.
    Mean,
    /// Max, min, prod, argmax and the like: neither passes a partial sum through nor splits into
    /// summands.
    Nonlinear,
}

impl ReductionKind {
    pub fn is_linear(self) -> bool {
        matches!(self, ReductionKind::Sum | ReductionKind::Mean)
    }
}
