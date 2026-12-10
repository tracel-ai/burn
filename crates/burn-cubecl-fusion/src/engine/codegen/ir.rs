use super::tensor::GlobalTensor;
use crate::engine::codegen::{DynElem, DynSize, DynVector};
use burn_std::{
    BoolStore, DType, Shape, Strides, bf16, f16,
    quantization::{QuantScheme, QuantStore, QuantValue, ScaleDtype},
    strides,
};
use core::fmt::Display;
use cubecl::{
    ir::{ElemType, FloatKind, IntKind, UIntKind},
    prelude::{polyfills::set_polyfill, *},
};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Hash, PartialEq, Eq, Serialize, Deserialize, PartialOrd, Ord)]
/// Argument to a [fuse operation](FuseOp).
pub enum FuseArg {
    /// A readonly input tensor.
    Input(usize, FuseType, LayoutInfo),
    /// A readwrite output tensor.
    Output(usize, FuseType, LayoutInfo),
    /// A temporary local variable within a single [block](FuseBlockConfig).
    BlockLocal {
        /// The position of the current variable relative to all local variables within a single block.
        pos: usize,
        /// The type of the current variable.
        ty: FuseType,
    },
    /// A variable shared between multiple [block](FuseBlockConfig) that must have a compatible
    /// scope.
    MultiBlockLocal(MultiBlockPos, FuseType),
    /// A variable shared between multiple [blocks](FuseBlockConfig) within a global accessible
    /// scope.
    MultiBlockGlobal(MultiBlockPos, FuseType),
    /// A global scalar.
    Scalar(usize, FuseType),
    /// A global scalar used in a reshape operation.
    ///
    /// This is not a scalar defined by a user for computation, but a scalar defined as part of
    /// a reshape operation.
    ScalarShape(usize),
    /// Only constant that can be encoded into an u32 can be used as literal.
    Literal(usize, FuseType),
    /// A readonly input tensor that is reshaped.
    InputReshaped {
        original: Box<FuseArg>,
        shape: Vec<FuseArg>,
        broadcasted: bool,
    },
    /// A readonly input tensor with swapped dimensions.
    InputSwapDims {
        original: Box<FuseArg>,
        dims: (usize, usize),
        broadcasted: bool,
    },
}

/// Metadata of a variable shared between blocks.
#[derive(Clone, Debug, Hash, PartialEq, Eq, Serialize, Deserialize, PartialOrd, Ord)]
pub struct MultiBlockPos {
    /// The block position in all blocks included in a fused trace.
    pub block_pos: usize,
    /// The [FuseArg::BlockLocal] position in the block where the variable is first initialized.
    pub block_local_pos: usize,
}

#[derive(
    CubeType, Clone, Copy, Debug, Hash, PartialEq, Eq, Serialize, Deserialize, PartialOrd, Ord,
)]
/// Layout information.
pub enum LayoutInfo {
    /// The layout if the same as the reference.
    SameAsRef,
    /// The reference layout.
    IsRef,
    /// The layout if unknown.
    Unknown,
}

impl FuseArg {
    pub fn precision(&self) -> FuseType {
        *match self {
            FuseArg::Input(_, p, _) => p,
            FuseArg::BlockLocal { ty, .. } => ty,
            FuseArg::MultiBlockLocal(_, p) => p,
            FuseArg::MultiBlockGlobal(_, p) => p,
            FuseArg::Output(_, p, _) => p,
            FuseArg::Scalar(_, p) => p,
            FuseArg::Literal(_, p) => p,
            FuseArg::ScalarShape(_) => return FuseType::U32,
            FuseArg::InputReshaped { original, .. } => return original.precision(),
            FuseArg::InputSwapDims { original, .. } => return original.precision(),
        }
    }
}

impl CubeType for FuseArg {
    type ExpandType = Self;
}

impl IntoExpand for FuseArg {
    type Expand = Self;

    fn into_expand(self, _: &Scope) -> Self::Expand {
        self
    }
}

impl ExpandTypeClone for FuseArg {
    fn clone_unchecked(&self) -> Self {
        self.clone()
    }
}

impl AsRefExpand for FuseArg {
    fn __expand_ref_method(&self, _: &Scope) -> &Self {
        self
    }
}

impl AsMutExpand for FuseArg {
    fn __expand_ref_mut_method(&mut self, _: &Scope) -> &mut Self {
        self
    }
}

impl PlaceExpand for FuseArg {
    fn create_mut_place(self, _context: &Scope) -> Self {
        self
    }

    fn read_place(self, _context: &Scope) -> Self {
        self
    }
}

impl IntoRuntime for FuseArg {
    fn __expand_runtime_method(self, _context: &Scope) -> Self::ExpandType {
        self
    }
}

impl CubeDebug for FuseArg {}

#[derive(CubeType, Clone, Debug, Hash, PartialEq, Eq, Serialize, Deserialize)]
/// Operations that can be executed and fused automatically using a fuse-on-read and/or
/// fuse-on-write strategy.
pub enum FuseOp {
    Add(BinaryFuseArgs),
    Sub(BinaryFuseArgs),
    Mul(BinaryFuseArgs),
    Div(BinaryFuseArgs),
    Powf(BinaryFuseArgs),
    Abs(UnaryFuseArgs),
    Exp(UnaryFuseArgs),
    Log(UnaryFuseArgs),
    Log1p(UnaryFuseArgs),
    Expm1(UnaryFuseArgs),
    Cos(UnaryFuseArgs),
    Sin(UnaryFuseArgs),
    Tanh(UnaryFuseArgs),
    Erf(UnaryFuseArgs),
    Sqrt(UnaryFuseArgs),
    Recip(UnaryFuseArgs),
    Assign(UnaryFuseArgs),
    Equal(BinaryFuseArgs),
    Lower(BinaryFuseArgs),
    Greater(BinaryFuseArgs),
    LowerEqual(BinaryFuseArgs),
    Rem(BinaryFuseArgs),
    Fmod(BinaryFuseArgs),
    GreaterEqual(BinaryFuseArgs),
    BitwiseAnd(BinaryFuseArgs),
    BitwiseOr(BinaryFuseArgs),
    BitwiseXor(BinaryFuseArgs),
    BitwiseLeftShift(BinaryFuseArgs),
    BitwiseRightShift(BinaryFuseArgs),
    BitwiseNot(UnaryFuseArgs),
    Clamp {
        input: FuseArg,
        min: FuseArg,
        max: FuseArg,
        out: FuseArg,
    },
    ConditionalAssign {
        cond: FuseArg,
        lhs: FuseArg,
        rhs: FuseArg,
        out: FuseArg,
    },
    Gather {
        input: FuseArg,
        indices: FuseArg,
        output: FuseArg,
        dim: usize,
    },
    Select {
        input: FuseArg,
        indices: FuseArg,
        output: FuseArg,
        dim: usize,
    },
    Cat {
        inputs: Vec<FuseArg>,
        output: FuseArg,
        dim: usize,
    },
    Dequantize {
        values: FuseArg,
        params: FuseArg,
        output: FuseArg,
        scheme: QuantSchemeFuse,
    },
    /// Floating-point power with an i32 exponent.
    Powi(BinaryFuseArgs),
    IsNan(UnaryFuseArgs),
    BoolOr(BinaryFuseArgs),
    Arange {
        start: FuseArg,
        step: FuseArg,
        out: FuseArg,
    },
    Sign(UnaryFuseArgs),
}

impl Display for FuseOp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FuseOp::Add(args) => write!(f, "{} = {} + {}", args.out, args.lhs, args.rhs),
            FuseOp::Sub(args) => write!(f, "{} = {} - {}", args.out, args.lhs, args.rhs),
            FuseOp::Mul(args) => write!(f, "{} = {} * {}", args.out, args.lhs, args.rhs),
            FuseOp::Div(args) => write!(f, "{} = {} / {}", args.out, args.lhs, args.rhs),
            FuseOp::Powf(args) => write!(f, "{} = powf({}, {})", args.out, args.lhs, args.rhs),
            FuseOp::Powi(args) => write!(f, "{} = powi({}, {})", args.out, args.lhs, args.rhs),
            FuseOp::IsNan(args) => write!(f, "{} = is_nan({})", args.out, args.input),
            FuseOp::BoolOr(args) => write!(f, "{} = {} || {}", args.out, args.lhs, args.rhs),
            FuseOp::Arange { start, step, out } => write!(f, "{out} = arange({start}, {step})"),
            FuseOp::Sign(args) => write!(f, "{} = sign({})", args.out, args.input),
            FuseOp::Abs(args) => write!(f, "{} = abs({})", args.out, args.input),
            FuseOp::Exp(args) => write!(f, "{} = exp({})", args.out, args.input),
            FuseOp::Log(args) => write!(f, "{} = log({})", args.out, args.input),
            FuseOp::Log1p(args) => write!(f, "{} = log1p({})", args.out, args.input),
            FuseOp::Expm1(args) => write!(f, "{} = expm1({})", args.out, args.input),
            FuseOp::Cos(args) => write!(f, "{} = cos({})", args.out, args.input),
            FuseOp::Sin(args) => write!(f, "{} = sin({})", args.out, args.input),
            FuseOp::Tanh(args) => write!(f, "{} = tanh({})", args.out, args.input),
            FuseOp::Erf(args) => write!(f, "{} = erf({})", args.out, args.input),
            FuseOp::Sqrt(args) => write!(f, "{} = sqrt({})", args.out, args.input),
            FuseOp::Recip(args) => write!(f, "{} = recip({})", args.out, args.input),
            FuseOp::Assign(args) => write!(f, "{} = {}", args.out, args.input),
            FuseOp::Equal(args) => write!(f, "{} = {} == {}", args.out, args.lhs, args.rhs),
            FuseOp::Lower(args) => write!(f, "{} = {} < {}", args.out, args.lhs, args.rhs),
            FuseOp::Greater(args) => write!(f, "{} = {} > {}", args.out, args.lhs, args.rhs),
            FuseOp::LowerEqual(args) => write!(f, "{} = {} <= {}", args.out, args.lhs, args.rhs),
            FuseOp::Rem(args) => write!(f, "{} = {} % {}", args.out, args.lhs, args.rhs),
            FuseOp::Fmod(args) => {
                write!(f, "{} = fmod({}, {})", args.out, args.lhs, args.rhs)
            }
            FuseOp::GreaterEqual(args) => write!(f, "{} = {} >= {}", args.out, args.lhs, args.rhs),
            FuseOp::BitwiseAnd(args) => write!(f, "{} = {} & {}", args.out, args.lhs, args.rhs),
            FuseOp::BitwiseOr(args) => write!(f, "{} = {} | {}", args.out, args.lhs, args.rhs),
            FuseOp::BitwiseXor(args) => write!(f, "{} = {} ^ {}", args.out, args.lhs, args.rhs),
            FuseOp::BitwiseLeftShift(args) => {
                write!(f, "{} = {} << {}", args.out, args.lhs, args.rhs)
            }
            FuseOp::BitwiseRightShift(args) => {
                write!(f, "{} = {} >> {}", args.out, args.lhs, args.rhs)
            }
            FuseOp::BitwiseNot(args) => write!(f, "{} = !{}", args.out, args.input),
            FuseOp::Clamp {
                input,
                min,
                max,
                out,
            } => write!(f, "{} = clamp({}, min={}, max={})", out, input, min, max),
            FuseOp::ConditionalAssign {
                cond,
                lhs,
                rhs,
                out,
            } => write!(
                f,
                "{} = select(cond={}, lhs={}, rhs={})",
                out, cond, lhs, rhs
            ),
            FuseOp::Gather {
                input,
                indices,
                output,
                dim,
            } => write!(
                f,
                "{} = gather(input={}, indices={}, dim={})",
                output, input, indices, dim
            ),
            FuseOp::Select {
                input,
                indices,
                output,
                dim,
            } => write!(
                f,
                "{} = select(input={}, indices={}, dim={})",
                output, input, indices, dim
            ),
            FuseOp::Cat {
                inputs,
                output,
                dim,
            } => {
                write!(f, "{output} = cat(inputs=[")?;
                for (i, input) in inputs.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{input}")?;
                }
                write!(f, "], dim={dim})")
            }
            FuseOp::Dequantize {
                values,
                params,
                output,
                scheme: _,
            } => write!(
                f,
                "{} = dequantize(values={}, params={})",
                output, values, params
            ),
        }
    }
}

#[derive(
    CubeType, CubeLaunch, Clone, Debug, Hash, PartialEq, Eq, Serialize, Deserialize, PartialOrd, Ord,
)]
pub struct QuantSchemeFuse {
    #[cube(comptime)]
    pub(crate) scheme: QuantScheme,
}

impl FuseOp {
    /// Element type used for the computation.
    pub(crate) fn cmp_elem(&self) -> ElemType {
        match self {
            FuseOp::Add(op) => op.lhs.precision().into_elem(),
            FuseOp::Sub(op) => op.lhs.precision().into_elem(),
            FuseOp::Mul(op) => op.lhs.precision().into_elem(),
            FuseOp::Div(op) => op.lhs.precision().into_elem(),
            FuseOp::Powf(op) => op.lhs.precision().into_elem(),
            FuseOp::Powi(op) => op.lhs.precision().into_elem(),
            FuseOp::IsNan(op) => op.input.precision().into_elem(),
            FuseOp::BoolOr(_) => ElemType::Bool,
            FuseOp::Sign(op) | FuseOp::Abs(op) => op.out.precision().into_elem(),
            FuseOp::Exp(op) => op.out.precision().into_elem(),
            FuseOp::Log(op) => op.out.precision().into_elem(),
            FuseOp::Log1p(op) => op.out.precision().into_elem(),
            FuseOp::Expm1(op) => op.out.precision().into_elem(),
            FuseOp::Cos(op) => op.out.precision().into_elem(),
            FuseOp::Sin(op) => op.out.precision().into_elem(),
            FuseOp::Tanh(op) => op.out.precision().into_elem(),
            FuseOp::Erf(op) => op.out.precision().into_elem(),
            FuseOp::Recip(op) => op.out.precision().into_elem(),
            FuseOp::Sqrt(op) => op.out.precision().into_elem(),
            FuseOp::Assign(op) => op.out.precision().into_elem(),
            FuseOp::Equal(op) => op.lhs.precision().into_elem(),
            FuseOp::Lower(op) => op.lhs.precision().into_elem(),
            FuseOp::Greater(op) => op.lhs.precision().into_elem(),
            FuseOp::LowerEqual(op) => op.lhs.precision().into_elem(),
            FuseOp::GreaterEqual(op) => op.lhs.precision().into_elem(),
            FuseOp::BitwiseAnd(op) => op.lhs.precision().into_elem(),
            FuseOp::BitwiseOr(op) => op.lhs.precision().into_elem(),
            FuseOp::BitwiseXor(op) => op.lhs.precision().into_elem(),
            FuseOp::BitwiseLeftShift(op) => op.lhs.precision().into_elem(),
            FuseOp::BitwiseRightShift(op) => op.lhs.precision().into_elem(),
            FuseOp::BitwiseNot(op) => op.out.precision().into_elem(),
            FuseOp::Arange { out, .. } | FuseOp::ConditionalAssign { out, .. } => {
                out.precision().into_elem()
            }
            FuseOp::Gather { output, .. } => output.precision().into_elem(),
            FuseOp::Select { output, .. } => output.precision().into_elem(),
            FuseOp::Cat { output, .. } => output.precision().into_elem(),
            FuseOp::Dequantize { output, .. } => output.precision().into_elem(),
            FuseOp::Rem(op) => op.out.precision().into_elem(),
            FuseOp::Fmod(op) => op.out.precision().into_elem(),
            FuseOp::Clamp { out, .. } => out.precision().into_elem(),
        }
    }

    pub(crate) fn cmp_storage_ty(&self) -> ElemType {
        self.cmp_elem()
    }
}

#[derive(CubeType, CubeLaunch, Default, Clone)]
#[expand(derive(Clone))]
/// Global arguments that are used for fusing [fuse operations](FuseOp).
pub struct GlobalArgs {
    /// Tensors that are stored in global memory.
    pub tensors: Sequence<GlobalTensor>,
    /// Scalars that are stored in global memory.
    pub scalars: Sequence<InputScalar>,
    /// To be used to perform reshape inside a fused kernel.
    pub reshapes: Sequence<usize>,
    /// When there are no metadata as a reference layout, we provide runtime shape/strides in this
    /// sequence instead.
    pub runtime_layouts: Sequence<usize>,
    /// Segment boundaries and read layouts in block and operation order.
    pub concats: Sequence<ConcatArgs>,
    /// Variables shared between blocks.
    pub variables: MultiBlockVariables,
}

impl GlobalArgsLaunch {
    pub fn required_address_type(&self) -> AddressType {
        self.tensors
            .values
            .iter()
            .map(|it| it.address_type)
            .max()
            .unwrap_or_default()
    }

    /// Whether any tensor argument in this list aliases an input buffer by argument position.
    pub(crate) fn has_alias(&self) -> bool {
        self.tensors
            .values
            .iter()
            .any(|it| matches!(it.tensor, TensorArg::Alias { .. }))
    }

    /// Clone these global arguments without aliases; returns `None` if `include_tensors` is true
    /// and any tensor entry is an alias.
    pub(crate) fn clone_without_alias(&self, include_tensors: bool) -> Option<Self> {
        let mut tensors = SequenceArg::new();
        if include_tensors {
            for item in &self.tensors.values {
                let tensor = match &item.tensor {
                    TensorArg::Handle { handle } => TensorArg::Handle {
                        handle: handle.clone(),
                    },
                    TensorArg::Alias { .. } => return None,
                };
                tensors.push(super::tensor::GlobalTensorArg::new(
                    tensor,
                    item.ty,
                    item.broadcasted,
                    item.address_type,
                ));
            }
        }
        let mut scalars = SequenceArg::new();
        for scalar in &self.scalars.values {
            scalars.push(*scalar);
        }
        let mut reshapes = SequenceArg::new();
        for &extent in &self.reshapes.values {
            reshapes.push(extent);
        }
        let mut runtime_layouts = SequenceArg::new();
        for &val in &self.runtime_layouts.values {
            runtime_layouts.push(val);
        }
        let mut concats = SequenceArg::new();
        for concat in &self.concats.values {
            let mut boundaries = SequenceArg::new();
            for &end in &concat.boundaries.values {
                boundaries.push(end);
            }
            concats.push(ConcatArgsLaunch {
                boundaries,
                whole_vectors: concat.whole_vectors,
                contiguous: concat.contiguous,
            });
        }
        Some(Self {
            tensors,
            scalars,
            reshapes,
            runtime_layouts,
            concats,
            variables: (),
        })
    }
}

/// Variables shared between blocks.
#[derive(CubeType, Default, Clone)]
#[expand(derive(Clone))]
pub struct MultiBlockVariables {
    variables: Registry<usize, Registry<usize, RuntimeCell<DynVector>>>,
}

#[cube]
impl MultiBlockVariables {
    /// Initializes the variable with the given key and vector size.
    ///
    /// # Notes
    ///
    /// The type of [`DynElem`] must be set before calling this function.
    pub fn init(&mut self, #[comptime] key: MultiBlockPos) {
        let mut registers =
            Registry::<usize, Registry<usize, RuntimeCell<DynVector>>>::find_or_default::<usize>(
                &mut self.variables,
                key.block_pos,
            );
        let cell = RuntimeCell::new(Vector::empty());
        registers.insert(key.block_local_pos, cell);
    }

    /// Read the variable using the provided key.
    ///
    /// # Notes
    ///
    /// The variable must be initialized.
    pub fn read(&self, #[comptime] key: MultiBlockPos) -> DynVector {
        let registers = self.variables.find(key.block_pos);
        let cell = registers.find(key.block_local_pos);
        cell.read()
    }

    /// Write to the variable using the provided key and value.
    ///
    /// # Notes
    ///
    /// The variable must be initialized.
    pub fn write(&mut self, #[comptime] key: MultiBlockPos, value: DynVector) {
        let registers = self.variables.find(key.block_pos);
        // Try find for local(visibility) registers.
        let cell = registers.find(key.block_local_pos);
        cell.store(value);
    }
}

// Because we only create it DURING compilation, not as a real launch arg.
unsafe impl Send for MultiBlockVariables {}
unsafe impl Sync for MultiBlockVariables {}

impl LaunchArg for MultiBlockVariables {
    type RuntimeArg = ();
    type CompilationArg = ();

    fn register(_arg: Self::RuntimeArg, _launcher: &mut KernelLauncher) {}

    fn expand(
        _arg: &Self::CompilationArg,
        _builder: &mut KernelBuilder,
    ) -> <Self as CubeType>::ExpandType {
        MultiBlockVariablesExpand {
            variables: Default::default(),
        }
    }
}

// `GlobalArgsLaunch` is generated by `CubeLaunch`, so a `derive` cannot be
// attached to it even though every field is now `Default`.
#[allow(clippy::derivable_impls)]
impl Default for GlobalArgsLaunch {
    fn default() -> Self {
        Self {
            tensors: Default::default(),
            scalars: Default::default(),
            reshapes: Default::default(),
            variables: Default::default(),
            runtime_layouts: Default::default(),
            concats: Default::default(),
        }
    }
}

impl core::fmt::Debug for GlobalArgsLaunch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "({:?})", self.tensors.values)
    }
}

impl GlobalArgsLaunch {
    /// Get the shape of the given [argument](FuseArg).
    ///
    /// # Panics
    ///
    /// If the argument doesn't have an handle.
    pub fn shape(&self, arg: &FuseArg) -> Shape {
        match self.resolve_arg(arg) {
            TensorArg::Handle { handle, .. } => handle.shape.clone(),
            TensorArg::Alias { shape, .. } => shape.clone(),
        }
    }

    /// Shape used by the reference tensor.
    pub fn shape_ref(&self, ref_layout: &RefLayout, rank: usize) -> Shape {
        match ref_layout {
            RefLayout::Concrete(arg) => self.shape(arg),
            RefLayout::Virtual(layout) => match layout {
                VirtualLayout::SwapDims(original, dims) => {
                    let mut shape = self.shape(original);
                    shape.swap(dims.0, dims.1);
                    shape
                }
                VirtualLayout::Reshaped { reshape_pos } => {
                    let start = *reshape_pos * rank;
                    let end = start + rank;
                    self.reshapes.values[start..end].iter().copied().collect()
                }
                VirtualLayout::Shape(original) => self.shape(original),
                VirtualLayout::Runtime { pos } => {
                    let start = (*pos * 2) * rank;
                    let end = start + rank;
                    self.runtime_layouts.values[start..end]
                        .iter()
                        .copied()
                        .collect()
                }
            },
        }
    }

    /// Get the strides of the given [argument](FuseArg).
    ///
    /// # Panics
    ///
    /// If the argument doesn't have an handle.
    pub fn strides(&self, arg: &FuseArg) -> Strides {
        match self.resolve_arg(arg) {
            TensorArg::Handle { handle, .. } => handle.strides.clone(),
            TensorArg::Alias { strides, .. } => strides.clone(),
        }
    }

    pub fn strides_ref(&self, ref_layout: &RefLayout, rank: usize) -> Strides {
        match ref_layout {
            RefLayout::Concrete(arg) => self.strides(arg),
            // When not concrete, we operate on the contiguous layout.
            _ => {
                let shape = self.shape_ref(ref_layout, rank);
                let mut strides = strides![0; shape.len()];

                let mut current = 1;
                shape.iter().enumerate().rev().for_each(|(index, val)| {
                    strides[index] = current;
                    current *= val;
                });

                strides
            }
        }
    }

    /// Get the vector size of the given [argument](FuseArg).
    ///
    /// # Panics
    ///
    /// If the argument doesn't have an handle.
    pub fn vector_size(&self, arg: &FuseArg) -> VectorSize {
        match arg {
            FuseArg::Input(pos, _, _) => self.tensors.values[*pos].ty.vector_size(),
            FuseArg::Output(pos, _, _) => self.tensors.values[*pos].ty.vector_size(),
            other => panic!("Arg not found: {other:?}"),
        }
    }

    /// Resolve the [argument](FuseArg) to a [tensor argument](TensorArg).
    ///
    /// # Panics
    ///
    /// If the argument isn't a global input or output tensor.
    pub fn resolve_arg(&self, arg: &FuseArg) -> &TensorArg {
        match arg {
            FuseArg::Input(pos, _, _) => &self.tensors.values[*pos].tensor,
            FuseArg::Output(pos, _, _) => &self.tensors.values[*pos].tensor,
            other => panic!("Arg not found: {other:?}"),
        }
    }
}

#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
/// Keep track of all local variables that are used as arguments in fused
/// [operations](FuseOp).
pub struct LocalArgs {
    pub l_f64: Registry<usize, Vector<f64, DynSize>>,
    pub l_f32: Registry<usize, Vector<f32, DynSize>>,
    pub l_f16: Registry<usize, Vector<f16, DynSize>>,
    pub l_bf16: Registry<usize, Vector<bf16, DynSize>>,
    pub l_i64: Registry<usize, Vector<i64, DynSize>>,
    pub l_i32: Registry<usize, Vector<i32, DynSize>>,
    pub l_i16: Registry<usize, Vector<i16, DynSize>>,
    pub l_i8: Registry<usize, Vector<i8, DynSize>>,
    pub l_u64: Registry<usize, Vector<u64, DynSize>>,
    pub l_u32: Registry<usize, Vector<u32, DynSize>>,
    pub l_u16: Registry<usize, Vector<u16, DynSize>>,
    pub l_u8: Registry<usize, Vector<u8, DynSize>>,
    pub ref_shape: Box<[usize]>,
    pub ref_strides: Box<[usize]>,
    #[cube(comptime)]
    pub ref_vector_size: VectorSize,
}

#[cube]
impl LocalArgs {
    /// Creates a new [LocalArgs] container.
    pub fn new(
        ref_shape: &[usize],
        ref_strides: &[usize],
        #[comptime] ref_vector_size: VectorSize,
    ) -> LocalArgs {
        LocalArgs {
            l_f64: Registry::<usize, Vector<f64, DynSize>>::new(),
            l_f32: Registry::<usize, Vector<f32, DynSize>>::new(),
            l_f16: Registry::<usize, Vector<f16, DynSize>>::new(),
            l_bf16: Registry::<usize, Vector<bf16, DynSize>>::new(),
            l_i64: Registry::<usize, Vector<i64, DynSize>>::new(),
            l_i32: Registry::<usize, Vector<i32, DynSize>>::new(),
            l_i16: Registry::<usize, Vector<i16, DynSize>>::new(),
            l_i8: Registry::<usize, Vector<i8, DynSize>>::new(),
            l_u64: Registry::<usize, Vector<u64, DynSize>>::new(),
            l_u32: Registry::<usize, Vector<u32, DynSize>>::new(),
            l_u16: Registry::<usize, Vector<u16, DynSize>>::new(),
            l_u8: Registry::<usize, Vector<u8, DynSize>>::new(),
            ref_shape: unsafe { ref_shape.as_boxed_unchecked() },
            ref_strides: unsafe { ref_strides.as_boxed_unchecked() },
            ref_vector_size,
        }
    }
}

#[derive(CubeType, Clone, Debug, Hash, PartialEq, Eq, Serialize, Deserialize)]
/// Unary [fuse operation](FuseOp) arguments.
pub struct UnaryFuseArgs {
    pub input: FuseArg,
    pub out: FuseArg,
}

#[derive(CubeType, Clone, Debug, Hash, PartialEq, Eq, Serialize, Deserialize)]
/// Binary [fuse operation](FuseOp) arguments.
pub struct BinaryFuseArgs {
    pub lhs: FuseArg,
    pub rhs: FuseArg,
    pub out: FuseArg,
}

#[derive(
    CubeType, Clone, Copy, Debug, Hash, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize,
)]
/// Precisions supported by [fuse operations](FuseOp).
///
/// This is a custom type instead of [ElemType] so it can implement [CubeType]
/// and restricts the supported types for fusion.
pub enum FuseType {
    F64,
    F32,
    Flex32,
    F16,
    BF16,
    I64,
    I32,
    I16,
    I8,
    U64,
    U32,
    U16,
    U8,
}

/// Runtime segment boundaries and compile-time layout decisions for one concat.
#[derive(CubeType, CubeLaunch, Clone)]
#[expand(derive(Clone))]
pub struct ConcatArgs {
    /// Exclusive ends of all but the last input along the concat axis.
    pub boundaries: Sequence<usize>,
    /// Each output vector lies wholly inside a segment.
    #[cube(comptime)]
    pub whole_vectors: bool,
    /// Inputs and reference both follow contiguous logical dimension order.
    #[cube(comptime)]
    pub contiguous: bool,
}

#[derive(Clone, Debug, Hash, PartialEq, Eq, Serialize, Deserialize)]
/// Configuration that encapsulates all comptime information necessary for element wise fusion.
pub struct FuseBlockConfig {
    pub rank: usize,
    pub ref_layout: RefLayout,
    pub ops: Vec<FuseOp>,
    /// Number of entries in [`GlobalArgs::concats`] that precede this block.
    pub concat_args_offset: usize,
    pub width: VectorSize,
    /// The axis a vector of [width](Self::width) elements runs along.
    ///
    /// This is `rank - 1` while the reference layout is in logical dimension order,
    /// and the dimension the reference is innermost along when it is permuted. The
    /// aligned read and write paths walk a vector by stepping a tensor's stride
    /// along this axis, so taking it to be the last dimension — which it used to be,
    /// unconditionally — reads and writes the wrong elements as soon as the
    /// reference is not contiguous.
    ///
    /// It only matters at a width above one: a single-element vector never steps.
    pub vector_axis: usize,
}

impl AsRefExpand for FuseBlockConfig {
    fn __expand_ref_method(&self, _: &Scope) -> &Self {
        self
    }
}

impl FuseBlockConfig {
    pub fn multi_block_variables(&self, registers: &mut Vec<(MultiBlockPos, ElemType)>) {
        for op in self.ops.iter() {
            op.multi_block_variables(registers);
        }
    }

    /// Visit every [`FuseArg`] referenced by this block's reference layout and operations.
    pub(crate) fn visit_args(&self, f: &mut impl FnMut(&FuseArg)) {
        match &self.ref_layout {
            RefLayout::Concrete(arg)
            | RefLayout::Virtual(VirtualLayout::Shape(arg) | VirtualLayout::SwapDims(arg, _)) => {
                arg.visit_nested(f);
            }
            RefLayout::Virtual(VirtualLayout::Reshaped { .. } | VirtualLayout::Runtime { .. }) => {}
        }
        for op in &self.ops {
            op.visit_args(f);
        }
    }
}

impl FuseArg {
    fn visit_nested(&self, f: &mut impl FnMut(&FuseArg)) {
        f(self);
        match self {
            FuseArg::InputReshaped {
                original, shape, ..
            } => {
                original.visit_nested(f);
                for dim in shape {
                    dim.visit_nested(f);
                }
            }
            FuseArg::InputSwapDims { original, .. } => {
                original.visit_nested(f);
            }
            _ => {}
        }
    }

    pub fn multi_block_variable(&self, registers: &mut Vec<(MultiBlockPos, ElemType)>) {
        match self {
            FuseArg::MultiBlockGlobal(arg, fuse_type)
                // TODO: we need to init the multi-block local, but at some point we could avoid
                // that for performance (easier for the underlying compiler).
            | FuseArg::MultiBlockLocal(arg, fuse_type) => {
                registers.push((arg.clone(), fuse_type.into_storage_type()))
            }
            _ => {}
        };
    }
}

impl FuseOp {
    pub(crate) fn visit_args(&self, f: &mut impl FnMut(&FuseArg)) {
        match self {
            FuseOp::Add(binary_fuse_args)
            | FuseOp::Sub(binary_fuse_args)
            | FuseOp::Mul(binary_fuse_args)
            | FuseOp::Div(binary_fuse_args)
            | FuseOp::Powf(binary_fuse_args)
            | FuseOp::Powi(binary_fuse_args)
            | FuseOp::BoolOr(binary_fuse_args)
            | FuseOp::Equal(binary_fuse_args)
            | FuseOp::Lower(binary_fuse_args)
            | FuseOp::Greater(binary_fuse_args)
            | FuseOp::LowerEqual(binary_fuse_args)
            | FuseOp::Rem(binary_fuse_args)
            | FuseOp::Fmod(binary_fuse_args)
            | FuseOp::GreaterEqual(binary_fuse_args)
            | FuseOp::BitwiseAnd(binary_fuse_args)
            | FuseOp::BitwiseOr(binary_fuse_args)
            | FuseOp::BitwiseXor(binary_fuse_args)
            | FuseOp::BitwiseLeftShift(binary_fuse_args)
            | FuseOp::BitwiseRightShift(binary_fuse_args) => {
                binary_fuse_args.lhs.visit_nested(f);
                binary_fuse_args.rhs.visit_nested(f);
                binary_fuse_args.out.visit_nested(f);
            }
            FuseOp::Arange { out, .. } => out.visit_nested(f),
            FuseOp::Sign(unary_fuse_args)
            | FuseOp::Abs(unary_fuse_args)
            | FuseOp::IsNan(unary_fuse_args)
            | FuseOp::Exp(unary_fuse_args)
            | FuseOp::Log(unary_fuse_args)
            | FuseOp::Log1p(unary_fuse_args)
            | FuseOp::Expm1(unary_fuse_args)
            | FuseOp::Cos(unary_fuse_args)
            | FuseOp::Sin(unary_fuse_args)
            | FuseOp::Tanh(unary_fuse_args)
            | FuseOp::Erf(unary_fuse_args)
            | FuseOp::Sqrt(unary_fuse_args)
            | FuseOp::Recip(unary_fuse_args)
            | FuseOp::Assign(unary_fuse_args)
            | FuseOp::BitwiseNot(unary_fuse_args) => {
                unary_fuse_args.input.visit_nested(f);
                unary_fuse_args.out.visit_nested(f);
            }
            FuseOp::Clamp {
                input,
                min,
                max,
                out,
            } => {
                input.visit_nested(f);
                min.visit_nested(f);
                max.visit_nested(f);
                out.visit_nested(f);
            }
            FuseOp::ConditionalAssign {
                cond,
                lhs,
                rhs,
                out,
            } => {
                cond.visit_nested(f);
                lhs.visit_nested(f);
                rhs.visit_nested(f);
                out.visit_nested(f);
            }
            FuseOp::Gather {
                input,
                indices,
                output,
                dim: _,
            }
            | FuseOp::Select {
                input,
                indices,
                output,
                dim: _,
            } => {
                input.visit_nested(f);
                indices.visit_nested(f);
                output.visit_nested(f);
            }
            FuseOp::Cat { inputs, output, .. } => {
                for input in inputs {
                    input.visit_nested(f);
                }
                output.visit_nested(f);
            }
            FuseOp::Dequantize {
                values,
                params,
                output,
                scheme: _,
            } => {
                values.visit_nested(f);
                params.visit_nested(f);
                output.visit_nested(f);
            }
        }
    }

    pub fn multi_block_variables(&self, registers: &mut Vec<(MultiBlockPos, ElemType)>) {
        self.visit_args(&mut |arg| arg.multi_block_variable(registers));
    }
}

#[cube]
/// Initializes block variables, both globals and locals.
pub fn multi_block_variables_init(
    #[comptime] block: &FuseBlockConfig,
    variables: &mut MultiBlockVariables,
) {
    let output = comptime! {
        let mut output = Vec::<(MultiBlockPos, ElemType)>::new();
        block.multi_block_variables(&mut output);
        output
    };

    #[unroll]
    for i in 0..comptime!(output.len()) {
        let (key, dtype) = comptime!(output.get(i).unwrap().clone());
        set_polyfill::<DynElem, DynSize>(comptime![Type::new(dtype).with_vector_size(block.width)]);
        variables.init(key);
    }
}

#[derive(Clone, Debug, Hash, PartialEq, Eq, Serialize, Deserialize)]
/// A reference layout determines how a fuse execution will access elements in tensors.
///
/// It can either follow the same layout as a concrete tensor, or follow a virtual layout.
pub enum RefLayout {
    Concrete(FuseArg),
    Virtual(VirtualLayout),
}

#[derive(Clone, Debug, Hash, PartialEq, Eq, Serialize, Deserialize)]
/// A virtual layout is always contiguous and retrieves its shape from either a reshaped tensor or a
/// tensor with swap dimensions.
pub enum VirtualLayout {
    /// Virtual tensor with the provided shape id and contiguous strides.
    Reshaped { reshape_pos: usize },
    /// Virtual tensor with the same shape as the given input, but with swap dims and contiguous
    /// strides.
    SwapDims(FuseArg, (usize, usize)),
    /// Virtual tensor with the same shape as the given input, but with contiguous strides.
    Shape(FuseArg),
    /// We don't have access to global metadata, they are passed as runtime values.
    Runtime { pos: usize },
}

impl FuseArg {
    /// Adds layout information.
    ///
    /// It's going to impact how the input or output is read and written to.
    pub fn add_layout_info(&mut self, layout: LayoutInfo) {
        match self {
            FuseArg::Input(_, _, old) => {
                *old = layout;
            }
            FuseArg::Output(_, _, old) => {
                *old = layout;
            }
            _ => {}
        }
    }
}

impl RegistryQuery<Self> for FuseArg {}

impl From<ElemType> for FuseType {
    fn from(value: ElemType) -> Self {
        match value {
            ElemType::Float(kind) => match kind {
                FloatKind::F16 => Self::F16,
                FloatKind::BF16 => Self::BF16,
                FloatKind::F32 => Self::F32,
                FloatKind::F64 => Self::F64,
                FloatKind::Flex32 => Self::Flex32,
                _ => panic!("Unsupported precision for fusion: {value}"),
            },
            ElemType::Int(kind) => match kind {
                IntKind::I64 => Self::I64,
                IntKind::I32 => Self::I32,
                IntKind::I16 => Self::I16,
                IntKind::I8 => Self::I8,
            },
            ElemType::UInt(kind) => match kind {
                UIntKind::U64 => Self::U64,
                UIntKind::U32 => Self::U32,
                UIntKind::U16 => Self::U16,
                UIntKind::U8 => Self::U8,
            },
            ElemType::Bool => Self::U32,
            ElemType::Index => Self::U32,
            ElemType::Complex(_) => panic!("Unsupported type for fusion: {value}"),
        }
    }
}

impl FuseType {
    /// The type quantization scales are read as, or `None` when fusion can't read that dtype.
    ///
    /// Callers must decline to fuse on `None` rather than fail: an unsupported dtype is only a
    /// missing feature here, and the unfused path still handles it.
    pub fn from_scale_dtype(dtype: ScaleDtype) -> Option<Self> {
        match dtype {
            ScaleDtype::F32 => Some(Self::F32),
            ScaleDtype::F16 => Some(Self::F16),
            ScaleDtype::BF16 => Some(Self::BF16),
            ScaleDtype::UE8M0 | ScaleDtype::UE4M3 => None,
        }
    }

    /// The type quantized values are read as, or `None` when fusion can't read that scheme.
    ///
    /// Same contract as [Self::from_scale_dtype]: callers must decline to fuse on `None`.
    pub fn from_quant_scheme(scheme: QuantScheme) -> Option<Self> {
        // No fused kernel applies a coarser level's scale.
        if scheme.levels().count() > 1 {
            return None;
        }

        match scheme.store {
            QuantStore::Native => match scheme.value {
                QuantValue::Q8F | QuantValue::Q8S => Some(Self::I8),
                QuantValue::E4M3
                | QuantValue::E5M2
                | QuantValue::F32
                | QuantValue::F16
                | QuantValue::BF16
                | QuantValue::Index8
                | QuantValue::Index4
                | QuantValue::Index2 => None,
                QuantValue::Q4F
                | QuantValue::Q4S
                | QuantValue::Q2F
                | QuantValue::Q2S
                | QuantValue::E2M1 => {
                    panic!("Can't store native sub-byte values")
                }
            },
            QuantStore::PackedU32(_) => Some(Self::U32),
            QuantStore::PackedNative(_) => match scheme.value {
                QuantValue::E2M1 => None,
                other => panic!("{other:?} doesn't support native packing"),
            },
        }
    }

    /// Converts the [fused element type](FuseType) into the [cubecl element type](ElemType).
    pub fn into_elem(self) -> ElemType {
        match self {
            FuseType::F32 => ElemType::Float(FloatKind::F32),
            FuseType::Flex32 => ElemType::Float(FloatKind::Flex32),
            FuseType::F16 => ElemType::Float(FloatKind::F16),
            FuseType::BF16 => ElemType::Float(FloatKind::BF16),
            FuseType::I64 => ElemType::Int(IntKind::I64),
            FuseType::I32 => ElemType::Int(IntKind::I32),
            FuseType::I16 => ElemType::Int(IntKind::I16),
            FuseType::I8 => ElemType::Int(IntKind::I8),
            FuseType::U64 => ElemType::UInt(UIntKind::U64),
            FuseType::U32 => ElemType::UInt(UIntKind::U32),
            FuseType::U16 => ElemType::UInt(UIntKind::U16),
            FuseType::U8 => ElemType::UInt(UIntKind::U8),
            FuseType::F64 => ElemType::Float(FloatKind::F64),
        }
    }

    /// Convert the [fused element type](FuseType) into the [cubecl storage type](ElemType).
    pub fn into_storage_type(self) -> ElemType {
        self.into_elem()
    }

    /// Convert the [fused element type](FuseType) into the [cubecl type](Type)
    pub fn into_type(self, vector_size: VectorSize) -> Type {
        Type::new(self.into_storage_type()).with_vector_size(vector_size)
    }
}

impl From<DType> for FuseType {
    fn from(value: DType) -> Self {
        match value {
            DType::F32 => Self::F32,
            DType::Flex32 => Self::Flex32,
            DType::F16 => Self::F16,
            DType::BF16 => Self::BF16,
            DType::I64 => Self::I64,
            DType::I32 => Self::I32,
            DType::I16 => Self::I16,
            DType::I8 => Self::I8,
            DType::U64 => Self::U64,
            DType::U32 => Self::U32,
            DType::U16 => Self::U16,
            DType::U8 => Self::U8,
            DType::Bool(BoolStore::Native) => Self::U32,
            DType::Bool(BoolStore::U8) => Self::U8,
            DType::Bool(BoolStore::U32) => Self::U32,
            DType::F64 => Self::F64,
            DType::QFloat(scheme) => Self::from_quant_scheme(scheme)
                .unwrap_or_else(|| unimplemented!("Unsupported precision for fusion")),
        }
    }
}

impl Display for FuseArg {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FuseArg::Input(pos, ..) => write!(f, "input({pos})"),
            FuseArg::Output(pos, ..) => write!(f, "output({pos})"),
            FuseArg::BlockLocal { pos, ty } => write!(f, "local({pos}, {ty:?})"),
            FuseArg::MultiBlockLocal(mbp, ..) => write!(f, "{mbp}"),
            FuseArg::MultiBlockGlobal(mbp, ..) => write!(f, "global_{mbp}"),
            FuseArg::Scalar(pos, ..) => write!(f, "scalar({pos})"),
            FuseArg::ScalarShape(pos) => write!(f, "scalar_shape({pos})"),
            FuseArg::Literal(val, ..) => write!(f, "literal_{val}"),
            FuseArg::InputReshaped { original, .. } => write!(f, "input_reshaped_{original}"),
            FuseArg::InputSwapDims { original, .. } => write!(f, "input_swap_dims_{original}"),
        }
    }
}

impl Display for MultiBlockPos {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "block_local({}-{})",
            self.block_pos, self.block_local_pos
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fuse_type_roundtrips_through_elem_type() {
        let all = [
            FuseType::F64,
            FuseType::F32,
            FuseType::Flex32,
            FuseType::F16,
            FuseType::BF16,
            FuseType::I64,
            FuseType::I32,
            FuseType::I16,
            FuseType::I8,
            FuseType::U64,
            FuseType::U32,
            FuseType::U16,
            FuseType::U8,
        ];
        for ft in all {
            assert_eq!(
                FuseType::from(ft.into_elem()),
                ft,
                "round-trip failed for {ft:?}",
            );
        }
    }
}
