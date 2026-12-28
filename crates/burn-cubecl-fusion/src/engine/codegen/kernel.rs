use crate::engine::codegen::{DynElem, DynSize};

use super::{io::*, ir::*};
use burn_std::quantization::inner_level;
use burn_std::quantization::{QuantScheme, QuantStore, QuantValue};
use cubecl::{
    ir::{ElemType, FloatKind, UIntKind},
    prelude::*,
};
use cubek::quantization::{dequantize::dequantize_symmetric_packed_value_at, scale::Scales};

#[cube]
/// Fuse element-wise operations at the given write position.
///
/// # Arguments
///
/// - `inputs`: Contains all readonly global kernel arguments.
/// - `outputs`: Contains all readwrite global kernel arguments.
/// - `locals`: Contains all local variables defined during kernel expansion.
/// - `write_pos`: The logical position the values are written to.
/// - `write_values`: The explicit values to write at the given position.
/// - `write_args`: The arguments associated to the `writes_values`.
/// - `config`: The current [fuse block configuration](FuseBlockConfig).
///
/// # Notes
///
/// The function will start by writing `write_values`.
pub fn fuse_on_write<E: Scalar, N: Size>(
    inputs: &GlobalArgs,
    outputs: &mut GlobalArgs,
    locals: &mut LocalArgs,
    write_pos: usize,
    write_values: Registry<FuseArg, Vector<E, N>>,
    #[comptime] write_args: Vec<FuseArg>,
    #[comptime] config: &FuseBlockConfig,
) {
    comment!("Fuse on write begin");
    // Write the values given as arguments.
    #[unroll]
    for i in 0..write_args.len() {
        let arg = comptime![write_args.get(i).unwrap().clone()];
        let val = write_values.find(arg.clone());

        write::<E, N>(inputs, outputs, locals, write_pos, val, arg, config);
    }

    fuse(inputs, outputs, locals, write_pos, config);
    comment!("Fuse on write end");
}

#[cube]
/// Fuse element-wise operations at the given read position.
///
/// # Arguments
///
/// - `inputs`: Contains all readonly global kernel arguments.
/// - `outputs`: Contains all readwrite global kernel arguments.
/// - `locals`: Contains all local variables defined during kernel expansion.
/// - `read_pos`: The logical position the values are read from.
/// - `read_args`: The arguments associated to the `read_pos`.
/// - `config`: The current [fuse block configuration](FuseBlockConfig).
///
/// # Returns
///
/// - A sequence of values associated to the given `read_args`.  
pub fn fuse_on_read<E: Scalar, N: Size>(
    inputs: &GlobalArgs,
    outputs: &mut GlobalArgs,
    locals: &mut LocalArgs,
    read_pos: usize,
    #[comptime] read_args: Sequence<FuseArg>,
    #[comptime] config: &FuseBlockConfig,
) -> Sequence<Vector<E, N>> {
    comment!("Fuse on read begin");
    fuse(inputs, outputs, locals, read_pos, config);

    let mut output = Sequence::new();

    #[unroll]
    for i in 0..read_args.len() {
        let arg = comptime![read_args.index(i).clone()];
        let value = read::<E, N>(inputs, &*outputs, &*locals, read_pos, arg, config);

        output.push(value);
    }

    comment!("Fuse on read end");
    output
}

#[cube]
/// Canonicalizes the harmless zero stride produced by metadata-only broadcasts.
///
/// A singleton dimension always has coordinate zero, but reference strides are
/// used as divisors throughout fused indexing and therefore must be nonzero. Keep
/// every other physical stride unchanged.
fn normalize_reference_stride(shape: usize, stride: usize) -> usize {
    select(shape == 1, stride.max(1usize), stride)
}

#[cube]
/// Initializes [LocalArgs] given the input and output [arguments](GlobalArgs) with the [FuseBlockConfig].
///
/// # Notes
///
/// The goal is to resolve and cache the reference shape and strides, as it is used in many
/// different function during kernel expansion.
pub fn init_locals(
    inputs: &GlobalArgs,
    outputs: &mut GlobalArgs,
    #[comptime] config: &FuseBlockConfig,
) -> LocalArgs {
    comment!("Init locals begin");
    let mut ref_shape = Array::new(config.rank);
    let mut ref_strides = Array::new(config.rank);

    match config.ref_layout.clone() {
        RefLayout::Concrete(arg) => match comptime![arg] {
            FuseArg::Input(index, ..) => {
                let layout = inputs.tensors.index(index);

                #[unroll]
                for i in 0..config.rank {
                    let shape = layout.tensor.shape(i);
                    let stride = layout.tensor.stride(i);

                    ref_shape[i] = shape;
                    ref_strides[i] = normalize_reference_stride(shape, stride);
                }
            }
            FuseArg::Output(index, ..) => {
                let layout = outputs.tensors.index(index);

                #[unroll]
                for i in 0..config.rank {
                    let shape = layout.tensor.shape(i);
                    let stride = layout.tensor.stride(i);

                    ref_shape[i] = shape;
                    ref_strides[i] = normalize_reference_stride(shape, stride);
                }
            }
            _ => comptime![panic!("Invalid concrete ref layout.")],
        },
        RefLayout::Virtual(layout) => match layout {
            VirtualLayout::SwapDims(original, dims) => {
                let layout = match original.clone() {
                    FuseArg::Input(pos, ..) => inputs.tensors.index(pos),
                    FuseArg::Output(pos, ..) => outputs.tensors.index(pos),
                    _ => comptime![panic!("Unsupported")],
                };

                let mut stride_curr = 1;

                #[unroll]
                #[allow(clippy::clone_on_copy)]
                for i in 0..config.rank {
                    let reverse = reverse_index(config.rank, i);
                    let swap = comptime![swap_dims_transform(reverse, dims)];
                    let shape = layout.tensor.shape(swap.clone());

                    ref_shape[reverse] = shape;
                    ref_strides[reverse] = stride_curr;

                    stride_curr *= ref_shape[comptime![reverse]];
                }
            }
            VirtualLayout::Reshaped { reshape_pos } => {
                let mut stride_curr = 1;
                let start = reshape_pos * config.rank;

                #[unroll]
                #[allow(clippy::clone_on_copy)]
                for i in 0..config.rank {
                    let reverse = reverse_index(config.rank, i);
                    let arg = comptime![FuseArg::ScalarShape(start + reverse)];
                    let shape = read_scalar_shape(inputs, arg.clone());

                    ref_shape[comptime![reverse]] = shape;
                    ref_strides[comptime![reverse]] = stride_curr;

                    stride_curr *= ref_shape[comptime![reverse]];
                }
            }
            VirtualLayout::Runtime { pos } => {
                let start_shape = (pos * 2) * config.rank;
                let start_strides = start_shape + config.rank;

                #[unroll]
                for i in 0..config.rank {
                    let shape_index = start_shape + i;
                    let strides_index = start_strides + i;
                    let shape = *inputs.runtime_layouts.index(shape_index);
                    let stride = *inputs.runtime_layouts.index(strides_index);

                    ref_shape[i] = shape;
                    ref_strides[i] = normalize_reference_stride(shape, stride);
                }
            }
            VirtualLayout::Shape(original) => {
                let layout = match original.clone() {
                    FuseArg::Input(pos, ..) => inputs.tensors.index(pos),
                    FuseArg::Output(pos, ..) => outputs.tensors.index(pos),
                    _ => comptime![panic!("Unsupported")],
                };
                let mut stride_curr = 1;

                #[unroll]
                #[allow(clippy::clone_on_copy)]
                for i in 0..config.rank {
                    let reverse = reverse_index(config.rank, i);
                    let shape = layout.tensor.shape(reverse);

                    ref_shape[comptime![reverse]] = shape;
                    ref_strides[comptime![reverse]] = stride_curr;

                    stride_curr *= ref_shape[comptime![reverse]];
                }
            }
        },
    }

    // Positions count units of the block width, whatever vector size the reference is launched with.
    let locals = LocalArgs::new(ref_shape.as_slice(), ref_strides.as_slice(), config.width);
    comment!("Init locals end");
    locals
}

#[cube]
/// Expands all [operations](FuseOp) registered in the [block config](FuseBlockConfig].
fn fuse(
    inputs: &GlobalArgs,
    outputs: &mut GlobalArgs,
    locals: &mut LocalArgs,
    pos: usize,
    #[comptime] config: &FuseBlockConfig,
) {
    let mut concat_pos = comptime![config.concat_args_offset];
    #[unroll]
    for index in 0..config.ops.len() {
        let op = config.ops[index].clone();
        let define!(E) = op.cmp_storage_ty();
        let size!(N) = config.width;

        match op {
            FuseOp::Add(op) => add::<E, N>(inputs, outputs, locals, pos, op, config),
            FuseOp::Div(op) => div::<E, N>(inputs, outputs, locals, pos, op, config),
            FuseOp::Sub(op) => sub::<E, N>(inputs, outputs, locals, pos, op, config),
            FuseOp::Mul(op) => mul::<E, N>(inputs, outputs, locals, pos, op, config),
            FuseOp::Powf(op) => powf::<E, N>(inputs, outputs, locals, pos, op, config),
            FuseOp::Powi(op) => powi::<E, N>(inputs, outputs, locals, pos, op, config),
            FuseOp::Erf(op) => erf::<E, N>(inputs, outputs, locals, pos, op, config),
            FuseOp::Sqrt(op) => sqrt::<E, N>(inputs, outputs, locals, pos, op, config),
            FuseOp::IsNan(op) => is_nan::<E, N>(inputs, outputs, locals, pos, op, config),
            FuseOp::BoolOr(op) => bool_or::<N>(inputs, outputs, locals, pos, op, config),
            FuseOp::Sign(op) => sign::<E, N>(inputs, outputs, locals, pos, op, config),
            FuseOp::Abs(op) => abs::<E, N>(inputs, outputs, locals, pos, op, config),
            FuseOp::Log(op) => log::<E, N>(inputs, outputs, locals, pos, op, config),
            FuseOp::Log1p(op) => log1p::<E, N>(inputs, outputs, locals, pos, op, config),
            FuseOp::Expm1(op) => expm1::<E, N>(inputs, outputs, locals, pos, op, config),
            FuseOp::Recip(op) => recip::<E, N>(inputs, outputs, locals, pos, op, config),
            FuseOp::Arange { start, step, out } => {
                arange::<E, N>(inputs, outputs, locals, pos, start, step, out, config)
            }
            FuseOp::Assign(op) => assign::<E, N>(inputs, outputs, locals, pos, op, config),
            FuseOp::Exp(op) => exp::<E, N>(inputs, outputs, locals, pos, op, config),
            FuseOp::Cos(op) => cos::<E, N>(inputs, outputs, locals, pos, op, config),
            FuseOp::Sin(op) => sin::<E, N>(inputs, outputs, locals, pos, op, config),
            FuseOp::Tanh(op) => tanh::<E, N>(inputs, outputs, locals, pos, op, config),
            FuseOp::Equal(op) => equal::<E, N>(inputs, outputs, locals, pos, op, config),
            FuseOp::Greater(op) => greater::<E, N>(inputs, outputs, locals, pos, op, config),
            FuseOp::GreaterEqual(op) => {
                greater_equal::<E, N>(inputs, outputs, locals, pos, op, config)
            }
            FuseOp::Lower(op) => lower::<E, N>(inputs, outputs, locals, pos, op, config),
            FuseOp::LowerEqual(op) => lower_equal::<E, N>(inputs, outputs, locals, pos, op, config),
            FuseOp::BitwiseAnd(op) => bitwise_and::<E, N>(inputs, outputs, locals, pos, op, config),
            FuseOp::BitwiseOr(op) => bitwise_or::<E, N>(inputs, outputs, locals, pos, op, config),
            FuseOp::BitwiseXor(op) => bitwise_xor::<E, N>(inputs, outputs, locals, pos, op, config),
            FuseOp::BitwiseLeftShift(op) => {
                bitwise_left_shift::<E, N>(inputs, outputs, locals, pos, op, config)
            }
            FuseOp::BitwiseRightShift(op) => {
                bitwise_right_shift::<E, N>(inputs, outputs, locals, pos, op, config)
            }
            FuseOp::BitwiseNot(op) => bitwise_not::<E, N>(inputs, outputs, locals, pos, op, config),
            FuseOp::ConditionalAssign {
                cond,
                lhs,
                rhs,
                out,
            } => conditional_assign::<E, N>(
                inputs, outputs, locals, pos, cond, lhs, rhs, out, config,
            ),
            FuseOp::Gather {
                input,
                indices,
                output,
                dim,
            } => gather::<E, N>(
                inputs, outputs, locals, pos, dim, input, indices, output, config,
            ),
            FuseOp::Select {
                input,
                indices,
                output,
                dim,
            } => select_indices::<E, N>(
                inputs, outputs, locals, pos, dim, input, indices, output, config,
            ),
            FuseOp::Cat {
                inputs: tensors,
                output,
                dim,
            } => {
                concat::<E, N>(
                    inputs,
                    outputs,
                    locals,
                    pos,
                    dim,
                    tensors,
                    output,
                    config,
                    inputs.concats.index(concat_pos),
                );
                comptime![concat_pos += 1];
            }
            FuseOp::Dequantize {
                values,
                params,
                output,
                scheme,
            } => dequantize::<E, N>(
                inputs,
                outputs,
                locals,
                pos,
                values,
                params,
                output,
                scheme.scheme,
                config,
            ),
            FuseOp::Rem(op) => rem::<E, N>(inputs, outputs, locals, pos, op, config),
            FuseOp::Fmod(op) => fmod::<E, N>(inputs, outputs, locals, pos, op, config),
            FuseOp::Clamp {
                input,
                min,
                max,
                out,
            } => clamp::<E, N>(inputs, outputs, locals, pos, input, min, max, out, config),
        }
    }
}

macro_rules! binary_op {
    ($ident:ident, $op:tt) => {
        #[cube]
        fn $ident<C: Numeric, N: Size>(
            inputs: &GlobalArgs,
            outputs: &mut GlobalArgs,
            locals: &mut LocalArgs,
            write_pos: usize,
            #[comptime] op: BinaryFuseArgs,
            #[comptime] config: &FuseBlockConfig,
        ) {
            let lhs = read::<C, N>(inputs, &*outputs, &*locals, write_pos, op.lhs, config);
            let rhs = read::<C, N>(inputs, &*outputs, &*locals, write_pos, op.rhs, config);
            let result = lhs $op rhs;

            write::<C, N>(inputs, outputs, locals, write_pos, result, op.out, config);
        }
    };
}

macro_rules! binary_int_op {
    ($ident:ident, $op:tt) => {
        #[cube]
        fn $ident<C: Int, N: Size>(
            inputs: &GlobalArgs,
            outputs: &mut GlobalArgs,
            locals: &mut LocalArgs,
            write_pos: usize,
            #[comptime] op: BinaryFuseArgs,
            #[comptime] config: &FuseBlockConfig,
        ) {
            let lhs = read::<C, N>(inputs, &*outputs, &*locals, write_pos, op.lhs, config);
            let rhs = read::<C, N>(inputs, &*outputs, &*locals, write_pos, op.rhs, config);
            let result = lhs $op rhs;

            write::<C, N>(inputs, outputs, locals, write_pos, result, op.out, config);
        }
    };
}

/// Left shift that only uses the low bits of the amount, like `wrapping_shl`.
#[cube]
fn bitwise_left_shift<C: Int, N: Size>(
    inputs: &GlobalArgs,
    outputs: &mut GlobalArgs,
    locals: &mut LocalArgs,
    write_pos: usize,
    #[comptime] op: BinaryFuseArgs,
    #[comptime] config: &FuseBlockConfig,
) {
    let lhs = read::<C, N>(inputs, &*outputs, &*locals, write_pos, op.lhs, config);
    let rhs = read::<C, N>(inputs, &*outputs, &*locals, write_pos, op.rhs, config);
    let mask = C::from_int(C::size_bits().comptime() as i64 - 1);
    let result = lhs << (rhs & Vector::new(mask));

    write::<C, N>(inputs, outputs, locals, write_pos, result, op.out, config);
}

macro_rules! unary_int_op {
    ($ident:ident, $op:tt) => {
        #[cube]
        fn $ident<C: Int, N: Size>(
            inputs: &GlobalArgs,
            outputs: &mut GlobalArgs,
            locals: &mut LocalArgs,
            write_pos: usize,
            #[comptime] op: UnaryFuseArgs,
            #[comptime] config: &FuseBlockConfig,
        ) {
            let input = read::<C, N>(inputs, &*outputs, &*locals, write_pos, op.input, config);
            let result = $op input;

            write::<C, N>(inputs, outputs, locals, write_pos, result, op.out, config);
        }
    };
}

macro_rules! binary_func {
    ($ident:ident, $func:expr, $c:tt) => {
        #[cube]
        fn $ident<C: $c, N: Size>(
            inputs: &GlobalArgs,
            outputs: &mut GlobalArgs,
            locals: &mut LocalArgs,
            write_pos: usize,
            #[comptime] op: BinaryFuseArgs,
            #[comptime] config: &FuseBlockConfig,
        ) {
            let lhs = read::<C, N>(inputs, &*outputs, &*locals, write_pos, op.lhs, config);
            let rhs = read::<C, N>(inputs, &*outputs, &*locals, write_pos, op.rhs, config);
            let result = $func(lhs, rhs);

            write::<C, N>(inputs, outputs, locals, write_pos, result, op.out, config);
        }
    };
}

macro_rules! comparison_op {
    ($ident:ident, $func:expr) => {
        #[cube]
        fn $ident<C: Scalar + ScalarPartialOrd, N: Size>(
            inputs: &GlobalArgs,
            outputs: &mut GlobalArgs,
            locals: &mut LocalArgs,
            write_pos: usize,
            #[comptime] op: BinaryFuseArgs,
            #[comptime] config: &FuseBlockConfig,
        ) {
            let lhs = read::<C, N>(inputs, &*outputs, &*locals, write_pos, op.lhs, config);
            let rhs = read::<C, N>(inputs, &*outputs, &*locals, write_pos, op.rhs, config);
            let result = $func(&lhs, &rhs);

            write::<bool, N>(inputs, outputs, locals, write_pos, result, op.out, config);
        }
    };
}

macro_rules! unary_func {
    ($ident:ident, $func:expr, $c:tt) => {
        #[cube]
        fn $ident<C: $c, N: Size>(
            inputs: &GlobalArgs,
            outputs: &mut GlobalArgs,
            locals: &mut LocalArgs,
            write_pos: usize,
            #[comptime] op: UnaryFuseArgs,
            #[comptime] config: &FuseBlockConfig,
        ) {
            let input = read::<C, N>(inputs, &*outputs, &*locals, write_pos, op.input, config);
            let result = $func(input);

            write::<_, N>(inputs, outputs, locals, write_pos, result, op.out, config);
        }
    };
}

#[cube]
fn bool_or<N: Size>(
    inputs: &GlobalArgs,
    outputs: &mut GlobalArgs,
    locals: &mut LocalArgs,
    write_pos: usize,
    #[comptime] op: BinaryFuseArgs,
    #[comptime] config: &FuseBlockConfig,
) {
    let lhs = read::<bool, N>(inputs, &*outputs, &*locals, write_pos, op.lhs, config);
    let rhs = read::<bool, N>(inputs, &*outputs, &*locals, write_pos, op.rhs, config);
    write::<bool, N>(
        inputs,
        outputs,
        locals,
        write_pos,
        lhs.or(rhs),
        op.out,
        config,
    );
}

#[cube]
fn assign<C: Scalar, N: Size>(
    inputs: &GlobalArgs,
    outputs: &mut GlobalArgs,
    locals: &mut LocalArgs,
    write_pos: usize,
    #[comptime] op: UnaryFuseArgs,
    #[comptime] config: &FuseBlockConfig,
) {
    let input = read::<C, N>(inputs, &*outputs, &*locals, write_pos, op.input, config);

    write::<C, N>(inputs, outputs, locals, write_pos, input, op.out, config);
}

#[cube]
fn arange<C: Int, N: Size>(
    inputs: &GlobalArgs,
    outputs: &mut GlobalArgs,
    locals: &mut LocalArgs,
    pos: usize,
    #[comptime] start: FuseArg,
    #[comptime] step: FuseArg,
    #[comptime] out: FuseArg,
    #[comptime] config: &FuseBlockConfig,
) {
    let define!(U) = step.precision().into_elem();
    let start = U::cast_from(read_scalar::<C>(inputs, start));
    let step = read_scalar::<U>(inputs, step);

    // The range is the block's reference, so pos counts vectors in the range.
    let first = pos * N::value();
    let mut values = Vector::<C, N>::empty();
    #[unroll]
    for lane in 0..N::value() {
        let index = U::cast_from(first + lane);
        values.insert(lane, C::cast_from(start + index * step));
    }

    write::<C, N>(inputs, outputs, locals, pos, values, out, config);
}

#[cube]
fn gather<C: Numeric, N: Size>(
    inputs: &GlobalArgs,
    outputs: &mut GlobalArgs,
    locals: &mut LocalArgs,
    write_pos: usize,
    #[comptime] dim: usize,
    #[comptime] input: FuseArg,
    #[comptime] indices: FuseArg,
    #[comptime] output: FuseArg,
    #[comptime] config: &FuseBlockConfig,
) {
    let vector_size = locals.ref_vector_size;

    let pos_input = comptime! {
        match input {
            FuseArg::Input(pos, ..) => pos,
            _ => panic!("Input tensor isn't an input"),
        }
    };
    let pos_indices = comptime! {
        match indices {
            FuseArg::Input(pos, ..) => pos,
            _ => panic!("Indices tensor isn't an input"),
        }
    };

    let stride_input_dim = global_stride(inputs, dim, pos_input);

    let mut index = 0;
    let mut index_offset = 0;
    let mut result = Vector::<C, N>::empty();

    // Gather's output has the indices' shape, even when the source is larger or the
    // output is broadcast by another fused operation. Both indexed inputs are scalar.
    let offset_ref = write_pos * vector_size;
    #[unroll]
    for axis in 0..config.rank {
        let coordinate =
            offset_ref / locals.ref_strides[axis] % global_shape(inputs, axis, pos_indices);
        index_offset += coordinate * global_stride(inputs, axis, pos_indices);
        if axis != dim {
            index += coordinate * global_stride(inputs, axis, pos_input);
        }
    }

    // A singleton gather output repeats across vector lanes when an epilogue broadcasts it.
    let broadcast_vector = global_shape(inputs, config.rank - 1, pos_indices) == 1;
    let stride_indices_vector = select(
        broadcast_vector,
        0usize,
        global_stride(inputs, config.rank - 1, pos_indices),
    );

    if comptime![dim == config.rank - 1] {
        // Per-element indexing (along the dimension)
        #[unroll]
        for i in 0..vector_size {
            let offset = read_input::<u32, Const<1>>(
                inputs,
                &*locals,
                pos_indices,
                index_offset + i * stride_indices_vector,
                LayoutInfo::IsRef,
                config,
                None,
            );

            let input = read_input::<C, Const<1>>(
                inputs,
                &*locals,
                pos_input,
                index + (offset.extract(0usize) as usize * stride_input_dim),
                LayoutInfo::IsRef,
                config,
                None,
            );
            result.insert(i, input.extract(0usize));
        }
    } else {
        let stride_input_vector = select(
            broadcast_vector,
            0usize,
            global_stride(inputs, config.rank - 1, pos_input),
        );

        #[unroll]
        for i in 0..vector_size {
            let offset = read_input::<u32, Const<1>>(
                inputs,
                &*locals,
                pos_indices,
                index_offset + i * stride_indices_vector,
                LayoutInfo::IsRef,
                config,
                None,
            );

            let current_index = index
                + (offset.extract(0usize) as usize * stride_input_dim)
                + (i * stride_input_vector);

            let input = read_input::<C, Const<1>>(
                inputs,
                &*locals,
                pos_input,
                current_index,
                LayoutInfo::IsRef,
                config,
                None,
            );

            result.insert(i, input.extract(0usize));
        }
    }

    write::<C, N>(inputs, outputs, locals, write_pos, result, output, config);
}

#[cube]
fn select_indices<C: Numeric, N: Size>(
    inputs: &GlobalArgs,
    outputs: &mut GlobalArgs,
    locals: &mut LocalArgs,
    write_pos: usize,
    #[comptime] dim: usize,
    #[comptime] input: FuseArg,
    #[comptime] indices: FuseArg,
    #[comptime] output: FuseArg,
    #[comptime] config: &FuseBlockConfig,
) {
    let (vector_size_ref, stride_dim_ref, shape_dim_ref) = (
        locals.ref_vector_size,
        locals.ref_strides[dim],
        locals.ref_shape[dim],
    );

    let pos_input = comptime! {
        match input {
            FuseArg::Input(pos, ..) => pos,
            _ => panic!("Input tensor isn't an input"),
        }
    };
    let pos_indices = match indices {
        FuseArg::Input(pos, ..) => pos,
        _ => panic!("Indices tensor isn't an input"),
    };

    let stride_input_dim = global_stride(inputs, dim, pos_input);

    let mut index = 0;
    let mut result = Vector::empty();

    if comptime![dim != config.rank - 1] {
        // In this scenario the select is actually broadcasted along the axis we're working on.
        //
        // Therefore the same indices are used to fetch multiple entries in the input tensor.

        if comptime![dim > 0] {
            let index_before = global_offset(
                inputs,
                &*outputs,
                &*locals,
                write_pos,
                input.clone(),
                comptime![Some((0, dim))],
                config,
            );
            index += index_before;
        }

        if comptime![dim + 1 < config.rank] {
            let index_after = global_offset(
                inputs,
                &*outputs,
                &*locals,
                write_pos,
                input.clone(),
                comptime![Some((dim + 1, config.rank))],
                config,
            );
            index += index_after;
        }

        let stride_input_vector = global_stride(inputs, comptime![config.rank - 1], pos_input);
        let write_pos_input = write_pos * vector_size_ref;
        let coordinate_dim = write_pos_input / stride_dim_ref % shape_dim_ref;
        let offset_dim = read_input::<u32, Const<1>>(
            inputs,
            &*locals,
            pos_indices,
            coordinate_dim,
            LayoutInfo::IsRef,
            config,
            None,
        );

        index += offset_dim.extract(0usize) as usize * stride_input_dim;

        #[unroll]
        for i in 0..vector_size_ref {
            let input = read_input::<C, Const<1>>(
                inputs,
                &*locals,
                pos_input,
                index + i * stride_input_vector,
                LayoutInfo::IsRef,
                config,
                None,
            );
            result.insert(i, input.extract(0usize));
        }
    } else {
        // In this scenario the select is actually performed on the last dimension we're working on.
        //
        // Therefore we need to fetch multiple indices that correspond to different entries in the
        // input tensor.

        if comptime![dim > 0] {
            let index_before = global_offset(
                inputs,
                &*outputs,
                &*locals,
                write_pos,
                input.clone(),
                comptime![Some((0, dim))],
                config,
            );
            index += index_before;
        }

        if comptime![dim + 1 < config.rank] {
            let index_after = global_offset(
                inputs,
                &*outputs,
                &*locals,
                write_pos,
                input,
                comptime![Some((dim + 1, config.rank))],
                config,
            );
            index += index_after;
        }

        let write_pos_indices = write_pos * vector_size_ref;

        #[unroll]
        for i in 0..vector_size_ref {
            let coordinate_dim = (write_pos_indices + i) / stride_dim_ref % shape_dim_ref;
            let offset_dim = read_input::<u32, Const<1>>(
                inputs,
                &*locals,
                pos_indices,
                coordinate_dim,
                LayoutInfo::IsRef,
                config,
                None,
            );

            let input = read_input::<C, Const<1>>(
                inputs,
                &*locals,
                pos_input,
                index + (offset_dim.extract(0usize) as usize * stride_input_dim),
                LayoutInfo::IsRef,
                config,
                None,
            );
            result.insert(i, input.extract(0usize));
        }
    }

    write::<C, N>(inputs, outputs, locals, write_pos, result, output, config);
}

#[cube]
fn concat<C: Scalar, N: Size>(
    inputs: &GlobalArgs,
    outputs: &mut GlobalArgs,
    locals: &mut LocalArgs,
    write_pos: usize,
    #[comptime] dim: usize,
    #[comptime] tensors: Vec<FuseArg>,
    #[comptime] output: FuseArg,
    #[comptime] config: &FuseBlockConfig,
    segments: &ConcatArgs,
) {
    let elem = write_pos * locals.ref_vector_size;
    let stride = locals.ref_strides[dim];
    let coordinate = elem / stride % locals.ref_shape[dim];
    let mut result = Vector::<C, N>::empty();
    if comptime![segments.whole_vectors] {
        result = concat_read::<C, N>(
            inputs,
            &*locals,
            elem,
            coordinate,
            0,
            dim,
            comptime![tensors.as_slice()],
            segments,
            0usize,
            config,
        );
    } else {
        // The reference steps along the concat axis here. Its lanes may span
        // several segments, including inputs shorter than a vector.
        #[unroll]
        for lane in 0..locals.ref_vector_size {
            let value = concat_read::<C, Const<1>>(
                inputs,
                &*locals,
                elem + lane,
                coordinate + lane,
                0,
                dim,
                comptime![tensors.as_slice()],
                segments,
                0usize,
                config,
            );
            result.insert(lane, value.extract(0usize));
        }
    }
    write::<C, N>(inputs, outputs, locals, write_pos, result, output, config);
}

#[cube]
/// Expand a balanced tree over input bindings. Its split points are runtime scalars.
fn concat_read<C: Scalar, N: Size>(
    inputs: &GlobalArgs,
    locals: &LocalArgs,
    elem: usize,
    coordinate: usize,
    start: usize,
    #[comptime] dim: usize,
    #[comptime] tensors: &[FuseArg],
    segments: &ConcatArgs,
    #[comptime] first: usize,
    #[comptime] config: &FuseBlockConfig,
) -> Vector<C, N> {
    if comptime![tensors.len() == 1] {
        let pos = comptime![concat_input_pos(&tensors[0])];
        let index = concat_offset(
            inputs,
            locals,
            elem,
            coordinate,
            start,
            dim,
            pos,
            segments.contiguous,
            config,
        );
        let stride = if comptime![segments.contiguous] {
            1usize.runtime()
        } else {
            global_stride(inputs, comptime![config.vector_axis], pos)
        };
        let mut result = Vector::<C, N>::empty();
        #[unroll]
        for lane in 0..N::value() {
            let value = read_input::<C, Const<1>>(
                inputs,
                locals,
                pos,
                index + lane * stride,
                LayoutInfo::IsRef,
                config,
                None,
            );
            result.insert(lane, value.extract(0usize));
        }
        result
    } else {
        let middle = comptime![tensors.len() / 2];
        let boundary = segments.boundaries[comptime![first + middle - 1]];
        #[likely_uniform]
        if coordinate < boundary {
            concat_read::<C, N>(
                inputs,
                locals,
                elem,
                coordinate,
                start,
                dim,
                comptime![&tensors[..middle]],
                segments,
                first,
                config,
            )
        } else {
            concat_read::<C, N>(
                inputs,
                locals,
                elem,
                coordinate,
                boundary,
                dim,
                comptime![&tensors[middle..]],
                segments,
                comptime![first + middle],
                config,
            )
        }
    }
}

fn concat_input_pos(arg: &FuseArg) -> usize {
    match arg {
        FuseArg::Input(pos, ..) => *pos,
        _ => panic!("Cat input isn't a global input"),
    }
}

#[cube]
fn concat_offset(
    inputs: &GlobalArgs,
    locals: &LocalArgs,
    elem: usize,
    coordinate: usize,
    start: usize,
    #[comptime] dim: usize,
    #[comptime] pos: usize,
    #[comptime] contiguous: bool,
    #[comptime] config: &FuseBlockConfig,
) -> usize {
    if comptime![contiguous] {
        // Remove the other segments from every preceding row and this segment's prefix.
        let inner = if comptime![dim + 1 == config.rank] {
            1usize.runtime()
        } else {
            locals.ref_strides[dim]
        };
        let mut skipped = start;
        if comptime![dim > 0] {
            let row = elem / inner / locals.ref_shape[dim];
            skipped += row * (locals.ref_shape[dim] - global_shape(inputs, dim, pos));
        }
        elem - skipped * inner
    } else {
        let mut offset = (coordinate - start) * global_stride(inputs, dim, pos);
        #[unroll]
        for axis in 0..config.rank {
            if comptime![axis != dim] {
                let coord = elem / locals.ref_strides[axis] % global_shape(inputs, axis, pos);
                offset += coord * global_stride(inputs, axis, pos);
            }
        }
        offset
    }
}

#[cube]
fn conditional_assign<C: Scalar, N: Size>(
    inputs: &GlobalArgs,
    outputs: &mut GlobalArgs,
    locals: &mut LocalArgs,
    write_pos: usize,
    #[comptime] cond: FuseArg,
    #[comptime] lhs: FuseArg,
    #[comptime] rhs: FuseArg,
    #[comptime] out: FuseArg,
    #[comptime] config: &FuseBlockConfig,
) {
    let cond = read::<bool, N>(inputs, &*outputs, &*locals, write_pos, cond, config);
    let lhs = read::<C, N>(inputs, &*outputs, &*locals, write_pos, lhs, config);
    let rhs = read::<C, N>(inputs, &*outputs, &*locals, write_pos, rhs, config);
    let result = select_many(cond, lhs, rhs);

    write::<C, N>(inputs, outputs, locals, write_pos, result, out, config);
}

#[cube]
fn clamp<C: Numeric, N: Size>(
    inputs: &GlobalArgs,
    outputs: &mut GlobalArgs,
    locals: &mut LocalArgs,
    write_pos: usize,
    #[comptime] input: FuseArg,
    #[comptime] min: FuseArg,
    #[comptime] max: FuseArg,
    #[comptime] out: FuseArg,
    #[comptime] config: &FuseBlockConfig,
) {
    let input = read::<C, N>(inputs, &*outputs, &*locals, write_pos, input, config);
    let min = read::<C, N>(inputs, &*outputs, &*locals, write_pos, min, config);
    let max = read::<C, N>(inputs, &*outputs, &*locals, write_pos, max, config);

    let elem_type = elem_type_of::<C>();
    let result = if comptime!(elem_type.is_float()) {
        let define!(F) = elem_type;
        Vector::cast_from(clamp_nan(
            Vector::<F, N>::cast_from(input),
            Vector::<F, N>::cast_from(min),
            Vector::<F, N>::cast_from(max),
        ))
    } else {
        cubecl::prelude::clamp(input, min, max)
    };

    write::<C, N>(inputs, outputs, locals, write_pos, result, out, config);
}

#[cube]
#[allow(clippy::explicit_counter_loop)]
fn dequantize<C: Float, N: Size>(
    inputs: &GlobalArgs,
    outputs: &mut GlobalArgs,
    locals: &mut LocalArgs,
    write_pos: usize,
    #[comptime] input: FuseArg,
    #[comptime] scales: FuseArg,
    #[comptime] output: FuseArg,
    #[comptime] scheme: QuantScheme,
    #[comptime] config: &FuseBlockConfig,
) {
    comptime!(assert!(
        !scheme.value.is_index(),
        "a fused dequantize reads numbers, not indices into a lookup table"
    ));

    let quant_ty = comptime![match scheme.store {
        QuantStore::Native => match scheme.value {
            QuantValue::Q8F | QuantValue::Q8S => ElemType::UInt(UIntKind::U8),
            QuantValue::E4M3 => ElemType::Float(FloatKind::E4M3),
            QuantValue::E5M2 => ElemType::Float(FloatKind::E5M2),
            QuantValue::Q4F
            | QuantValue::Q4S
            | QuantValue::Q2F
            | QuantValue::Q2S
            | QuantValue::E2M1 => unreachable!("Can't store native sub-byte values"),
            other => unreachable!("no fused dequantize reads {other:?}: fusion declines it"),
        },
        QuantStore::PackedU32(_) => ElemType::UInt(UIntKind::U32),
        QuantStore::PackedNative(_) => match scheme.value {
            QuantValue::E2M1 => ElemType::Float(FloatKind::E2M1x2),
            other => panic!("{other:?} doesn't support native packing"),
        },
    }];
    let scale_ty = comptime![ElemType::from_scale_dtype(inner_level(&scheme).dtype)];
    let define!(QStoreType) = quant_ty;
    let define!(QScaleType) = scale_ty;
    let size!(NumQuant) = scheme.num_quants();

    let tensor_pos = comptime!(match input {
        FuseArg::Input(pos, _, _) => pos,
        _ => panic!("Not supported"),
    });
    let pos = comptime!(match scales {
        FuseArg::Input(pos, ..) => pos,
        _ => unreachable!(""),
    });

    let num_quants = scheme.num_quants();

    set_polyfill_typed::<Vector<C, N>, DynElem, DynSize>();
    let grid =
        input_as_scales_view::<QScaleType, Const<1>>(inputs, pos, tensor_pos, scheme, config);
    // A two-level scheme never reaches a fused kernel, so there is no coarser scale to apply.
    let scales = Scales::<QScaleType>::new(grid, ComptimeOption::new_None());

    let mut vector = Vector::empty();
    let packed_dim = comptime![match scheme.store {
        QuantStore::Native => 0,
        QuantStore::PackedU32(dim) | QuantStore::PackedNative(dim) => dim,
    }];

    if comptime![packed_dim == 0 && config.width >= scheme.num_quants()] {
        let q_vector_size = N::value().comptime() / scheme.num_quants();
        let size!(QStoreSize) = q_vector_size;
        let input = read_quantized::<QStoreType, QStoreSize>(
            inputs, &*locals, write_pos, input, config, scheme,
        );
        let result = dequantize_symmetric_packed_value_at::<
            C,
            NumQuant,
            QScaleType,
            QStoreType,
            QStoreSize,
        >(write_pos * num_quants, input, &scales, scheme);

        #[unroll]
        for i in 0..q_vector_size {
            let value = result[i];

            #[unroll]
            for j in 0..num_quants {
                let index = i * num_quants + j;
                vector.insert(index, value.extract(j));
            }
        }
    } else {
        let packed_axis = comptime![config.rank - packed_dim - 1];

        #[unroll]
        for i in 0..N::value() {
            let position = write_pos * locals.ref_vector_size + i;
            let packed_coord =
                position / locals.ref_strides[packed_axis] % locals.ref_shape[packed_axis];
            let packed_index = packed_coord % num_quants;

            // Scale layouts use a row-major logical position, while `position` belongs to the
            // potentially strided reference layout. Decode its coordinates with the reference
            // strides, then flatten them in logical order.
            let mut logical_position = 0;
            let mut logical_stride = 1;
            #[unroll]
            for r in 0..config.rank {
                let dim = reverse_index(config.rank, r).comptime();
                let coord = position / locals.ref_strides[dim] % locals.ref_shape[dim];
                logical_position += coord * logical_stride;
                logical_stride *= locals.ref_shape[dim];
            }

            let input = read_quantized_scalar::<QStoreType>(
                inputs,
                &*locals,
                position,
                input.clone(),
                config,
                scheme,
            );
            let input = Vector::<QStoreType, Const<1>>::new(input);
            let result = dequantize_symmetric_packed_value_at::<
                C,
                NumQuant,
                QScaleType,
                QStoreType,
                Const<1>,
            >(logical_position, input, &scales, scheme);
            vector.insert(i, result[0].extract_dynamic(packed_index));
        }
    }

    write::<C, N>(inputs, outputs, locals, write_pos, vector, output, config);
}

binary_op!(add, +);
binary_op!(mul, *);
binary_op!(div, /);
binary_op!(sub, -);

binary_int_op!(bitwise_and, &);
binary_int_op!(bitwise_or, |);
binary_int_op!(bitwise_xor, ^);
binary_int_op!(bitwise_right_shift, >>);
unary_int_op!(bitwise_not, !);

comparison_op!(equal, Vector::<C, N>::equal);
comparison_op!(greater, Vector::<C, N>::greater_than);
comparison_op!(greater_equal, Vector::<C, N>::greater_equal);
comparison_op!(lower, Vector::<C, N>::less_than);
comparison_op!(lower_equal, Vector::<C, N>::less_equal);

binary_func!(powf, Vector::<C, N>::powf, Float);

#[cube]
fn powi<C: Float, N: Size>(
    inputs: &GlobalArgs,
    outputs: &mut GlobalArgs,
    locals: &mut LocalArgs,
    write_pos: usize,
    #[comptime] op: BinaryFuseArgs,
    #[comptime] config: &FuseBlockConfig,
) {
    let lhs = read::<C, N>(inputs, &*outputs, &*locals, write_pos, op.lhs, config);
    let rhs = read::<i32, N>(inputs, &*outputs, &*locals, write_pos, op.rhs, config);
    let result = lhs.powi(rhs);
    write::<C, N>(inputs, outputs, locals, write_pos, result, op.out, config);
}

binary_func!(rem, Vector::<C, N>::mod_floor, Float);
binary_func!(fmod, fmod_vector::<C, N>, Float);

/// `fmod(x, ±inf)` is `x` for a finite `x` and NaN for an infinite one. Targets disagree on `%`
/// there: WGSL and Vulkan allow `x - y * trunc(x / y)`, which is NaN for a finite `x`, and NVPTX
/// returns `x` even when `x` is infinite. So that case is handled explicitly.
#[cube]
fn fmod_vector<F: Float, N: Size>(lhs: Vector<F, N>, rhs: Vector<F, N>) -> Vector<F, N> {
    let nan = Vector::new(F::new(f64::NAN));
    let inf_divisor = select_many(Vector::is_inf(lhs), nan, lhs);
    select_many(Vector::is_inf(rhs), inf_divisor, lhs % rhs)
}

const F32_MAGNITUDE_MASK: u32 = 0x7fff_ffff;
const F32_INFINITY_BITS: u32 = f32::INFINITY.to_bits();

/// Returns ±1 for nonzero numbers and zero for either signed zero or NaN.
#[cube]
fn sign_vector<F: Float, N: Size>(input: Vector<F, N>) -> Vector<F, N> {
    let zero = Vector::new(F::new(0.0));
    let one = Vector::new(F::new(1.0));
    let minus_one = Vector::new(F::new(-1.0));

    let dtype = elem_type_of::<F>().comptime();
    if comptime!(matches!(
        dtype,
        ElemType::Float(FloatKind::F32 | FloatKind::Flex32)
    )) {
        // Floating-point comparisons may flush subnormals to zero on WebGPU.
        let bits = Vector::<u32, N>::reinterpret(input);
        let magnitude = bits & Vector::new(F32_MAGNITUDE_MASK);
        let nonzero = magnitude.not_equal(&Vector::new(0u32));
        let non_nan = magnitude.less_equal(&Vector::new(F32_INFINITY_BITS));
        let negative = bits.greater_than(&Vector::new(F32_MAGNITUDE_MASK));
        select_many(
            nonzero.vec_and(non_nan),
            select_many(negative, minus_one, one),
            zero,
        )
    } else {
        let sign = select_many(input.less_than(&zero), minus_one, zero);
        select_many(input.greater_than(&zero), one, sign)
    }
}

unary_func!(is_nan, Vector::<C, N>::is_nan, Float);
unary_func!(exp, Vector::<C, N>::exp, Float);
unary_func!(log, Vector::<C, N>::ln, Float);
unary_func!(log1p, Vector::<C, N>::log1p, Float);
unary_func!(expm1, Vector::<C, N>::exp_m1, Float);
unary_func!(sqrt, Vector::<C, N>::sqrt, Float);
unary_func!(cos, Vector::<C, N>::cos, Float);
unary_func!(sin, Vector::<C, N>::sin, Float);
unary_func!(tanh, Vector::<C, N>::tanh, Float);
unary_func!(erf, Vector::<C, N>::erf, Float);
unary_func!(recip, Vector::<C, N>::recip, Float);
unary_func!(sign, sign_vector::<C, N>, Float);
unary_func!(abs, Vector::<C, N>::abs, Numeric);

#[cfg(test)]
mod tests {
    use super::normalize_reference_stride;

    #[test]
    fn zero_stride_on_a_singleton_reference_dimension_is_normalized() {
        assert_eq!(normalize_reference_stride(1, 0), 1);
        assert_eq!(normalize_reference_stride(1, 48), 48);
        assert_eq!(normalize_reference_stride(16, 48), 48);
        assert_eq!(normalize_reference_stride(16, 0), 0);
    }
}
