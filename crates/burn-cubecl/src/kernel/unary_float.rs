use crate::kernel::memory_order::in_memory_order;
use crate::{
    kernel::utils::address_type,
    ops::{max_vector_size, numeric::empty_device_dtype},
    tensor::CubeTensor,
};
use burn_backend::TensorMetadata;
use burn_backend::cubecl::dtype_to_storage_type;
use cubecl::{
    calculate_cube_count_elemwise,
    prelude::*,
    std::tensor::layout::linear::{LinearView, LinearViewMut},
};

pub(crate) trait FloatUnaryOpFamily: 'static + Send + Sync {
    type Options: LaunchArg;
    type Unary<F: Float, N: Size>: FloatUnaryOp<F, N, Options = Self::Options>;
}

#[cube]
pub(crate) trait FloatUnaryOp<F: Float, N: Size>: 'static + Send + Sync {
    type Options: LaunchArg;

    fn execute(input: Vector<F, N>, options: &Self::Options) -> Vector<F, N>;
}

#[cube(launch_unchecked, address_type = "dynamic")]
pub(crate) fn unary_float<F: Float, N: Size, O: FloatUnaryOpFamily>(
    input: LinearView<'_, Vector<F, N>>,
    mut output: LinearViewMut<'_, Vector<F, N>>,
    options: &O::Options,
    #[define(F)] _dtype: ElemType,
) {
    if !output.is_in_bounds(ABSOLUTE_POS) {
        terminate!();
    }

    output.write(
        ABSOLUTE_POS,
        O::Unary::<F, N>::execute(input.read(ABSOLUTE_POS), options),
    );
}

pub(crate) fn launch_unary_float<O, Args>(tensor: CubeTensor, args: Args) -> CubeTensor
where
    // Magic fix for lifetime, the closure is supposed to capture everything required to create the
    // argument.
    for<'a> Args: FnOnce(&'a ()) -> RuntimeArg<O::Options>,
    O: FloatUnaryOpFamily,
{
    let output_shape = tensor.shape();
    in_memory_order([tensor], output_shape, |[tensor], shape_out| {
        let vector_size = max_vector_size(&tensor);

        let client = tensor.client.clone();
        let num_elems = tensor.meta.num_elements();

        let working_units = num_elems / vector_size as usize;
        let cube_dim = CubeDim::new(&tensor.client, working_units);
        let cube_count = calculate_cube_count_elemwise(&tensor.client, working_units, cube_dim);
        let dtype = tensor.dtype;

        unsafe {
            if tensor.can_mut() && tensor.is_nonoverlapping() {
                unary_float::launch_unchecked::<O>(
                    &client,
                    cube_count,
                    cube_dim,
                    address_type!(tensor),
                    vector_size,
                    tensor.clone().into_linear_view(),
                    tensor.as_linear_view_alias(0),
                    args(&()),
                    dtype_to_storage_type(dtype),
                );

                tensor
            } else {
                let output = empty_device_dtype(
                    tensor.client.clone(),
                    tensor.device.clone(),
                    shape_out,
                    tensor.dtype,
                );

                unary_float::launch_unchecked::<O>(
                    &client,
                    cube_count,
                    cube_dim,
                    address_type!(tensor, output),
                    vector_size,
                    tensor.into_linear_view(),
                    output.clone().into_linear_view(),
                    args(&()),
                    dtype_to_storage_type(dtype),
                );

                output
            }
        }
    })
}

/// Use comptime enum to implement all unary operations that don't have any input argument in the
/// kernel definition.
pub(crate) mod unary_basic {
    use super::*;
    use cubecl::ir::FloatKind;

    pub(crate) fn launch<Args>(tensor: CubeTensor, args: Args) -> CubeTensor
    where
        for<'a> Args: FnOnce(&'a ()) -> BasicFloatUnaryKind,
    {
        launch_unary_float::<BasicFloatUnary, _>(tensor, |input| {
            BasicFloatUnaryOptionsLaunch::new(args(input))
        })
    }

    #[derive(Clone, Copy, Debug, Hash, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
    pub enum BasicFloatUnaryKind {
        Exp,
        Log,
        Log1p,
        Expm1,
        Sqrt,
        Abs,
        Sign,
        ArcCos,
        ArcCosh,
        ArcSin,
        ArcSinh,
        ArcTan,
        ArcTanh,
        Cos,
        Cosh,
        Sin,
        Sinh,
        Tan,
        Tanh,
        Round,
        Floor,
        Ceil,
        Trunc,
        Erf,
        Recip,
        Gelu,
        Sigmoid,
    }

    #[derive(CubeLaunch, CubeType)]
    struct BasicFloatUnaryOptions {
        #[cube(comptime)]
        kind: BasicFloatUnaryKind,
    }
    struct BasicFloatUnary;

    #[cube]
    impl<F: Float, N: Size> FloatUnaryOp<F, N> for BasicFloatUnary {
        type Options = BasicFloatUnaryOptions;

        fn execute(input: Vector<F, N>, options: &Self::Options) -> Vector<F, N> {
            match comptime![options.kind] {
                BasicFloatUnaryKind::Exp => Vector::exp(input),
                BasicFloatUnaryKind::Log => Vector::ln(input),
                BasicFloatUnaryKind::Log1p => Vector::log1p(input),
                BasicFloatUnaryKind::Expm1 => Vector::exp_m1(input),
                BasicFloatUnaryKind::Sqrt => Vector::sqrt(input),
                BasicFloatUnaryKind::Abs => Vector::abs(input),
                BasicFloatUnaryKind::Sign => sign_vector(input),
                BasicFloatUnaryKind::Cos => Vector::cos(input),
                BasicFloatUnaryKind::Sin => Vector::sin(input),
                BasicFloatUnaryKind::Tan => Vector::tan(input),
                // The SPIR-V GLSL.std.450 implementations compute these through `exp(x)`.
                // That overflows one `ln(2)` before the mathematically correct result does.
                // Shift the exponent by `ln(2)` and evaluate in f32 so f16 intermediates do not
                // overflow.
                BasicFloatUnaryKind::Cosh => stable_cosh(input),
                BasicFloatUnaryKind::Sinh => stable_sinh(input),
                BasicFloatUnaryKind::Tanh => Vector::tanh(input),
                BasicFloatUnaryKind::Round => Vector::round(input),
                BasicFloatUnaryKind::Floor => Vector::floor(input),
                BasicFloatUnaryKind::Ceil => Vector::ceil(input),
                BasicFloatUnaryKind::Trunc => Vector::trunc(input),
                BasicFloatUnaryKind::Erf => Vector::erf(input),
                BasicFloatUnaryKind::Recip => Vector::recip(input),
                BasicFloatUnaryKind::ArcCos => Vector::acos(input),
                BasicFloatUnaryKind::ArcCosh => Vector::acosh(input),
                BasicFloatUnaryKind::ArcSin => Vector::asin(input),
                BasicFloatUnaryKind::ArcSinh => Vector::asinh(input),
                BasicFloatUnaryKind::ArcTan => Vector::atan(input),
                BasicFloatUnaryKind::ArcTanh => Vector::atanh(input),
                BasicFloatUnaryKind::Gelu => {
                    let dtype = elem_type_of::<F>().comptime();
                    let define!(C) = comptime!(match dtype {
                        ElemType::Float(cubecl::ir::FloatKind::F64) => dtype,
                        _ => ElemType::Float(cubecl::ir::FloatKind::F32),
                    });

                    let x = Vector::<C, N>::cast_from(input);
                    let half = Vector::<C, N>::new(<C as Float>::new(0.5));
                    let one = Vector::<C, N>::new(<C as Float>::new(1.0));
                    let inv_sqrt2 =
                        Vector::<C, N>::new(<C as Float>::new(core::f64::consts::FRAC_1_SQRT_2));
                    let y = half * x * (one + Vector::erf(x * inv_sqrt2));
                    Vector::<F, N>::cast_from(y)
                }
                BasicFloatUnaryKind::Sigmoid => {
                    let dtype = elem_type_of::<F>().comptime();
                    let define!(C) = comptime!(match dtype {
                        ElemType::Float(cubecl::ir::FloatKind::F64) => dtype,
                        _ => ElemType::Float(cubecl::ir::FloatKind::F32),
                    });

                    let x = Vector::<C, N>::cast_from(input);
                    let one = Vector::<C, N>::new(<C as Float>::new(1.0));
                    let y = one / (one + Vector::exp(-x));
                    Vector::<F, N>::cast_from(y)
                }
            }
        }
    }

    #[cube]
    fn stable_cosh<F: Float, N: Size>(input: Vector<F, N>) -> Vector<F, N> {
        let dtype = elem_type_of::<F>().comptime();
        let define!(C) = comptime!(match dtype {
            ElemType::Float(cubecl::ir::FloatKind::F64) => dtype,
            _ => ElemType::Float(cubecl::ir::FloatKind::F32),
        });
        let x = Vector::<C, N>::cast_from(Vector::abs(input));
        let one = Vector::<C, N>::new(<C as Float>::new(1.0));
        let two_x = x * Vector::<C, N>::new(<C as Float>::new(-2.0));
        let scale =
            Vector::exp(x - Vector::<C, N>::new(<C as Float>::new(core::f64::consts::LN_2)));
        Vector::<F, N>::cast_from(scale * (one + Vector::exp(two_x)))
    }

    #[cube]
    fn stable_sinh<F: Float, N: Size>(input: Vector<F, N>) -> Vector<F, N> {
        let dtype = elem_type_of::<F>().comptime();
        let define!(C) = comptime!(match dtype {
            ElemType::Float(cubecl::ir::FloatKind::F64) => dtype,
            _ => ElemType::Float(cubecl::ir::FloatKind::F32),
        });
        let x = Vector::<C, N>::cast_from(Vector::abs(input));
        let two_x = x * Vector::<C, N>::new(<C as Float>::new(-2.0));
        let scale =
            Vector::exp(x - Vector::<C, N>::new(<C as Float>::new(core::f64::consts::LN_2)));
        let magnitude = scale * (-Vector::exp_m1(two_x));
        let zero = Vector::<C, N>::new(<C as Float>::new(0.0));
        let negative = Vector::<C, N>::cast_from(input).less_than(&zero);
        let result = Vector::<F, N>::cast_from(select_many(negative, -magnitude, magnitude));
        let is_zero = input.equal(&Vector::new(F::new(0.0)));
        select_many(is_zero, input, result)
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

    impl FloatUnaryOpFamily for BasicFloatUnary {
        type Options = BasicFloatUnaryOptions;
        type Unary<F: Float, N: Size> = Self;
    }
}
