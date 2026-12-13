use crate::{
    kernel::{memory_order::in_memory_order, utils::address_type},
    ops::{max_vector_size, numeric::empty_device_dtype},
    tensor::CubeTensor,
};
use burn_backend::cubecl::dtype_to_storage_type;
use burn_backend::{DType, TensorMetadata};
use cubecl::std::tensor::layout::linear::{LinearView, LinearViewMut};
use cubecl::{calculate_cube_count_elemwise, prelude::*};

/// Inclusive lower and exclusive upper float bounds for a float -> integer cast.
/// Inputs outside `[lower, upper)` saturate to the target integer's min/max,
/// matching Rust's float-to-int `as` semantics.
fn int_saturation_bounds(dtype: DType) -> Option<(f64, f64)> {
    let bits = match dtype {
        DType::I8 | DType::U8 => 8,
        DType::I16 | DType::U16 => 16,
        DType::I32 | DType::U32 => 32,
        DType::I64 | DType::U64 => 64,
        _ => return None,
    };
    if dtype.is_uint() {
        Some((0.0, 2f64.powi(bits)))
    } else {
        Some((-2f64.powi(bits - 1), 2f64.powi(bits - 1)))
    }
}

/// A bound the input float type cannot represent becomes infinity: no finite input
/// can reach it, so that side of the finite-range saturation is unreachable. The
/// kernel still handles `±inf` itself before comparing against these bounds.
fn input_saturation_bound(bound: f64, dtype_input: DType) -> f64 {
    match dtype_input.finfo() {
        Some(info) if bound > info.max => f64::INFINITY,
        Some(info) if bound < info.min => f64::NEG_INFINITY,
        _ => bound,
    }
}

#[cube(launch, address_type = "dynamic")]
pub(crate) fn cast_element<I: Numeric, O: Numeric, N: Size>(
    input: LinearView<'_, Vector<I, N>>,
    mut output: LinearViewMut<'_, Vector<O, N>>,
    #[define(I, O)] _dtypes: [ElemType; 2],
) {
    if !output.is_in_bounds(ABSOLUTE_POS) {
        terminate!();
    }

    output.write(ABSOLUTE_POS, Vector::cast_from(input.read(ABSOLUTE_POS)));
}

/// Saturating float -> integer cast. Every branch is evaluated, so the raw cast
/// result is only selected for values already inside the target integer range.
#[cube(launch, address_type = "dynamic")]
pub(crate) fn cast_float_to_int_saturating<I: Float, O: Int, N: Size>(
    input: LinearView<'_, Vector<I, N>>,
    mut output: LinearViewMut<'_, Vector<O, N>>,
    lower: InputScalar,
    upper: InputScalar,
    #[define(I, O)] _dtypes: [ElemType; 2],
) {
    if !output.is_in_bounds(ABSOLUTE_POS) {
        terminate!();
    }

    let value = input.read(ABSOLUTE_POS);
    let lower = Vector::new(lower.get::<I>());
    let upper = Vector::new(upper.get::<I>());
    let casted = Vector::<O, N>::cast_from(value);

    // Select branches so the raw cast result is never observed for special values.
    // Infinity is handled explicitly because an unreachable bound is passed as `±inf`,
    // which `value < lower` / `value >= upper` cannot catch for the infinity itself.
    let zero = Vector::<I, N>::zeroed();
    let saturated = select_many(value.is_nan(), Vector::<O, N>::zeroed(), casted);
    let saturated = select_many(
        value.is_inf().vec_and(value.less_than(&zero)),
        Vector::new(O::min_value()),
        saturated,
    );
    let saturated = select_many(
        value.is_inf().vec_and(value.greater_than(&zero)),
        Vector::new(O::max_value()),
        saturated,
    );
    let saturated = select_many(
        value.less_than(&lower),
        Vector::new(O::min_value()),
        saturated,
    );
    let saturated = select_many(
        value.greater_equal(&upper),
        Vector::new(O::max_value()),
        saturated,
    );

    output.write(ABSOLUTE_POS, saturated);
}

/// Cast a tensor to the given element type.
///
/// Note: When input element is semantically a boolean, prefer bool_cast function.
pub fn cast(input: CubeTensor, dtype: DType) -> CubeTensor {
    let dtype_output = match dtype {
        DType::Flex32 => DType::F32,
        _ => dtype,
    };
    let dtype_input = match input.dtype {
        DType::Flex32 => DType::F32,
        _ => input.dtype,
    };

    if dtype_input == dtype_output {
        return CubeTensor { dtype, ..input };
    }

    // Walked in the input's memory order, like the unary kernels: a channels-last tensor is then
    // read along its contiguous dimension, vectorized, and its output is laid out the same way.
    let output_shape = input.shape();
    in_memory_order([input], output_shape, |[input], shape| {
        let client = input.client.clone();
        let vector_size = max_vector_size(&input);
        let num_elems: usize = input.meta.num_elements();

        let working_units = num_elems / vector_size as usize;
        let cube_dim = CubeDim::new(&client, working_units);
        let cube_count = calculate_cube_count_elemwise(&client, working_units, cube_dim);

        let output = empty_device_dtype(
            client.clone(),
            input.device.clone(),
            shape,
            dtype, // We take the same dtype as passed as input (Flex32 not F32)
        );

        let input_type = dtype_to_storage_type(dtype_input);
        let output_type = dtype_to_storage_type(dtype_output);
        let saturating_bounds =
            if dtype_input.is_float() && (dtype_output.is_int() || dtype_output.is_uint()) {
                int_saturation_bounds(dtype_output).map(|(lower, upper)| {
                    (
                        InputScalar::new(input_saturation_bound(lower, dtype_input), input_type),
                        InputScalar::new(input_saturation_bound(upper, dtype_input), input_type),
                    )
                })
            } else {
                None
            };

        if let Some((lower, upper)) = saturating_bounds {
            cast_float_to_int_saturating::launch(
                &client,
                cube_count,
                cube_dim,
                address_type!(input, output),
                vector_size,
                input.into_linear_view(),
                output.clone().into_linear_view(),
                lower,
                upper,
                [input_type, output_type],
            );
        } else {
            cast_element::launch(
                &client,
                cube_count,
                cube_dim,
                address_type!(input, output),
                vector_size,
                input.into_linear_view(),
                output.clone().into_linear_view(),
                [input_type, output_type],
            );
        }

        output
    })
}
