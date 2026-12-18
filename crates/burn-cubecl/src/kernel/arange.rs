use crate::{CubeDevice, ops, tensor::CubeTensor};
use burn_backend::cubecl::dtype_to_storage_type;
use burn_backend::{DType, Shape};
use burn_std::IntRange;
use cubecl::{
    calculate_cube_count_elemwise, ir::UIntKind, prelude::*,
    std::tensor::layout::linear::LinearViewMut,
};

/// Writes each vector of `output` from the range origin `start` and unsigned stride `step`.
#[cube(launch, address_type = "dynamic")]
fn arange_kernel<E: Int, W: Int, N: Size>(
    mut output: LinearViewMut<'_, Vector<E, N>>,
    start: InputScalar,
    step: InputScalar,
    #[define(E, W)] _dtypes: [ElemType; 2],
) {
    if !output.is_in_bounds(ABSOLUTE_POS) {
        terminate!();
    }

    let start = start.get::<W>();
    let step = step.get::<W>();
    let first = ABSOLUTE_POS * N::value();
    let mut values = Vector::<E, N>::empty();
    #[unroll]
    for lane in 0..N::value() {
        let index = W::cast_from(first + lane);
        values.insert(lane, E::cast_from(start + index * step));
    }
    output.write(ABSOLUTE_POS, values);
}

pub(crate) fn arange(range: IntRange, device: &CubeDevice, dtype: DType) -> CubeTensor {
    let output = ops::empty(Shape::new([range.len()]), device, dtype);
    if range.is_empty() {
        return output;
    }

    // Unsigned arithmetic preserves the low output bits even when the signed stride would overflow.
    let (word, start, step) = match dtype {
        DType::I64 | DType::U64 => (UIntKind::U64, range.start() as u64, range.step()),
        _ => (
            UIntKind::U32,
            u64::from(range.start() as u32),
            u64::from(range.step() as u32),
        ),
    };
    let vector_size = ops::max_vector_size(&output);
    let working_units = range.len() / vector_size as usize;
    let cube_dim = CubeDim::new(&output.client, working_units.min(u32::MAX as usize));
    let required_cubes = working_units.div_ceil(cube_dim.num_elems() as usize);
    assert!(
        u32::try_from(required_cubes).is_ok(),
        "arange requires {required_cubes} workgroups, exceeding CubeCL's workgroup count limit"
    );
    let cube_count = calculate_cube_count_elemwise(&output.client, working_units, cube_dim);
    arange_kernel::launch(
        &output.client,
        cube_count,
        cube_dim,
        output.required_address_type(),
        vector_size,
        output.clone().into_linear_view(),
        InputScalar::new(start, word),
        InputScalar::new(step, word),
        [dtype_to_storage_type(dtype), word.into()],
    );
    output
}
