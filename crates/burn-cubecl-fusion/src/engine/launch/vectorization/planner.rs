use super::axis::VectorAxes;
use super::{
    super::{BlockPlan, HandleOutput, LaunchPlan},
    Vect,
};
use crate::{
    CubeFusionHandle,
    engine::{
        launch::{
            HandleInput,
            runner::{Vectorization, VectorizationHandle},
        },
        settings::{RefLayoutSetting, VectorizationSetting},
        trace::{FuseResources, TensorView, block::FuseBlock},
    },
};
use burn_backend::cubecl::dtype_to_storage_type;
use burn_fusion::stream::Context;
use burn_ir::TensorId;
use cubecl::{
    client::Client,
    ir::{ElemType, UIntKind},
};
use cubecl::{
    ir::VectorSize,
    quant::scheme::{QuantScheme, QuantStore, QuantValue},
};

/// Select the best vectorization factor for each tensor handle.
pub struct VectorizationPlanner<'a> {
    resources: &'a FuseResources,
    blocks: &'a Vec<FuseBlock>,
}

impl<'a> VectorizationPlanner<'a> {
    pub fn new(resources: &'a FuseResources, blocks: &'a Vec<FuseBlock>) -> Self {
        Self { resources, blocks }
    }

    pub fn run<Runner: Vectorization>(
        self,
        client: &Client,
        runner: &Runner,
        context: &Context<CubeFusionHandle>,
        plan: &mut LaunchPlan<'a>,
    ) {
        self.resolve_vector_axes(plan);

        let has_multiple_read = |tensor: &TensorId| {
            let mut read_count = 0;
            for block in plan.blocks.iter() {
                read_count += block.reads.get(tensor).map(|a| a.len()).unwrap_or(0);
            }
            read_count > 1
        };
        let tensors_reshaped = self.resources.views.iter().filter_map(|view| match view {
            TensorView::Reshape {
                reshaped, original, ..
            } => Some((
                context.tensors.get(reshaped).unwrap(),
                context.tensors.get(original).unwrap(),
                has_multiple_read(original),
            )),
            TensorView::SwapDims { .. } => None,
            TensorView::NhwcStrides { .. } => None,
        });
        let tensors_swapped = self.resources.views.iter().filter_map(|view| match view {
            TensorView::SwapDims {
                swapped,
                original,
                dims,
                ..
            } => Some((
                context.tensors.get(swapped).unwrap(),
                context.tensors.get(original).unwrap(),
                has_multiple_read(original),
                dims,
            )),
            TensorView::Reshape { .. } => None,
            TensorView::NhwcStrides { .. } => None,
        });

        let mut ref_elem = (ElemType::UInt(UIntKind::U64), 8);
        let mut quants_vector_sizes: Option<Vec<VectorSize>> = None;

        for input in plan.handle_inputs.iter() {
            let elem: ElemType = match input {
                HandleInput::Normal(h) => dtype_to_storage_type(h.global_ir.dtype),
                HandleInput::QuantValues(handle) => match handle.global_ir.dtype {
                    burn_std::DType::QFloat(scheme) => {
                        vector_sizes_quants(client, &mut quants_vector_sizes, scheme);
                        continue;
                    }
                    _ => panic!("Unable to retrieve the scheme for quantized values."),
                },
                HandleInput::QuantParams(..) => continue,
            };
            let elem_size = elem.size();

            if ref_elem.1 >= elem_size {
                ref_elem = (elem, elem_size);
            }
        }
        for r in plan.global_outputs.iter() {
            let elem: ElemType = dtype_to_storage_type(r.dtype);
            let elem_size = elem.size();

            if ref_elem.1 >= elem_size {
                ref_elem = (elem, elem_size);
            }
        }

        let filtered = plan
            .handle_inputs
            .iter()
            .map(|item| {
                item.as_normal()
                    // Filter out indexed resources.
                    .map(|item| !self.resources.indexed.contains_key(&item.relative_id))
                    .unwrap_or(true)
            })
            .collect::<Vec<_>>();

        let mut vector_sizes = match quants_vector_sizes {
            // Quantization normally triggers higher vectorization than anything else, no need to
            // compare to ref elem.
            Some(vector_sizes) => vector_sizes,
            None => client
                .io_optimized_vector_sizes(ref_elem.0.size())
                .collect::<Vec<_>>(),
        };
        vector_sizes.retain(|&size| size <= runner.max_width());
        let (vectorization_axis, refusals) =
            VectorAxes::resolve(runner, self.resources, context, plan).split();

        runner.vectorization(
            context,
            &mut plan.vectorizations,
            plan.handle_inputs
                .iter()
                .enumerate()
                .filter_map(|(i, item)| {
                    if filtered[i] {
                        Some(match item {
                            HandleInput::Normal(h) => {
                                VectorizationHandle::NormalInput(&h.handle, &h.global_ir)
                            }
                            HandleInput::QuantValues(h) => {
                                VectorizationHandle::QuantValues(&h.handle, &h.global_ir)
                            }
                            HandleInput::QuantParams(_) => VectorizationHandle::QuantParams,
                        })
                    } else {
                        None
                    }
                }),
            plan.global_outputs.iter(),
            tensors_reshaped,
            tensors_swapped,
            &vector_sizes,
            u8::MAX as usize,
            vectorization_axis,
        );

        for tensor in self.resources.indexed.keys() {
            let global = context.tensors.get(tensor).unwrap();
            plan.vectorizations.insert(global.id, Vect::Aligned(1));
        }

        for view in self.resources.views.iter() {
            if let TensorView::NhwcStrides { id, .. } = view {
                let global = context.tensors.get(id).unwrap();
                plan.vectorizations.insert(global.id, Vect::Aligned(1));
            }
        }

        // Tensors whose own layout cannot be lined up with the one their block
        // iterates in.
        refusals.apply(&mut plan.vectorizations);

        let mut block_vectorization = Vec::with_capacity(self.blocks.len());
        for _ in 0..self.blocks.len() {
            block_vectorization.push(Vec::new());
        }

        for (input_pos, handle) in plan.handle_inputs.iter_mut().enumerate() {
            let (global_ir, relative_id) = match handle {
                HandleInput::Normal(h) => (&h.global_ir, &h.relative_id),
                HandleInput::QuantValues(h) => (&h.global_ir, &h.relative_id),
                HandleInput::QuantParams(_) => continue,
            };
            let (vect, br) = match plan.vectorizations.get(&global_ir.id) {
                Some(v) => (v.vector_size(), v.is_broadcast()),
                None => panic!("No vectorization factor found for {:?}", global_ir.id),
            };

            for (block_pos, block_plan) in plan.blocks.iter().enumerate() {
                if block_plan.reads.contains_key(relative_id) {
                    block_vectorization[block_pos].push(BlockVectorization {
                        action: VectorizationAction::Input(input_pos),
                        potential: vect,
                        broadcasted: br,
                    });
                }
            }
        }

        for (output_pos, handle) in plan.handle_outputs.iter().enumerate() {
            if let HandleOutput::Owned {
                global_id,
                relative_id,
                ..
            } = handle
            {
                for (block_pos, block_plan) in plan.blocks.iter().enumerate() {
                    if block_plan.writes.contains_key(relative_id) {
                        let vectorization =
                            plan.vectorizations.get(global_id).unwrap().vector_size();
                        block_vectorization[block_pos].push(BlockVectorization {
                            action: VectorizationAction::Output(output_pos),
                            potential: vectorization,
                            broadcasted: false,
                        });
                    }
                }
            }
        }

        let mut previous_widths = Vec::with_capacity(block_vectorization.len());

        // Unhandled inputs might not get included in any fused blocks for now.
        //
        // So we ensure they are vectorized by setting their vectorization before we set the
        // vectorizations in blocks.
        //
        // Unhandled Outputs are correctly vectorized, so this is only necessary for inputs.
        for input in self.resources.inputs_unhandled.iter() {
            let pos = self
                .resources
                .inputs
                .get_index(*input)
                .unwrap_or_else(|| self.resources.inputs.get_index_quant(*input).unwrap());
            let input_global = context.tensors.get(input).unwrap();

            match plan.vectorizations.get(&input_global.id).unwrap() {
                Vect::Aligned(vect) => {
                    let handle = &mut plan.handle_inputs[pos];
                    match handle {
                        HandleInput::Normal(handle) => {
                            handle.vector_size = *vect;
                        }
                        HandleInput::QuantValues(handle) => {
                            handle.vector_size = *vect;
                        }
                        HandleInput::QuantParams(_) => {}
                    }
                }
                Vect::Broadcasted => {}
            }
        }

        for ((tmp, block_plan), block) in block_vectorization
            .into_iter()
            .zip(plan.blocks.iter_mut())
            .zip(self.blocks)
        {
            match block.settings.vectorization {
                VectorizationSetting::Activated => {
                    apply_vectorization_block(
                        tmp,
                        &mut plan.handle_inputs,
                        &mut plan.handle_outputs,
                        block_plan,
                        u8::MAX as usize,
                    );
                }
                VectorizationSetting::SmallerOrEqualThanPreviousBlock { block_pos } => {
                    apply_vectorization_block(
                        tmp,
                        &mut plan.handle_inputs,
                        &mut plan.handle_outputs,
                        block_plan,
                        previous_widths[block_pos],
                    );
                    if block_plan.width == 0 {
                        block_plan.width = previous_widths[block_pos];
                    }
                }
                VectorizationSetting::EqualThanPreviousBlock { block_pos } => {
                    apply_vectorization_block(
                        tmp,
                        &mut plan.handle_inputs,
                        &mut plan.handle_outputs,
                        block_plan,
                        previous_widths[block_pos],
                    );
                    // Enforces the width.
                    block_plan.width = previous_widths[block_pos];
                }
                VectorizationSetting::Deactivated => {
                    apply_vectorization_block(
                        tmp,
                        &mut plan.handle_inputs,
                        &mut plan.handle_outputs,
                        block_plan,
                        1,
                    );
                    block_plan.width = 1;
                }
            }

            // When only virtual inputs/outputs are present for a block, we need to set a width.
            if block_plan.width == 0 {
                if let Some(w) = previous_widths.last() {
                    block_plan.width = *w;
                } else {
                    block_plan.width = 1;
                }
            }

            previous_widths.push(block_plan.width);
        }
    }
}

impl VectorizationPlanner<'_> {
    /// Resolve axes after reference selection so inherited blocks use the same axis.
    fn resolve_vector_axes(&self, plan: &mut LaunchPlan) {
        for (i, block) in self.blocks.iter().enumerate() {
            plan.blocks[i].vector_axis = match block.settings.ref_layout {
                RefLayoutSetting::Any => plan.blocks[i].reference.permuted_axis(),
                RefLayoutSetting::OnlyContiguous => None,
                RefLayoutSetting::SameAsBlock { block_pos } => {
                    plan.blocks[block_pos as usize].vector_axis
                }
            };
        }
    }
}

#[derive(Debug)]
enum VectorizationAction {
    Input(usize),
    Output(usize),
}

#[derive(Debug)]
struct BlockVectorization {
    action: VectorizationAction,
    potential: VectorSize,
    broadcasted: bool,
}

fn apply_vectorization_block(
    block_vectorization: Vec<BlockVectorization>,
    inputs: &mut [HandleInput],
    outputs: &mut [HandleOutput],
    block_plan: &mut BlockPlan,
    max: VectorSize,
) {
    for item in block_vectorization {
        match item.action {
            VectorizationAction::Input(pos) => {
                let (vect, br) = if item.potential <= max {
                    (item.potential, item.broadcasted)
                } else {
                    (1, false)
                };

                match &mut inputs[pos] {
                    HandleInput::Normal(input) => {
                        input.vector_size = vect;
                        input.broadcated = br;
                    }
                    HandleInput::QuantValues(input) => {
                        input.vector_size = vect;
                    }
                    HandleInput::QuantParams(_) => {
                        // Not vectorized
                    }
                }

                if block_plan.width < vect {
                    block_plan.width = vect;
                }
            }
            VectorizationAction::Output(pos) => {
                if let HandleOutput::Owned { vectorization, .. } = &mut outputs[pos] {
                    let vect = if item.potential <= max {
                        item.potential
                    } else {
                        1
                    };
                    *vectorization = vect;

                    if block_plan.width < vect {
                        block_plan.width = vect;
                    }
                }
            }
        }
    }
}

fn vector_sizes_quants(
    client: &Client,
    quants_vector_sizes: &mut Option<Vec<VectorSize>>,
    scheme: QuantScheme,
) {
    match scheme.store {
        QuantStore::Native => match scheme.value {
            // Type sizes are the same so just treat fp8/fp4x2 as i8
            QuantValue::Q8F
            | QuantValue::Q8S
            | QuantValue::E4M3
            | QuantValue::E5M2
            | QuantValue::E2M1 => {
                let vector_sizes = client
                    .io_optimized_vector_sizes(size_of::<i8>())
                    .collect::<Vec<_>>();

                match &quants_vector_sizes {
                    Some(sizes) => {
                        if sizes[0] < vector_sizes[0] {
                            *quants_vector_sizes = Some(vector_sizes);
                        }
                    }
                    None => {
                        *quants_vector_sizes = Some(vector_sizes);
                    }
                }
            }
            QuantValue::Q4F | QuantValue::Q4S | QuantValue::Q2F | QuantValue::Q2S => {
                unreachable!("Can't store native sub-byte values")
            }
            other => unreachable!("no fused quantized input is {other:?}: fusion declines it"),
        },
        QuantStore::PackedU32(packed_dim) => {
            let mut vector_sizes = client
                .io_optimized_vector_sizes(size_of::<u32>())
                .collect::<Vec<_>>();

            for val in vector_sizes.iter_mut() {
                *val *= scheme.num_quants();
            }

            let min = *vector_sizes.last().unwrap();

            // We need to put back values that are not multiple of num_quants, but may be good
            // vectorization factor for other handles in a fused trace.
            for val in client.io_optimized_vector_sizes(size_of::<u32>()) {
                if val < min {
                    vector_sizes.push(val);
                }
            }

            if packed_dim != 0 {
                // A moved packed axis uses scalar gathers and unpacks one storage word at a time.
                // Keep output vectors at most as wide as the unpacked word to preserve the
                // dynamic vector type used by the dequantization kernel.
                vector_sizes.retain(|size| *size <= scheme.num_quants());
            }

            match &quants_vector_sizes {
                Some(sizes) => {
                    if sizes[0] < vector_sizes[0] {
                        let mut min = *vector_sizes.last().unwrap();

                        while min > 1 {
                            min /= 2;
                            vector_sizes.push(min);
                        }
                        *quants_vector_sizes = Some(vector_sizes);
                    }
                }
                None => {
                    *quants_vector_sizes = Some(vector_sizes);
                }
            }
        }
        QuantStore::PackedNative(_) => {
            panic!("Not yet supported")
        }
    };
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{
        codegen::ir::{FuseArg, FuseType, LayoutInfo},
        launch::ReferenceSelection,
        settings::FuseSettings,
    };
    use burn_std::{Shape, Strides};
    use std::collections::BTreeMap;

    fn channels_last_reference() -> ReferenceSelection {
        ReferenceSelection::Concrete {
            layout: FuseArg::Output(0, FuseType::F32, LayoutInfo::IsRef),
            shape: Shape::from([2, 4, 1, 1]),
            strides: Strides::new(&[4, 1, 4, 4]),
        }
    }

    fn last_block_axis(
        layouts: &[RefLayoutSetting],
        reference: ReferenceSelection,
    ) -> Option<usize> {
        let blocks: Vec<_> = layouts
            .iter()
            .map(|&ref_layout| FuseBlock {
                settings: FuseSettings {
                    ref_layout,
                    ..Default::default()
                },
                shape_ref: Shape::from([2, 4, 1, 1]),
                ops: Vec::new(),
                reads: BTreeMap::new(),
                writes: BTreeMap::new(),
            })
            .collect();
        let resources = FuseResources::default();
        let mut plan = LaunchPlan::new(&blocks);
        for block in &mut plan.blocks {
            block.reference = reference.clone();
        }

        VectorizationPlanner::new(&resources, &blocks).resolve_vector_axes(&mut plan);
        plan.blocks.last().unwrap().vector_axis
    }

    #[test]
    fn any_layout_uses_the_channel_axis_of_a_channels_last_reference() {
        let axis = last_block_axis(&[RefLayoutSetting::Any], channels_last_reference());
        assert_eq!(axis, Some(1));
    }

    #[test]
    fn contiguous_only_uses_the_last_axis_of_a_channels_last_reference() {
        let axis = last_block_axis(
            &[RefLayoutSetting::OnlyContiguous],
            channels_last_reference(),
        );
        assert_eq!(axis, None);
    }

    #[test]
    fn any_layout_uses_the_last_axis_for_a_runtime_reference() {
        let axis = last_block_axis(
            &[RefLayoutSetting::Any],
            ReferenceSelection::Runtime { pos: 0 },
        );
        assert_eq!(axis, None);
    }

    #[test]
    fn same_as_block_inherits_the_channel_axis() {
        let layouts = [
            RefLayoutSetting::Any,
            RefLayoutSetting::OnlyContiguous,
            RefLayoutSetting::SameAsBlock { block_pos: 0 },
        ];
        assert_eq!(
            last_block_axis(&layouts, channels_last_reference()),
            Some(1)
        );
    }

    #[test]
    fn same_as_block_inherits_the_last_axis() {
        let layouts = [
            RefLayoutSetting::Any,
            RefLayoutSetting::OnlyContiguous,
            RefLayoutSetting::SameAsBlock { block_pos: 1 },
        ];
        assert_eq!(last_block_axis(&layouts, channels_last_reference()), None);
    }
}
