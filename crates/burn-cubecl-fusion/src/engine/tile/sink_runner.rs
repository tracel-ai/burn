use super::{
    geometry::block_element_count, sink::TraceSink, sink_arg::TraceSinkArgLaunch,
    sink_error::TileSinkError,
};
use crate::{
    CubeFusionHandle,
    engine::{
        codegen::ir::{FuseArg, FuseBlockConfig, GlobalArgsLaunch},
        launch::{
            runner::{TraceRunner, Vectorization, VectorizationAxis, VectorizationHandle},
            vectorization::{Vect, vectorization_default},
        },
    },
};
use burn_fusion::stream::Context;
use burn_ir::{TensorId, TensorIr};
use core::cell::Cell;
use cubecl::{client::Client, ir::VectorSize, tile::launch::SinkLaunch};
use std::collections::BTreeMap;

/// A routine's product, prepared for a sink, run by the trace launcher with the trace's block as
/// its output.
///
/// The routine binds its own operands before the launcher runs, so the launch rides here, taken
/// once: [`TraceRunner::run`] takes `&self`.
pub(crate) struct SinkRunner<L> {
    launch: Cell<Option<L>>,
    product: FuseArg,
    /// The width the routine stores its lines in, which the block must store in too.
    width: usize,
    /// The elements the routine stores, which the block must cover exactly.
    elements: usize,
}

impl<L: SinkLaunch> SinkRunner<L> {
    pub(crate) fn new(launch: L, product: FuseArg) -> Self {
        Self {
            width: launch.width(),
            elements: launch.elements(),
            launch: Cell::new(Some(launch)),
            product,
        }
    }
}

/// Burn's planning, under the routine's store width: the block is planned around a kernel whose
/// width is already settled.
impl<L> Vectorization for SinkRunner<L> {
    fn vectorization<'a>(
        &self,
        _context: &Context<CubeFusionHandle>,
        vectorizations: &mut BTreeMap<TensorId, Vect>,
        inputs: impl Iterator<Item = VectorizationHandle<'a>>,
        outputs: impl Iterator<Item = &'a TensorIr>,
        reshaped: impl Iterator<Item = (&'a TensorIr, &'a TensorIr, bool)>,
        swapped: impl Iterator<Item = (&'a TensorIr, &'a TensorIr, bool, &'a (usize, usize))>,
        vector_sizes: &[VectorSize],
        max: VectorSize,
        axis: VectorizationAxis,
    ) {
        let fitting: Vec<VectorSize> = vector_sizes
            .iter()
            .copied()
            .filter(|&size| size <= self.width)
            .collect();
        vectorization_default(
            vectorizations,
            inputs,
            outputs,
            reshaped,
            swapped,
            &fitting,
            &Default::default(),
            max.min(self.width),
            &axis,
        )
    }
}

impl<L: SinkLaunch> TraceRunner for SinkRunner<L> {
    type Error = TileSinkError;

    fn run<'a>(
        &'a self,
        _client: &'a Client,
        inputs: GlobalArgsLaunch,
        outputs: GlobalArgsLaunch,
        configs: &'a [FuseBlockConfig],
    ) -> Result<(), TileSinkError> {
        let launch = self.launch.take().ok_or(TileSinkError::RanTwice)?;
        let [config] = configs else {
            return Err(TileSinkError::NotOneBlock {
                block_count: configs.len(),
            });
        };
        // The routine's write position counts lines of its width, the block's lines of its own:
        // any other block width would read the tail's inputs at another element than the one
        // being written.
        if config.width != self.width {
            return Err(TileSinkError::BlockWidth {
                block_width: config.width,
                store_width: self.width,
            });
        }
        // The routine writes its own count of elements: a block covering another count would be
        // left partly unwritten, or run past the product.
        let covered = block_element_count(&inputs, &outputs, config);
        if covered != self.elements {
            return Err(TileSinkError::BlockCoverage {
                block_elements: covered,
                store_elements: self.elements,
            });
        }
        let (product, config) = (self.product.clone(), config.clone());
        launch.launch::<TraceSink>(|sink| {
            TraceSinkArgLaunch::of(inputs, outputs, sink, product, config)
        });
        Ok(())
    }
}
