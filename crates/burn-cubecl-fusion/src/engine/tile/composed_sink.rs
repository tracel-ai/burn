//! Generic bridge from [`PreparedSink`] or any [`SinkLaunch`] into a fusion trace
//! ([`ComposedSink`], [`ComposedSinkError`]).

use super::sink::{TraceSink, TraceSinkArgLaunch};
use crate::{
    CubeFusionHandle,
    engine::{
        codegen::ir::{FuseArg, FuseBlockConfig, GlobalArgsLaunch, RefLayout, VirtualLayout},
        launch::{
            FuseTraceLauncher,
            runner::{TraceRunner, Vectorization, VectorizationAxis, VectorizationHandle},
            vectorization::{Vect, vectorization_default},
        },
        trace::{FuseTrace, TraceError, TuneOutput},
    },
};
use burn_fusion::stream::Context;
use burn_ir::{TensorId, TensorIr};
use core::cell::{Ref, RefCell};
use cubecl::{
    Device,
    client::Client,
    ir::VectorSize,
    tile::launch::{Decline, SinkLaunch},
};
use cubek::compose::{
    Candidate, PreparedLaunch, PreparedSink, SinkBinding, SinkOperands, StagePlan,
};
use cubek::std::Hardware;
use cubek::std::sink::{SinkContract, SinkOutputShape};
use std::collections::BTreeMap;

/// Reason a [`ComposedSink`] declined preparation, peer validation, or trace launch.
#[derive(Debug)]
pub enum ComposedSinkError {
    /// The producer or sink contract declined the launch, or peer sinks disagreed.
    Declined(Decline),
    /// The trace runner was invoked after its single-use launch was already consumed or borrowed.
    RanTwice,
    /// The trace did not contain exactly one fusion block for the sink to write into.
    NotOneBlock {
        /// Number of fusion blocks supplied by the trace launcher.
        block_count: usize,
    },
    /// The trace block's line width disagreed with the producer's settled output vector width.
    BlockWidth {
        /// Vector width chosen for the trace block, in elements.
        block_width_count: usize,
        /// Settled output vector width of the producer launch, in elements.
        store_width_count: usize,
    },
    /// The trace block's reference layout covered a different element count than the producer.
    BlockCoverage {
        /// Element count covered by the trace block's reference layout.
        block_element_count: usize,
        /// Logical element count written by the producer launch.
        store_element_count: usize,
    },
}

impl core::fmt::Display for ComposedSinkError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Declined(why) => write!(f, "sink declined: {why:?}"),
            Self::RanTwice => write!(f, "the launcher ran the trace twice"),
            Self::NotOneBlock { block_count } => {
                write!(f, "the trace holds {block_count} blocks, not one")
            }
            Self::BlockWidth {
                block_width_count,
                store_width_count,
            } => write!(
                f,
                "the block stores lines of {block_width_count}, the routine lines of {store_width_count}"
            ),
            Self::BlockCoverage {
                block_element_count,
                store_element_count,
            } => write!(
                f,
                "the block covers {block_element_count} elements, the routine stores {store_element_count}"
            ),
        }
    }
}

impl core::error::Error for ComposedSinkError {}

/// Bridges a validated [`PreparedSink`] or any [`SinkLaunch`] into a fusion trace via
/// [`TraceSink`] and [`FuseTraceLauncher`].
///
/// # Assumptions
///
/// - `product` names the unhandled output [`FuseArg`] in the target [`FuseTrace`].
/// - Operands or bindings supplied to [`from_prepared`](Self::from_prepared) and
///   [`from_stage_candidate`](Self::from_stage_candidate) match the prepared launch and hardware.
///
/// # Guarantees
///
/// - [`trace_contract`](Self::trace_contract) sets `single_write_per_cell = true` and
///   `allow_plane_group_region = true` with no extra barrier or uniformity constraints.
/// - [`from_prepared`](Self::from_prepared) and [`from_stage_candidate`](Self::from_stage_candidate)
///   validate the [`SinkContract`] before returning; declines dispatch no GPU work.
/// - [`Vectorization::vectorization`] caps trace vector widths at [`width_count`](Self::width_count)
///   and reuses its scratch buffer in place.
/// - [`TraceRunner::run`] validates single-use, single-block, width, and coverage before consuming
///   the held [`SinkLaunch`]; any validation failure leaves the sink unconsumed and dispatches no
///   kernel.
pub struct ComposedSink<L = PreparedSink> {
    runner: SinkTraceRunner<L>,
    prepared: Option<(SinkOutputShape, SinkContract)>,
}

impl<L: SinkLaunch> ComposedSink<L> {
    /// Wraps any [`SinkLaunch`] and its output [`FuseArg`] slot for trace execution.
    ///
    /// # Guarantees
    ///
    /// Records the launch's settled vector width and logical element count for subsequent
    /// vectorization capping and block validation.
    pub fn from_sink_launch(launch: L, product: FuseArg) -> Self {
        Self {
            runner: SinkTraceRunner::new(launch, product),
            prepared: None,
        }
    }

    /// Returns the producer's settled output vector width, in elements.
    ///
    /// # Guarantees
    ///
    /// Remains inspectable both before and after [`launch_into_trace`](Self::launch_into_trace).
    pub fn width_count(&self) -> usize {
        self.runner.width_count
    }

    /// Returns the producer's logical output element count.
    ///
    /// # Guarantees
    ///
    /// Remains inspectable both before and after [`launch_into_trace`](Self::launch_into_trace).
    pub fn element_count(&self) -> usize {
        self.runner.element_count
    }

    /// Launches this sink through [`FuseTraceLauncher`] on `trace`.
    ///
    /// # Assumptions
    ///
    /// - `client` belongs to `device` and owns the handles in `context`.
    ///
    /// # Guarantees
    ///
    /// Leaves the held launch unconsumed and dispatches no kernel if block validation fails.
    ///
    /// # Errors
    ///
    /// Returns [`TraceError::RunnerError`] wrapping [`ComposedSinkError`] when validation fails
    /// or the sink was already consumed, or another [`TraceError`] variant from trace planning.
    pub fn launch_into_trace(
        &self,
        trace: &FuseTrace,
        client: &Client,
        device: &Device,
        context: &mut Context<CubeFusionHandle>,
    ) -> Result<TuneOutput, TraceError<ComposedSinkError>> {
        FuseTraceLauncher::new(trace, self).launch(client, device, context)
    }
}

impl ComposedSink<PreparedSink> {
    /// Returns the default [`SinkContract`] required by [`TraceSink`].
    ///
    /// # Guarantees
    ///
    /// Sets `single_write_per_cell = true` and `allow_plane_group_region = true`, leaving all
    /// extra barrier, uniformity, and unit-bound constraints disabled.
    pub fn trace_contract() -> SinkContract {
        SinkContract {
            single_write_per_cell: true,
            allow_plane_group_region: true,
            ..SinkContract::default()
        }
    }

    /// Validates `prepared` against `hw` and `contract`, binding `operands` into a
    /// [`ComposedSink`].
    ///
    /// # Guarantees
    ///
    /// Preserves the validated [`SinkOutputShape`] and [`SinkContract`] on the returned sink,
    /// inspectable before and after launch.
    ///
    /// # Errors
    ///
    /// Returns [`ComposedSinkError::Declined`] when [`PreparedSink::from_prepared`] declines.
    pub fn from_prepared(
        hw: &Hardware,
        prepared: &PreparedLaunch,
        contract: SinkContract,
        operands: SinkOperands,
        product: FuseArg,
    ) -> Result<Self, ComposedSinkError> {
        let sink = PreparedSink::from_prepared(hw, prepared, contract, operands)
            .map_err(ComposedSinkError::Declined)?;
        Ok(Self::from_prepared_sink(sink, product))
    }

    /// Validates `contract` against `candidate`'s preparation of `stage` and builds a
    /// [`ComposedSink`] from `binding`.
    ///
    /// # Assumptions
    ///
    /// - `binding.contract == contract`.
    ///
    /// # Guarantees
    ///
    /// Preserves the validated [`SinkOutputShape`] and [`SinkContract`] on the returned sink,
    /// inspectable before and after launch.
    ///
    /// # Errors
    ///
    /// Returns [`ComposedSinkError::Declined`] with [`Decline::Broken`] when `binding.contract`
    /// differs from `contract`, or when [`Candidate::prepare_sink`] declines.
    pub fn from_stage_candidate(
        candidate: &Candidate,
        stage: &StagePlan,
        contract: SinkContract,
        binding: SinkBinding,
        product: FuseArg,
    ) -> Result<Self, ComposedSinkError> {
        if binding.contract != contract {
            return Err(ComposedSinkError::Declined(Decline::Broken {
                condition: "sink binding contract must match the requested contract",
                cause: None,
            }));
        }
        let sink = candidate
            .prepare_sink(stage, contract, binding)
            .map_err(ComposedSinkError::Declined)?;
        Ok(Self::from_prepared_sink(sink, product))
    }

    /// Wraps a pre-validated [`PreparedSink`] and output [`FuseArg`] slot.
    ///
    /// # Guarantees
    ///
    /// Preserves `sink.output_shape()` and `sink.contract()` on the returned facade both before
    /// and after launch.
    pub fn from_prepared_sink(sink: PreparedSink, product: FuseArg) -> Self {
        let prepared = (sink.output_shape(), sink.contract());
        Self {
            runner: SinkTraceRunner::new(sink, product),
            prepared: Some(prepared),
        }
    }

    /// Returns the stored [`SinkOutputShape`] when constructed from a [`PreparedSink`].
    ///
    /// # Guarantees
    ///
    /// Returns `Some` before and after launch whenever constructed via
    /// [`from_prepared`](Self::from_prepared),
    /// [`from_stage_candidate`](Self::from_stage_candidate), or
    /// [`from_prepared_sink`](Self::from_prepared_sink).
    pub fn output_shape(&self) -> Option<&SinkOutputShape> {
        self.prepared.as_ref().map(|(shape, _)| shape)
    }

    /// Returns the stored [`SinkContract`] when constructed from a [`PreparedSink`].
    ///
    /// # Guarantees
    ///
    /// Returns `Some` before and after launch whenever constructed via
    /// [`from_prepared`](Self::from_prepared),
    /// [`from_stage_candidate`](Self::from_stage_candidate), or
    /// [`from_prepared_sink`](Self::from_prepared_sink).
    pub fn contract(&self) -> Option<SinkContract> {
        self.prepared.as_ref().map(|(_, contract)| *contract)
    }

    /// Verifies that every peer sink agrees on output shape, static grid, cube order, and
    /// [`SinkContract`].
    ///
    /// # Guarantees
    ///
    /// Leaves every peer unconsumed and dispatches no kernel.
    ///
    /// # Errors
    ///
    /// Returns [`ComposedSinkError::RanTwice`] if any peer has already been consumed or is
    /// mutably borrowed, and [`ComposedSinkError::Declined`] if
    /// [`PreparedSink::validate_peer_agreement`] rejects the peers.
    pub fn validate_peer_agreement(peers: &[&Self]) -> Result<(), ComposedSinkError> {
        SinkTraceRunner::validate_peer_agreement(peers)
    }
}

impl<L> Vectorization for ComposedSink<L> {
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
        self.runner.vectorize(
            vectorizations,
            inputs,
            outputs,
            reshaped,
            swapped,
            vector_sizes,
            max,
            axis,
        )
    }
}

impl<L: SinkLaunch> TraceRunner for ComposedSink<L> {
    type Error = ComposedSinkError;

    fn run<'a>(
        &'a self,
        _client: &'a Client,
        inputs: GlobalArgsLaunch,
        outputs: GlobalArgsLaunch,
        configs: &'a [FuseBlockConfig],
    ) -> Result<(), ComposedSinkError> {
        self.runner.run(inputs, outputs, configs)
    }
}

/// Validates and dispatches a single-use [`SinkLaunch`] through [`TraceRunner`] and
/// [`Vectorization`].
struct SinkTraceRunner<L> {
    launch: RefCell<Option<L>>,
    product: FuseArg,
    width_count: usize,
    element_count: usize,
    /// Scratch Usage: populated and emptied in place within [`Self::vectorize`] to retain
    /// vector-size filter capacity across calls.
    fitting_sizes: RefCell<Vec<VectorSize>>,
}

impl<L> SinkTraceRunner<L> {
    #[allow(clippy::too_many_arguments)]
    fn vectorize<'a>(
        &self,
        vectorizations: &mut BTreeMap<TensorId, Vect>,
        inputs: impl Iterator<Item = VectorizationHandle<'a>>,
        outputs: impl Iterator<Item = &'a TensorIr>,
        reshaped: impl Iterator<Item = (&'a TensorIr, &'a TensorIr, bool)>,
        swapped: impl Iterator<Item = (&'a TensorIr, &'a TensorIr, bool, &'a (usize, usize))>,
        vector_sizes: &[VectorSize],
        max: VectorSize,
        axis: VectorizationAxis,
    ) {
        let mut fitting = self.fitting_sizes.borrow_mut();
        fitting.clear();
        fitting.extend_from_slice(vector_sizes);
        fitting.retain(|&size| size <= self.width_count);
        vectorization_default(
            vectorizations,
            inputs,
            outputs,
            reshaped,
            swapped,
            &fitting,
            &Default::default(),
            max.min(self.width_count),
            &axis,
        )
    }
}

impl<L: SinkLaunch> SinkTraceRunner<L> {
    fn new(launch: L, product: FuseArg) -> Self {
        let width_count = launch.width();
        let element_count = launch.elements();
        Self {
            launch: RefCell::new(Some(launch)),
            product,
            width_count,
            element_count,
            fitting_sizes: RefCell::new(Vec::new()),
        }
    }

    fn run(
        &self,
        inputs: GlobalArgsLaunch,
        outputs: GlobalArgsLaunch,
        configs: &[FuseBlockConfig],
    ) -> Result<(), ComposedSinkError> {
        let Ok(mut slot) = self.launch.try_borrow_mut() else {
            return Err(ComposedSinkError::RanTwice);
        };
        if slot.is_none() {
            return Err(ComposedSinkError::RanTwice);
        }
        let [config] = configs else {
            return Err(ComposedSinkError::NotOneBlock {
                block_count: configs.len(),
            });
        };
        if config.width != self.width_count {
            return Err(ComposedSinkError::BlockWidth {
                block_width_count: config.width,
                store_width_count: self.width_count,
            });
        }
        let covered = reference_element_count(&inputs, &outputs, config);
        if covered != self.element_count {
            return Err(ComposedSinkError::BlockCoverage {
                block_element_count: covered,
                store_element_count: self.element_count,
            });
        }
        let Some(launch) = slot.take() else {
            return Err(ComposedSinkError::RanTwice);
        };
        drop(slot);
        let (product, config) = (self.product.clone(), config.clone());
        launch.launch::<TraceSink>(|sink| {
            TraceSinkArgLaunch::of(inputs, outputs, sink, product, config)
        });
        Ok(())
    }
}

impl SinkTraceRunner<PreparedSink> {
    fn validate_peer_agreement(
        peers: &[&ComposedSink<PreparedSink>],
    ) -> Result<(), ComposedSinkError> {
        let mut guards = Vec::with_capacity(peers.len());
        for peer in peers {
            let Ok(guard) = peer.runner.launch.try_borrow() else {
                return Err(ComposedSinkError::RanTwice);
            };
            let Ok(sink) = Ref::filter_map(guard, Option::as_ref) else {
                return Err(ComposedSinkError::RanTwice);
            };
            guards.push(sink);
        }
        let refs: Vec<&PreparedSink> = guards.iter().map(|sink| &**sink).collect();
        PreparedSink::validate_peer_agreement(&refs).map_err(ComposedSinkError::Declined)
    }
}

fn reference_element_count(
    inputs: &GlobalArgsLaunch,
    outputs: &GlobalArgsLaunch,
    config: &FuseBlockConfig,
) -> usize {
    let args = match &config.ref_layout {
        RefLayout::Concrete(FuseArg::Output(..))
        | RefLayout::Virtual(VirtualLayout::Shape(FuseArg::Output(..)))
        | RefLayout::Virtual(VirtualLayout::SwapDims(FuseArg::Output(..), _)) => outputs,
        _ => inputs,
    };
    let shape = args.shape_ref(&config.ref_layout, config.rank);
    shape.iter().product()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::codegen::ir::{FuseType, LayoutInfo};
    use burn_ir::{HandleContainer, TensorStatus};
    use burn_std::{DType, Shape};
    use core::cell::Cell;
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::tile::launch::{DestinationLaunch, Unbound};
    use cubecl::tile::{Dimension, Geometry, Launcher, Monoid, Space};
    use cubek::compose::problem::{MapOp, ProblemComposition};
    use cubek::compose::{CostModelCoefficients, ExecutionPlan, KernelOperandsLaunch};
    use cubek::std::operand::OperandBindingSpec;
    use hashbrown::HashMap;
    use std::rc::Rc;

    const F32: ElemType = ElemType::Float(FloatKind::F32);
    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const R: Dimension = Dimension(0);
    const C: Dimension = Dimension(1);

    struct FakeSinkLaunch {
        width_count: usize,
        element_count: usize,
        dispatched_count: Rc<Cell<usize>>,
    }

    impl SinkLaunch for FakeSinkLaunch {
        fn width(&self) -> usize {
            self.width_count
        }

        fn elements(&self) -> usize {
            self.element_count
        }

        fn launch<O: DestinationLaunch>(self, _sink: impl FnOnce(Unbound) -> O::Operand) {
            self.dispatched_count.set(self.dispatched_count.get() + 1);
        }
    }

    fn product_arg() -> FuseArg {
        FuseArg::Output(0, FuseType::F32, LayoutInfo::IsRef)
    }

    fn block_config(width: VectorSize) -> FuseBlockConfig {
        FuseBlockConfig {
            rank: 2,
            ref_layout: RefLayout::Virtual(VirtualLayout::Reshaped { reshape_pos: 0 }),
            ops: Vec::new(),
            concat_args_offset: 0,
            width,
            vector_axis: 1,
        }
    }

    fn args_with_shape(rows: usize, cols: usize) -> GlobalArgsLaunch {
        let mut args = GlobalArgsLaunch::default();
        args.reshapes.values.extend([rows, cols]);
        args
    }

    fn coefficients() -> CostModelCoefficients {
        CostModelCoefficients {
            unit_single_stage_overlap_ratio: 0.25,
            unit_multi_stage_overlap_ratio: 0.75,
            unit_decoded_overlap_ratio: 0.25,
            engine_overlap_ratio: 1.0,
        }
    }

    fn empty_context() -> Context<CubeFusionHandle> {
        Context {
            tensors: HashMap::new(),
            handles: HandleContainer::default(),
            scalars: HashMap::new(),
            shapes_relative2global: HashMap::new(),
            ranges: Vec::new(),
        }
    }

    fn cast_prepared_sink(
        client: &Client,
        hw: &Hardware,
        rows: usize,
        cols: usize,
        contract: SinkContract,
    ) -> ComposedSink<PreparedSink> {
        let mut comp = ProblemComposition::new(Space::new(&[(R, rows), (C, cols)]));
        let input = comp.input(&[R, C]);
        let output = comp.map(MapOp::Cast, &[input]);
        comp.output(output);
        let stage = ExecutionPlan::plan(
            hw,
            comp,
            &[
                OperandBindingSpec::plain(input, F32),
                OperandBindingSpec::plain(output, F16),
            ],
        )
        .expect("cast stage plans")
        .stages()[0]
            .clone();
        let prepared = Candidate::list(hw, &stage, coefficients())
            .into_iter()
            .filter_map(|candidate| candidate.prepare(&stage).ok())
            .find(PreparedLaunch::supports_sink)
            .expect("cast stage yields a sink-supporting prepared launch");
        let launcher = Launcher::new(
            client,
            prepared.blueprint().partitioning().clone(),
            prepared.concrete_space(),
            cubecl::tile::launch::Grid::Stated {
                cube_count: prepared.grid().launch.cube_count.clone(),
                cube_dim: prepared.grid().launch.cube_dim,
            },
        )
        .expect("launcher builds");
        let geom = Geometry::row_major(&[rows, cols]);
        let unbound = launcher
            .unbound(&geom)
            .dimensions(&[R, C])
            .vectorize(prepared.width())
            .build_spec()
            .expect("unbound builds");
        let operands = SinkOperands {
            client: client.clone(),
            partitioning: launcher.partitioning_arg(),
            operands: KernelOperandsLaunch::empty(),
            unbound,
            hypercube: None,
            elements: [F32, F32, F32, F16],
        };
        ComposedSink::from_prepared(hw, &prepared, contract, operands, product_arg())
            .expect("sink-supporting cast stage validates against contract")
    }

    #[test]
    fn trace_contract_requires_single_write_per_cell() {
        let contract = ComposedSink::trace_contract();
        assert!(contract.single_write_per_cell);
        assert!(contract.allow_plane_group_region);
        assert!(!contract.requires_uniform_control_flow);
        assert!(!contract.requires_whole_planes);
        assert!(!contract.require_region_handoff);
        assert_eq!(contract.extra_shared_memory_bytes, 0);
        assert_eq!(contract.max_total_unit_count, None);
        assert_eq!(contract.required_cube_order, None);
    }

    #[test]
    fn run_validates_errors_before_consuming_launch() {
        let client = cubecl::test_device().client();
        let dispatched = Rc::new(Cell::new(0));
        let sink = ComposedSink::from_sink_launch(
            FakeSinkLaunch {
                width_count: 4,
                element_count: 16,
                dispatched_count: Rc::clone(&dispatched),
            },
            product_arg(),
        );
        assert_eq!(sink.width_count(), 4);
        assert_eq!(sink.element_count(), 16);

        let not_one_zero = sink.run(
            &client,
            args_with_shape(4, 4),
            GlobalArgsLaunch::default(),
            &[],
        );
        assert!(matches!(
            not_one_zero,
            Err(ComposedSinkError::NotOneBlock { block_count: 0 })
        ));
        assert_eq!(dispatched.get(), 0);

        let not_one_two = sink.run(
            &client,
            args_with_shape(4, 4),
            GlobalArgsLaunch::default(),
            &[block_config(4), block_config(4)],
        );
        assert!(matches!(
            not_one_two,
            Err(ComposedSinkError::NotOneBlock { block_count: 2 })
        ));
        assert_eq!(dispatched.get(), 0);

        let bad_width = sink.run(
            &client,
            args_with_shape(4, 4),
            GlobalArgsLaunch::default(),
            &[block_config(2)],
        );
        assert!(matches!(
            bad_width,
            Err(ComposedSinkError::BlockWidth {
                block_width_count: 2,
                store_width_count: 4,
            })
        ));
        assert_eq!(dispatched.get(), 0);

        let bad_coverage = sink.run(
            &client,
            args_with_shape(2, 4),
            GlobalArgsLaunch::default(),
            &[block_config(4)],
        );
        assert!(matches!(
            bad_coverage,
            Err(ComposedSinkError::BlockCoverage {
                block_element_count: 8,
                store_element_count: 16,
            })
        ));
        assert_eq!(dispatched.get(), 0);

        sink.run(
            &client,
            args_with_shape(4, 4),
            GlobalArgsLaunch::default(),
            &[block_config(4)],
        )
        .expect("valid block succeeds after prior validation failures");
        assert_eq!(dispatched.get(), 1);

        let second = sink.run(
            &client,
            args_with_shape(4, 4),
            GlobalArgsLaunch::default(),
            &[block_config(4)],
        );
        assert!(matches!(second, Err(ComposedSinkError::RanTwice)));
        assert_eq!(dispatched.get(), 1);
    }

    #[test]
    fn vectorization_caps_widths_and_reuses_scratch() {
        let sink = ComposedSink::from_sink_launch(
            FakeSinkLaunch {
                width_count: 4,
                element_count: 64,
                dispatched_count: Rc::new(Cell::new(0)),
            },
            product_arg(),
        );
        let context = empty_context();
        let out_id = TensorId::new(1);
        let out_ir = TensorIr {
            id: out_id,
            shape: Shape::from([4, 16]),
            status: TensorStatus::ReadWrite,
            dtype: DType::F32,
        };
        let sizes: [VectorSize; 4] = [8, 4, 2, 1];

        let mut first_vects = BTreeMap::new();
        sink.vectorization(
            &context,
            &mut first_vects,
            core::iter::empty(),
            core::iter::once(&out_ir),
            core::iter::empty(),
            core::iter::empty(),
            &sizes,
            8,
            VectorizationAxis::default(),
        );
        assert!(matches!(first_vects.get(&out_id), Some(Vect::Aligned(4))));
        let (first_ptr, first_cap) = {
            let scratch = sink.runner.fitting_sizes.borrow();
            assert_eq!(scratch.as_slice(), &[4, 2, 1]);
            (scratch.as_ptr(), scratch.capacity())
        };

        let mut second_vects = BTreeMap::new();
        sink.vectorization(
            &context,
            &mut second_vects,
            core::iter::empty(),
            core::iter::once(&out_ir),
            core::iter::empty(),
            core::iter::empty(),
            &sizes,
            8,
            VectorizationAxis::default(),
        );
        assert!(matches!(second_vects.get(&out_id), Some(Vect::Aligned(4))));
        let scratch = sink.runner.fitting_sizes.borrow();
        assert_eq!(scratch.as_slice(), &[4, 2, 1]);
        assert_eq!(scratch.as_ptr(), first_ptr);
        assert_eq!(scratch.capacity(), first_cap);
    }

    #[test]
    fn from_prepared_declines_non_sink_launch() {
        let client = cubecl::test_device().client();
        let hw = Hardware::from_client(&client);
        let mut comp = ProblemComposition::new(Space::new(&[(R, 64), (C, 1024)]));
        let input = comp.input(&[R, C]);
        let output = comp.reduce(input, Monoid::Sum, &[C]);
        comp.output(output).dynamic(&[R, C]);
        let stage = ExecutionPlan::plan(
            &hw,
            comp,
            &[
                OperandBindingSpec::plain(input, F32),
                OperandBindingSpec::plain(output, F32),
            ],
        )
        .expect("reduction stage plans")
        .stages()[0]
            .clone();
        let prepared = Candidate::list(&hw, &stage, coefficients())
            .into_iter()
            .filter_map(|candidate| candidate.prepare(&stage).ok())
            .find(|prepared| !prepared.supports_sink())
            .expect("reduction stage yields a non-sink prepared launch");
        let launcher = Launcher::new(
            &client,
            prepared.blueprint().partitioning().clone(),
            prepared.concrete_space(),
            cubecl::tile::launch::Grid::Stated {
                cube_count: prepared.grid().launch.cube_count.clone(),
                cube_dim: prepared.grid().launch.cube_dim,
            },
        )
        .expect("launcher builds");
        let geom = Geometry::row_major(&[64]);
        let unbound = launcher
            .unbound(&geom)
            .dimensions(&[R])
            .vectorize(prepared.width())
            .build_spec()
            .expect("unbound builds");
        let operands = SinkOperands {
            client,
            partitioning: launcher.partitioning_arg(),
            operands: KernelOperandsLaunch::empty(),
            unbound,
            hypercube: None,
            elements: [F32; 4],
        };

        let result = ComposedSink::from_prepared(
            &hw,
            &prepared,
            ComposedSink::trace_contract(),
            operands,
            product_arg(),
        );
        match result {
            Err(ComposedSinkError::Declined(decline)) => assert!(!decline.is_broken()),
            Err(other) => panic!("expected Declined, got {other:?}"),
            Ok(_) => panic!("non-sink launch must decline ComposedSink::from_prepared"),
        }
    }

    #[test]
    fn validate_peer_agreement_accepts_match_and_rejects_mismatch_or_consumed() {
        let client = cubecl::test_device().client();
        let hw = Hardware::from_client(&client);
        let contract = ComposedSink::trace_contract();
        let peer_a = cast_prepared_sink(&client, &hw, 64, 64, contract);
        let peer_b = cast_prepared_sink(&client, &hw, 64, 64, contract);
        assert!(peer_a.output_shape().is_some());
        assert_eq!(peer_a.contract(), Some(contract));

        ComposedSink::validate_peer_agreement(&[&peer_a, &peer_b]).expect("identical peers agree");

        let different_contract = SinkContract {
            extra_shared_memory_bytes: 64,
            ..contract
        };
        let peer_diff = cast_prepared_sink(&client, &hw, 64, 64, different_contract);
        let mismatch = ComposedSink::validate_peer_agreement(&[&peer_a, &peer_diff]);
        assert!(matches!(
            mismatch,
            Err(ComposedSinkError::Declined(decline)) if decline.is_broken()
        ));

        let _ = peer_a.runner.launch.borrow_mut().take();
        let consumed = ComposedSink::validate_peer_agreement(&[&peer_a, &peer_b]);
        assert!(matches!(consumed, Err(ComposedSinkError::RanTwice)));
        assert!(peer_a.output_shape().is_some());
        assert_eq!(peer_a.contract(), Some(contract));
    }

    fn cast_stage_candidate_and_binding(
        client: &Client,
        hw: &Hardware,
        rows: usize,
        cols: usize,
        binding_contract: SinkContract,
    ) -> (StagePlan, Candidate, SinkBinding) {
        let mut comp = ProblemComposition::new(Space::new(&[(R, rows), (C, cols)]));
        let input = comp.input(&[R, C]);
        let output = comp.map(MapOp::Cast, &[input]);
        comp.output(output);
        let stage = ExecutionPlan::plan(
            hw,
            comp,
            &[
                OperandBindingSpec::plain(input, F32),
                OperandBindingSpec::plain(output, F16),
            ],
        )
        .expect("cast stage plans")
        .stages()[0]
            .clone();
        let (candidate, prepared) = Candidate::list(hw, &stage, coefficients())
            .into_iter()
            .find_map(|candidate| {
                let prepared = candidate.prepare(&stage).ok()?;
                prepared.supports_sink().then_some((candidate, prepared))
            })
            .expect("cast stage yields a sink-supporting candidate");
        let launcher = Launcher::new(
            client,
            prepared.blueprint().partitioning().clone(),
            prepared.concrete_space(),
            cubecl::tile::launch::Grid::Stated {
                cube_count: prepared.grid().launch.cube_count.clone(),
                cube_dim: prepared.grid().launch.cube_dim,
            },
        )
        .expect("launcher builds");
        let geom = Geometry::row_major(&[rows, cols]);
        let unbound = launcher
            .unbound(&geom)
            .dimensions(&[R, C])
            .vectorize(prepared.width())
            .build_spec()
            .expect("unbound builds");
        let binding = SinkBinding {
            scope: prepared.blueprint().scope(),
            client: client.clone(),
            partitioning: launcher.partitioning_arg(),
            operands: KernelOperandsLaunch::empty(),
            unbound,
            hypercube: None,
            elements: [F32, F32, F32, F16],
            output_shape: prepared.output_shape(),
            contract: binding_contract,
            blueprint: prepared.blueprint().clone(),
            grid: prepared.grid().clone(),
            supports_sink: prepared.supports_sink(),
            supports_region_handoff: prepared.supports_region_handoff(),
        };
        (stage, candidate, binding)
    }

    #[test]
    fn from_stage_candidate_declines_mismatched_contract() {
        let client = cubecl::test_device().client();
        let hw = Hardware::from_client(&client);
        let requested = ComposedSink::trace_contract();
        let mismatched = SinkContract {
            extra_shared_memory_bytes: 64,
            ..requested
        };
        let (stage, candidate, binding) =
            cast_stage_candidate_and_binding(&client, &hw, 64, 64, mismatched);

        let result = ComposedSink::from_stage_candidate(
            &candidate,
            &stage,
            requested,
            binding,
            product_arg(),
        );
        assert!(matches!(
            result,
            Err(ComposedSinkError::Declined(decline)) if decline.is_broken()
        ));
    }

    #[test]
    fn from_stage_candidate_prepares_matching_binding() {
        let client = cubecl::test_device().client();
        let hw = Hardware::from_client(&client);
        let contract = ComposedSink::trace_contract();
        let (stage, candidate, binding) =
            cast_stage_candidate_and_binding(&client, &hw, 64, 64, contract);

        let sink = ComposedSink::from_stage_candidate(
            &candidate,
            &stage,
            contract,
            binding,
            product_arg(),
        )
        .expect("matching stage candidate binding validates");
        assert!(sink.output_shape().is_some());
        assert_eq!(sink.contract(), Some(contract));
    }

    #[test]
    fn vectorization_falls_back_to_scalar_when_no_vector_size_fits() {
        let sink = ComposedSink::from_sink_launch(
            FakeSinkLaunch {
                width_count: 4,
                element_count: 64,
                dispatched_count: Rc::new(Cell::new(0)),
            },
            product_arg(),
        );
        let context = empty_context();
        let out_id = TensorId::new(1);
        let out_ir = TensorIr {
            id: out_id,
            shape: Shape::from([4, 16]),
            status: TensorStatus::ReadWrite,
            dtype: DType::F32,
        };
        let oversized: [VectorSize; 1] = [8];
        let mut vects = BTreeMap::new();

        sink.vectorization(
            &context,
            &mut vects,
            core::iter::empty(),
            core::iter::once(&out_ir),
            core::iter::empty(),
            core::iter::empty(),
            &oversized,
            8,
            VectorizationAxis::default(),
        );
        assert!(matches!(vects.get(&out_id), Some(Vect::Aligned(1))));
        assert!(sink.runner.fitting_sizes.borrow().is_empty());
    }
}
