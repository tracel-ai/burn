use super::blocks::BlocksOptimizer;
use crate::{
    NumOperations, OperationFuser,
    search::{
        Block, BlockKind, BlockOptimization, OperationNode, RegistrationResult,
        any_builder_starts_on,
        graph::{Dag, GraphNode, is_valid_execution_order},
        merging::{MergeBlocksResult, merge_blocks},
        optimization::blocks::BlocksOptimizerResult,
    },
    stream::store::ExecutionStrategy,
};
use burn_ir::{OperationIr, TensorId, TensorStatus};
use burn_std::config::{config, fusion::FusionLogLevel, log_fusion};
use std::collections::HashSet;
use std::sync::Arc;

/// Optimize a stream of [operations](OperationIr) using a list of [builders](OptimizationBuilder).
pub struct StreamOptimizer<O> {
    builders: Vec<Box<dyn OperationFuser<O>>>,
    blocks: Vec<Block<O>>,
    length: usize,
    stopped: bool,
    max_blocks: Option<usize>,
}

impl<O: NumOperations> StreamOptimizer<O> {
    /// Create a new stream optimizer.
    pub fn new(builders: Vec<Box<dyn OperationFuser<O>>>) -> Self {
        // Too high and it may break the fusion cache always retriggering explorations. It also
        // bounds the per-op cost of the dependency analysis: every registration that touches
        // several blocks rebuilds the block DAG and its transitive reachability, which scale
        // quadratically (and worse) with the number of blocks.
        let max_blocks = Some(config().fusion().beam_search.max_blocks);
        Self {
            builders,
            blocks: Vec::new(),
            length: 0,
            stopped: false,
            max_blocks,
        }
    }

    /// Register a new [operation](OperationIr) in the optimizer.
    ///
    /// You can use the function [Self::still_optimizing] to know if the operations are actually
    /// being registered.
    pub fn register(&mut self, operation: &OperationIr) {
        if self.stopped {
            let length = self.length;
            log_fusion(FusionLogLevel::Full, || {
                format!(
                    "[stream] {} dropped (optimizer stopped at op {length})",
                    operation.name()
                )
            });
            return;
        }

        if self.is_external_drop(operation) {
            self.register_external_drop(operation);
            self.length += 1;
            return;
        }

        if self.blocks.is_empty() {
            self.on_new_block(operation);
            self.length += 1;
            return;
        }

        let skip_closed = self.should_skip_closed_blocks(operation);

        match self.merge_blocks(operation, false, skip_closed) {
            MergeBlockStep::Full | MergeBlockStep::NoNeed if skip_closed => {
                if !self.join_open_block(operation) {
                    self.on_dependent_op(operation);
                    if self.stopped {
                        return;
                    }
                }
                self.length += 1;
                return;
            }
            MergeBlockStep::Full | MergeBlockStep::NoNeed => {}
            MergeBlockStep::Fail | MergeBlockStep::Partial => {
                // The operation ties together blocks that couldn't be merged into one. Instead of
                // giving up on the segment, give the operation its own block that *depends* on the
                // blocks it reads from — the block set becomes a dependency DAG.
                self.on_dependent_op(operation);
                if self.stopped {
                    return;
                }
                self.length += 1;
                return;
            }
        }

        if let Some(max_blocks) = self.max_blocks {
            if self.register_max_block(operation, max_blocks) {
                self.length += 1;
            } else {
                let length = self.length;
                log_fusion(FusionLogLevel::Medium, || {
                    format!(
                        "[stream] stopped (max_blocks={max_blocks} reached) at op {length} ({})",
                        operation.name()
                    )
                });
                self.stopped = true;
            }
            return;
        }

        let added_count = self.register_inner(operation, false);
        if added_count == 0 {
            self.on_new_block(operation);
        } else {
            self.log_accepted(operation, added_count);
        }

        self.length += 1;
    }

    /// Optimize the current stream on the given [operations](OperationIr).
    ///
    /// # Notes
    ///
    /// The operations provided are the same as the ones used in the [register](Self::register)
    /// method, this simply remove the need for the current type to also keep track of the list of
    /// operations.
    pub fn optimize(&self, operations: &[OperationIr]) -> BlockOptimization<O> {
        let result = BlocksOptimizer::new(self.blocks.clone()).optimize(&self.builders);

        let out = match result {
            BlocksOptimizerResult::Full(block_optimization) => block_optimization,
            BlocksOptimizerResult::WithHoles {
                mut strategies,
                mut ordering,
                mut holes,
            } => {
                loop {
                    let mut search = self.new_empty_search();

                    let mut operations_holes = Vec::with_capacity(holes.len());

                    for index in holes.iter() {
                        let op = &operations[*index];
                        operations_holes.push(op.clone());
                        search.register(op);
                    }

                    let mut optimization_of_holes = search.optimize(&operations_holes);

                    optimization_of_holes.map_ordering(&holes);

                    // Append the re-optimized holes as their own chunk; `repair_order` (below) puts
                    // every chunk into a hazard-respecting execution order, so the placement here
                    // doesn't need to be correct — only complete.
                    let consumed = optimization_of_holes.ordering.len();
                    strategies.push(Box::new(optimization_of_holes.strategy));
                    ordering.append(&mut optimization_of_holes.ordering);
                    holes.drain(0..consumed);

                    if holes.is_empty() {
                        break;
                    }
                }

                BlockOptimization::new(ExecutionStrategy::Composed(strategies), ordering)
            }
        };

        repair_order(out, operations)
    }

    /// Reset the state of the optimizer.
    pub fn reset(&mut self) {
        self.builders.iter_mut().for_each(|b| b.reset());
        self.length = 0;
        self.blocks.clear();
        self.stopped = false;
    }

    /// Returns if some optimizations are still possible within the stream.
    pub fn still_optimizing(&self) -> bool {
        if self.stopped {
            return false;
        }
        let mut has_compute_block = false;
        for block in self.blocks.iter() {
            if block.kind() != BlockKind::Compute {
                continue;
            }
            has_compute_block = true;
            if block.still_optimizing() {
                return true;
            }
        }
        !has_compute_block
    }
}

impl<O: NumOperations> StreamOptimizer<O> {
    fn is_external_drop(&self, operation: &OperationIr) -> bool {
        if !matches!(operation, OperationIr::Drop(_)) {
            return false;
        }
        let nodes = operation.nodes();
        !self.blocks.iter().any(|b| b.contains_tensors(&nodes))
    }

    /// The number of blocks competing for fusion slots. A closed block no longer does.
    fn open_block_count(&self) -> usize {
        self.blocks.iter().filter(|b| is_open(b)).count()
    }

    /// Whether the operation should stay out of the closed blocks it shares tensors with.
    ///
    /// A closed block can't fuse anything more. Taking in an operation that could still fuse
    /// strands it there, away from the open blocks it might have fused with. Operations nothing
    /// would fuse can still settle in a closed block, and when no block is open there is nothing
    /// to be kept away from.
    fn should_skip_closed_blocks(&self, operation: &OperationIr) -> bool {
        if matches!(operation, OperationIr::Drop(_)) {
            return false;
        }
        let nodes = operation.nodes();
        let touches_closed = self.blocks.iter().any(|b| {
            b.kind() == BlockKind::Compute && !b.still_optimizing() && b.contains_tensors(&nodes)
        });

        touches_closed
            && self.blocks.iter().any(is_open)
            && any_builder_starts_on(&self.builders, operation)
    }

    /// Register the operation in the open block it shares tensors with, if there is one.
    ///
    /// The operation may also read from closed blocks, which can make the open block depend on a
    /// block that already depends on it. The operation is left out when that happens.
    fn join_open_block(&mut self, operation: &OperationIr) -> bool {
        let nodes = operation.nodes();
        let Some(index) = self
            .blocks
            .iter()
            .position(|b| is_open(b) && b.contains_tensors(&nodes))
        else {
            return false;
        };

        let before = self.blocks[index].clone();
        self.blocks[index].register(operation, self.length, false);

        if !Dag::new(&self.blocks).is_acyclic() {
            self.blocks[index] = before;
            return false;
        }

        self.log_accepted(operation, 1);
        true
    }

    fn register_external_drop(&mut self, operation: &OperationIr) {
        if let Some(block) = self
            .blocks
            .iter_mut()
            .find(|b| b.kind() == BlockKind::StandaloneDrops)
        {
            block.register(operation, self.length, true);
        } else {
            self.push_standalone_drop(operation);
        }
        let length = self.length;
        let num_blocks = self.blocks.len();
        log_fusion(FusionLogLevel::Full, || {
            format!(
                "[stream] op {length} {} → standalone drop block (total: {num_blocks})",
                operation.name()
            )
        });
    }

    fn push_standalone_drop(&mut self, operation: &OperationIr) {
        let mut block = Block::new_standalone_drops();
        block.register(operation, self.length, true);
        self.blocks.push(block);
    }

    fn register_max_block(&mut self, operation: &OperationIr, max_blocks: usize) -> bool {
        if max_blocks == 1 {
            self.register_single_block(operation);
            return true;
        }
        let added_count = self.register_inner(operation, false);

        if added_count > 0 {
            self.log_accepted(operation, added_count);
            return true;
        }

        if added_count == 0 && self.open_block_count() < max_blocks {
            self.on_new_block(operation);
            return true;
        }

        self.merge_blocks(operation, true, false);

        if self.open_block_count() >= max_blocks {
            self.stopped = true;
            return false;
        }

        let added_count = self.register_inner(operation, false);

        if added_count == 0 {
            self.on_new_block(operation);
        } else {
            self.log_accepted(operation, added_count);
        }

        true
    }

    fn register_single_block(&mut self, operation: &OperationIr) {
        // Register in the single compute block with a force, or create one if only drop blocks
        // exist so far.
        if self.register_inner(operation, true) == 0 {
            self.on_new_block(operation);
        }
    }

    fn log_accepted(&self, operation: &OperationIr, added_count: usize) {
        let length = self.length;
        let num_blocks = self.blocks.len();
        log_fusion(FusionLogLevel::Full, || {
            format!(
                "[stream] op {length} {} → accepted in {added_count}/{num_blocks} block(s)",
                operation.name()
            )
        });
    }

    fn register_inner(&mut self, operation: &OperationIr, force: bool) -> usize {
        let mut added_count = 0;
        for block in self.blocks.iter_mut() {
            if block.kind() != BlockKind::Compute {
                continue;
            }
            match block.register(operation, self.length, force) {
                RegistrationResult::Accepted => {
                    added_count += 1;
                }
                RegistrationResult::NotPartOfTheGraph => {}
            }
        }
        added_count
    }

    fn new_empty_search(&self) -> Self {
        Self::new(
            self.builders
                .iter()
                .map(|b| {
                    let mut b = b.clone_dyn();
                    b.reset();
                    b
                })
                .collect(),
        )
    }

    fn merge_blocks(
        &mut self,
        operation: &OperationIr,
        all: bool,
        skip_closed: bool,
    ) -> MergeBlockStep {
        let nodes = operation.nodes();
        let mut block_merges = Vec::new();

        for (i, block) in self.blocks.iter().enumerate() {
            if block.kind() == BlockKind::Compute
                && !(skip_closed && !block.still_optimizing())
                && (all || block.contains_tensors(&nodes))
            {
                block_merges.push(i);
            }
        }

        if block_merges.len() <= 1 {
            return MergeBlockStep::NoNeed;
        }

        // Seed each block with its index, then build the cycle guard over ALL blocks — a block
        // that "sits between" two merge candidates need not itself be a candidate, so the guard
        // must see the full dependency graph, not just the subset being merged.
        for (i, block) in self.blocks.iter_mut().enumerate() {
            block.seed_constituent(i);
        }
        let all_blocks = self.blocks.iter().collect::<Vec<_>>();
        let guard = Dag::new(&all_blocks).reachability();

        let blocks_to_merge = self
            .blocks
            .iter()
            .enumerate()
            .filter_map(|(i, g)| match block_merges.contains(&i) {
                true => Some(g),
                false => None,
            })
            .collect::<Vec<_>>();

        let merged = merge_blocks(&blocks_to_merge, false, &guard);

        let mut clear_blocks = || {
            let mut indices = block_merges.to_vec();
            indices.sort();

            for g in indices.into_iter().rev() {
                self.blocks.remove(g);
            }
        };

        match merged {
            MergeBlocksResult::Full(block) => {
                clear_blocks();
                self.blocks.push(block);
                Block::sort(&mut self.blocks);
                MergeBlockStep::Full
            }
            MergeBlocksResult::Partial {
                mut merged,
                mut failed,
            } => {
                clear_blocks();
                self.blocks.append(&mut merged);
                self.blocks.append(&mut failed);
                Block::sort(&mut self.blocks);
                MergeBlockStep::Partial
            }
            MergeBlocksResult::Fail => MergeBlockStep::Fail,
        }
    }

    fn on_new_block(&mut self, operation: &OperationIr) {
        let mut block = Block::new(&self.builders);
        block.register(operation, self.length, true);
        self.blocks.push(block);

        let length = self.length;
        let num_blocks = self.blocks.len();
        log_fusion(FusionLogLevel::Full, || {
            format!(
                "[stream] op {length} {} → new block (total: {num_blocks})",
                operation.name()
            )
        });
    }

    /// Give the operation its own block that depends on the blocks it reads from.
    ///
    /// The new block owns the operation's outputs and records its upstream inputs as external —
    /// those external inputs form the dependency edges. A freshly created block is a pure sink, so
    /// it cannot create a cycle, except through an in-place output that re-produces an upstream
    /// tensor; that case is caught by the defensive acyclicity check.
    fn on_dependent_op(&mut self, operation: &OperationIr) {
        let is_drop = matches!(operation, OperationIr::Drop(_));
        // Dependent compute blocks count toward the cap; drop-only blocks release handles without
        // competing for compute fusion slots. With no room left for a compute block, try to free a
        // slot by force-merging mergeable compute blocks; if that fails, stop the segment.
        if !is_drop
            && let Some(max_blocks) = self.max_blocks
            && self.open_block_count() >= max_blocks
        {
            self.merge_blocks(operation, true, false);

            if self.open_block_count() >= max_blocks {
                let length = self.length;
                log_fusion(FusionLogLevel::Medium, || {
                    format!(
                        "[stream] stopped (max_blocks={max_blocks} reached on dependency) at op {length} ({})",
                        operation.name()
                    )
                });
                self.stopped = true;
                return;
            }
        }

        let mut block = match is_drop {
            true => Block::new_dependent_drops(),
            false => Block::new(&self.builders),
        };
        block.register(operation, self.length, true);
        self.blocks.push(block);

        if !Dag::new(&self.blocks).is_acyclic() {
            self.blocks.pop();
            let length = self.length;
            log_fusion(FusionLogLevel::Medium, || {
                format!(
                    "[stream] stopped (unresolvable dependency cycle) at op {length} ({})",
                    operation.name()
                )
            });
            self.stopped = true;
            return;
        }

        let length = self.length;
        let num_blocks = self.blocks.len();
        log_fusion(FusionLogLevel::Full, || {
            format!(
                "[stream] op {length} {} → new dependent block (total: {num_blocks})",
                operation.name()
            )
        });
    }
}

/// Whether the block can still fuse more operations.
fn is_open<O: NumOperations>(block: &Block<O>) -> bool {
    block.kind() == BlockKind::Compute && block.still_optimizing()
}

enum MergeBlockStep {
    Full,
    Partial,
    Fail,
    NoNeed,
}

/// Reorder the top-level strategy chunks so the execution order respects tensor handle lifetimes.
///
/// Blocks and re-optimized holes are placed by separate, incremental heuristics that can't see the
/// whole picture (a hole may depend on another hole spliced later). This final pass treats each
/// top-level strategy as an atomic [Chunk] node and orders the chunks topologically (see
/// [GraphNode] for the hazard rules deriving the edges). Ties keep the earliest stream position
/// first, reproducing the historical order when there are no hazards.
///
/// If the chunk graph has a cycle, the chunking can't be linearized as atomic units: unfused and
/// composed chunks are [split](repair_order_split) to break the cycle before giving up on fusion.
fn repair_order<O>(opt: BlockOptimization<O>, operations: &[OperationIr]) -> BlockOptimization<O> {
    let (strategies, ordering) = match opt.strategy {
        ExecutionStrategy::Composed(items) => (items, opt.ordering),
        // A single strategy has nothing to reorder across, but a merge can still leave its ops
        // internally out of stream order — validate, and unfuse in stream order if it's broken.
        single => {
            if ordering_is_valid(&opt.ordering, operations) {
                return BlockOptimization::new(single, opt.ordering);
            }
            return unfused_stream_order(opt.ordering);
        }
    };

    // Split the concatenated ordering back into one chunk per top-level strategy.
    let mut chunks = Vec::with_capacity(strategies.len());
    let mut offset = 0;
    for strategy in &strategies {
        let len = strategy_len(strategy);
        chunks.push(Chunk::new(
            ordering[offset..offset + len].to_vec(),
            operations,
        ));
        offset += len;
    }

    let order = match Dag::new(&chunks).topological_order() {
        Some(order) => order,
        // The chunks can't be linearized as atomic units. Unfused and composed chunks are free
        // to split (their parts execute individually), which may break the cycle while every
        // fused optimization survives intact.
        None => return repair_order_split(strategies, chunks, operations),
    };

    assemble(strategies, &chunks, &order, operations)
}

/// Retry [repair_order] with every [Composed](ExecutionStrategy::Composed) chunk opened into its
/// parts and every [Operations](ExecutionStrategy::Operations) chunk split into single-operation
/// chunks, keeping fused optimizations atomic. Splitting only removes ordering constraints, so
/// this resolves any cycle that doesn't run through a fused optimization.
fn repair_order_split<O>(
    strategies: Vec<Box<ExecutionStrategy<O>>>,
    chunks: Vec<Chunk>,
    operations: &[OperationIr],
) -> BlockOptimization<O> {
    let mut split_strategies = Vec::new();
    let mut split_chunks = Vec::new();
    for (strategy, chunk) in strategies.into_iter().zip(chunks) {
        split_into(
            *strategy,
            &chunk.positions,
            operations,
            &mut split_strategies,
            &mut split_chunks,
        );
    }

    match Dag::new(&split_chunks).topological_order() {
        Some(order) => assemble(split_strategies, &split_chunks, &order, operations),
        // Fused chunks are mutually dependent: the segment isn't executable as built — run
        // everything unfused in stream order, which is always valid.
        None => unfused_stream_order(
            split_chunks
                .into_iter()
                .flat_map(|chunk| chunk.positions)
                .collect(),
        ),
    }
}

/// Push `strategy`, which covers `positions`, as the smallest chunks it can run as: a fused
/// optimization whole, an unfused operation alone, and a composed strategy as its parts.
fn split_into<O>(
    strategy: ExecutionStrategy<O>,
    positions: &[usize],
    operations: &[OperationIr],
    strategies: &mut Vec<Box<ExecutionStrategy<O>>>,
    chunks: &mut Vec<Chunk>,
) {
    match strategy {
        ExecutionStrategy::Operations { .. } => {
            for &position in positions {
                strategies.push(Box::new(ExecutionStrategy::Operations {
                    ordering: Arc::new(vec![position]),
                }));
                chunks.push(Chunk::new(vec![position], operations));
            }
        }
        ExecutionStrategy::Composed(items) => {
            let mut offset = 0;
            for item in items {
                let len = strategy_len(&item);
                split_into(
                    *item,
                    &positions[offset..offset + len],
                    operations,
                    strategies,
                    chunks,
                );
                offset += len;
            }
        }
        fused => {
            strategies.push(Box::new(fused));
            chunks.push(Chunk::new(positions.to_vec(), operations));
        }
    }
}

/// Emit the strategies in the given chunk order, validating the final operation-level ordering.
fn assemble<O>(
    strategies: Vec<Box<ExecutionStrategy<O>>>,
    chunks: &[Chunk],
    order: &[usize],
    operations: &[OperationIr],
) -> BlockOptimization<O> {
    let mut slots: Vec<Option<Box<ExecutionStrategy<O>>>> =
        strategies.into_iter().map(Some).collect();
    let mut new_strategies = Vec::with_capacity(order.len());
    let mut new_ordering = Vec::new();
    for &k in order {
        new_strategies.push(slots[k].take().expect("each chunk taken once"));
        new_ordering.extend_from_slice(&chunks[k].positions);
    }

    // A chunk that is internally miss-ordered can still violate handle lifetimes even after the
    // chunk-level sort. If the result isn't executable, fall back to running every operation
    // unfused in stream order.
    if !ordering_is_valid(&new_ordering, operations) {
        return unfused_stream_order(new_ordering);
    }

    BlockOptimization::new(ExecutionStrategy::Composed(new_strategies), new_ordering)
}

/// Run every operation unfused, in ascending stream order — always a valid execution order.
///
/// This is the last-resort fallback: every fusion in the segment is dropped. Logged so a segment
/// that silently degrades shows up when investigating fusion regressions.
fn unfused_stream_order<O>(mut positions: Vec<usize>) -> BlockOptimization<O> {
    let num_ops = positions.len();
    log_fusion(FusionLogLevel::Medium, || {
        format!("[repair] falling back to unfused stream order ({num_ops} ops)")
    });

    positions.sort_unstable();
    let ordering = Arc::new(positions.clone());
    BlockOptimization::new(ExecutionStrategy::Operations { ordering }, positions)
}

/// Whether the execution order respects tensor handle lifetimes: every operation's inputs must be
/// live when it runs (see [is_valid_execution_order]).
fn ordering_is_valid(ordering: &[usize], operations: &[OperationIr]) -> bool {
    is_valid_execution_order(ordering.iter().map(|&position| OperationNode {
        operation: &operations[position],
        position,
    }))
}

/// Number of stream positions a strategy covers (its share of the concatenated ordering).
fn strategy_len<O>(strategy: &ExecutionStrategy<O>) -> usize {
    match strategy {
        ExecutionStrategy::Optimization { ordering, .. } => ordering.len(),
        ExecutionStrategy::Operations { ordering } => ordering.len(),
        ExecutionStrategy::Composed(items) => items.iter().map(|s| strategy_len(s)).sum(),
    }
}

/// One top-level strategy of a composed optimization, viewed as a single atomic [GraphNode]
/// covering the stream positions of its operations.
struct Chunk {
    positions: Vec<usize>,
    produced: HashSet<TensorId>,
    read: HashSet<TensorId>,
    freed: HashSet<TensorId>,
}

impl Chunk {
    fn new(positions: Vec<usize>, operations: &[OperationIr]) -> Self {
        let mut produced = HashSet::new();
        for &position in &positions {
            for tensor in operations[position].outputs() {
                produced.insert(tensor.id);
            }
        }

        let mut read = HashSet::new();
        let mut freed = HashSet::new();
        for &position in &positions {
            for tensor in operations[position].inputs() {
                // A ReadWrite read frees the tensor even when this chunk also produced it — the
                // write-after-read hazard against readers in *other* chunks still applies
                // (mirrors [Block::register_op]).
                if let TensorStatus::ReadWrite = tensor.status {
                    freed.insert(tensor.id);
                }
                if produced.contains(&tensor.id) {
                    continue;
                }
                read.insert(tensor.id);
            }
        }

        Self {
            positions,
            produced,
            read,
            freed,
        }
    }
}

impl GraphNode for Chunk {
    type Resource = TensorId;

    fn produced(&self) -> impl Iterator<Item = TensorId> {
        self.produced.iter().copied()
    }

    fn read(&self) -> impl Iterator<Item = TensorId> {
        self.read.iter().copied()
    }

    fn freed(&self) -> impl Iterator<Item = TensorId> {
        self.freed.iter().copied()
    }

    fn produces(&self, resource: TensorId) -> bool {
        self.produced.contains(&resource)
    }

    fn reads(&self, resource: TensorId) -> bool {
        self.read.contains(&resource)
    }

    fn position(&self) -> usize {
        self.positions.iter().copied().min().unwrap_or(0)
    }
}

/// Tests for the [repair_order] pass (driven directly with hand-built chunkings) and the
/// [on_dependent_op](StreamOptimizer::on_dependent_op) stop paths.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::search::testing::{add, add_rw};
    use crate::stream::execution::tests::{TestOptimization, TestOptimizationBuilder};

    fn fused_with(
        builder_id: usize,
        ordering: Vec<usize>,
        score: u64,
    ) -> ExecutionStrategy<TestOptimization> {
        ExecutionStrategy::Optimization {
            opt: TestOptimization::new(builder_id, ordering.len()),
            ordering: Arc::new(ordering),
            score,
        }
    }

    fn fused(ordering: Vec<usize>) -> ExecutionStrategy<TestOptimization> {
        fused_with(0, ordering, 0)
    }

    fn unfused(ordering: Vec<usize>) -> ExecutionStrategy<TestOptimization> {
        ExecutionStrategy::Operations {
            ordering: Arc::new(ordering),
        }
    }

    fn composed(
        parts: Vec<ExecutionStrategy<TestOptimization>>,
    ) -> ExecutionStrategy<TestOptimization> {
        ExecutionStrategy::Composed(parts.into_iter().map(Box::new).collect())
    }

    /// A chunk producing AND freeing the same tensor still constrains readers in other chunks:
    /// the free must be a write-after-read edge. With the edge, the chunk-level cycle is
    /// detected and the unfused chunk is split around the fused one, salvaging the fusion;
    /// without it, the invalid order is only caught by the final validation, which unfuses the
    /// whole segment.
    #[test]
    fn splits_unfused_produce_free_chunk_instead_of_unfusing_everything() {
        let ops = vec![
            add(1, 2, 10),     // 0: produces 10 (unfused chunk)
            add(10, 3, 100),   // 1: fused, reads 10
            add(100, 4, 101),  // 2: fused
            add_rw(10, 5, 11), // 3: frees 10 (same unfused chunk as op 0)
        ];
        let opt = BlockOptimization::new(
            composed(vec![fused(vec![1, 2]), unfused(vec![0, 3])]),
            vec![1, 2, 0, 3],
        );

        let repaired = repair_order(opt, &ops);

        // The fused pair survives; the produce/free chunk is split around it.
        assert_eq!(repaired.ordering, vec![0, 1, 2, 3]);
        assert_eq!(
            repaired.strategy,
            composed(vec![unfused(vec![0]), fused(vec![1, 2]), unfused(vec![3])]),
        );
    }

    /// A composed chunk (a re-optimized hole, nested as holes of holes are) caught in a cycle is
    /// opened into its parts, so the fusions on both sides survive instead of the whole segment
    /// running unfused.
    #[test]
    fn opens_a_composed_chunk_caught_in_a_cycle() {
        let ops = vec![
            add(1, 2, 10),  // 0: unfused, inside the composed chunk
            add(10, 3, 20), // 1: fused, reads 10
            add(20, 4, 30), // 2: fused inside the composed chunk, reads 20
            add(30, 5, 31), // 3: fused inside the composed chunk
        ];
        let opt = BlockOptimization::new(
            composed(vec![
                fused(vec![1]),
                composed(vec![composed(vec![unfused(vec![0]), fused(vec![2, 3])])]),
            ]),
            vec![1, 0, 2, 3],
        );

        let repaired = repair_order(opt, &ops);

        assert_eq!(repaired.ordering, vec![0, 1, 2, 3]);
        assert_eq!(
            repaired.strategy,
            composed(vec![unfused(vec![0]), fused(vec![1]), fused(vec![2, 3])]),
        );
    }

    /// A chunk appended after a chunk it feeds (a hole depending on a later-spliced hole) is
    /// moved before its consumer.
    #[test]
    fn reorders_chunks_by_dependency() {
        let ops = vec![
            add(1, 2, 5),   // 0: fused
            add(5, 3, 10),  // 1: fused, produces 10
            add(10, 4, 20), // 2: unfused, reads 10
        ];
        // The consumer chunk was placed first.
        let opt = BlockOptimization::new(
            composed(vec![unfused(vec![2]), fused(vec![0, 1])]),
            vec![2, 0, 1],
        );

        let repaired = repair_order(opt, &ops);

        assert_eq!(repaired.ordering, vec![0, 1, 2]);
        assert_eq!(
            repaired.strategy,
            composed(vec![fused(vec![0, 1]), unfused(vec![2])]),
        );
    }

    /// Two fused chunks that feed each other cannot be linearized as atomic units and cannot be
    /// split — the whole segment falls back to unfused stream order.
    #[test]
    fn falls_back_to_unfused_when_fused_chunks_cycle() {
        let ops = vec![
            add(1, 2, 10),  // 0: chunk A, produces 10
            add(10, 6, 20), // 1: chunk B, reads 10, produces 20
            add(20, 7, 21), // 2: chunk B
            add(20, 5, 11), // 3: chunk A, reads 20
        ];
        let opt = BlockOptimization::new(
            composed(vec![fused(vec![0, 3]), fused(vec![1, 2])]),
            vec![0, 3, 1, 2],
        );

        let repaired = repair_order(opt, &ops);

        assert_eq!(repaired.ordering, vec![0, 1, 2, 3]);
        assert_eq!(repaired.strategy, unfused(vec![0, 1, 2, 3]));
    }

    /// A single (non-composed) strategy whose internal order breaks a tensor lifetime is
    /// replaced by unfused stream order.
    #[test]
    fn single_strategy_with_invalid_order_unfuses() {
        let ops = vec![
            add(1, 2, 10),  // 0: produces 10
            add(10, 3, 11), // 1: reads 10
        ];
        // The consumer is fused before its producer.
        let opt = BlockOptimization::new(fused(vec![1, 0]), vec![1, 0]);

        let repaired = repair_order(opt, &ops);

        assert_eq!(repaired.ordering, vec![0, 1]);
        assert_eq!(repaired.strategy, unfused(vec![0, 1]));
    }

    /// A single strategy with a valid order passes through untouched.
    #[test]
    fn single_strategy_with_valid_order_passes_through() {
        let ops = vec![add(1, 2, 10), add(10, 3, 11)];
        let opt = BlockOptimization::new(fused(vec![0, 1]), vec![0, 1]);

        let repaired = repair_order(opt, &ops);

        assert_eq!(repaired.ordering, vec![0, 1]);
        assert_eq!(repaired.strategy, fused(vec![0, 1]));
    }

    /// Build a [StreamOptimizer] with one [TestOptimizationBuilder] per pattern.
    fn optimizer(patterns: Vec<Vec<OperationIr>>) -> StreamOptimizer<TestOptimization> {
        let builders = patterns
            .into_iter()
            .enumerate()
            .map(|(i, p)| {
                Box::new(TestOptimizationBuilder::new(i, p))
                    as Box<dyn OperationFuser<TestOptimization>>
            })
            .collect();
        StreamOptimizer::new(builders)
    }

    /// A dependent op arrives while the block cap is full of un-mergeable (ready) blocks: the
    /// segment stops, the op is deferred, and the blocks registered so far still optimize.
    #[test]
    fn dependent_op_at_max_blocks_stops_when_no_merge_possible() {
        let a1 = add(100, 101, 102);
        let a2 = add(102, 103, 104);
        let b1 = add(200, 201, 202);
        let b2 = add(202, 203, 204);
        let c = add(104, 204, 105); // Reads A's 104 and B's 204.

        // The longer patterns keep both blocks open, so they keep their slots.
        let more = add(300, 301, 302);
        let mut opt = optimizer(vec![
            vec![a1.clone(), a2.clone()],
            vec![b1.clone(), b2.clone()],
            vec![a1.clone(), a2.clone(), more.clone()],
            vec![b1.clone(), b2.clone(), more],
        ]);
        opt.max_blocks = Some(2);

        for op in [&a1, &a2, &b1, &b2] {
            opt.register(op);
        }
        assert!(!opt.stopped);

        // Both blocks hold their own ready fusion, so force-merging cannot free a slot.
        opt.register(&c);
        assert!(opt.stopped);

        let ops = vec![a1, a2, b1, b2];
        let res = opt.optimize(&ops);
        assert_eq!(res.ordering, vec![0, 1, 2, 3]);
        assert_eq!(
            res.strategy,
            composed(vec![
                fused_with(0, vec![0, 1], 2),
                fused_with(1, vec![2, 3], 2),
            ]),
        );
    }

    /// An op reading from a closed block stays out of it, so it can fuse with an open block that
    /// a later op ties it to.
    #[test]
    fn op_reading_from_a_closed_block_fuses_with_an_open_one() {
        let m = add(1, 2, 3);
        let unfusable = add(10, 11, 12);
        let g = add(12, 13, 14); // Reads the unfusable op's output.
        let s = add(3, 14, 15); // Ties `m` and `g` together.
        let never = add(300, 301, 302);
        let ops = vec![m.clone(), unfusable, g.clone(), s.clone()];

        let mut opt = optimizer(vec![vec![m, g.clone(), s], vec![g, never]]);
        for op in &ops {
            opt.register(op);
        }

        let res = opt.optimize(&ops);
        assert_eq!(res.ordering, vec![1, 0, 2, 3]);
        assert_eq!(
            res.strategy,
            composed(vec![unfused(vec![1]), fused_with(0, vec![0, 2, 3], 3)]),
        );
    }

    /// An op reading from an open block and from a closed block that depends on it can't join
    /// the open one: the closed block would have to run both before and after it.
    #[test]
    fn op_reading_from_a_closed_block_does_not_join_a_block_it_depends_on() {
        let b = add(1, 2, 3);
        let x = add(11, 12, 13);
        let closed = add(3, 13, 20); // Reads both blocks and fuses with neither.
        let n = add(3, 20, 21); // Would fuse with `b`, but needs `closed` first.
        let never = add(300, 301, 302);
        let ops = vec![b.clone(), x.clone(), closed, n.clone()];

        let mut opt = optimizer(vec![
            vec![b, n.clone()],
            vec![x, never.clone()],
            vec![n, never],
        ]);
        for op in &ops {
            opt.register(op);
        }

        assert!(!opt.stopped);
        assert!(Dag::new(&opt.blocks).is_acyclic());
        assert_eq!(opt.optimize(&ops).ordering, vec![0, 1, 2, 3]);
    }

    /// The defensive cycle check in [on_dependent_op](StreamOptimizer::on_dependent_op): an op
    /// that reads a tensor a block frees AND a tensor the same block produces would have to run
    /// both before and after that block. Unreachable from a valid stream (it reads a freed
    /// tensor), so the path is driven directly.
    #[test]
    fn dependent_op_creating_a_cycle_stops_segment() {
        let a = add_rw(1, 2, 3); // Block A: frees 1, produces 3.
        let b = add(10, 11, 12); // Block B: unrelated.
        let n = add(1, 3, 20); // Reads 1 (freed by A) and 3 (produced by A).

        let mut opt = optimizer(vec![]);
        opt.max_blocks = None;
        opt.register(&a);
        opt.register(&b);
        assert_eq!(opt.blocks.len(), 2);

        opt.on_dependent_op(&n);

        assert!(opt.stopped);
        assert_eq!(opt.blocks.len(), 2, "the cyclic block was rejected");
    }

    fn drop_tensor(id: u64) -> OperationIr {
        let mut t = crate::search::testing::tensor(id);
        t.status = TensorStatus::ReadWrite;
        OperationIr::Drop(t)
    }

    fn assert_valid_order(ops: &[OperationIr], ordering: &[usize]) {
        assert!(is_valid_execution_order(ordering.iter().map(|&pos| {
            OperationNode {
                operation: &ops[pos],
                position: pos,
            }
        })));
    }

    /// Leading and interleaved external drops (freeing tensors untouched by the current segment)
    /// coalesce into one drop-only block, never consume `max_blocks` slots, and never break fusion
    /// of compute blocks around them.
    #[test]
    fn external_drops_do_not_consume_max_blocks_or_stop_fusion() {
        let d0 = drop_tensor(900);
        let d1 = drop_tensor(901);
        let d2 = drop_tensor(902);
        let d3 = drop_tensor(903);
        let a1 = add(100, 101, 102);
        let a2 = add(102, 103, 104);
        let b1 = add(200, 201, 202);
        let b2 = add(202, 203, 204);

        let ops = vec![
            d0.clone(),
            a1.clone(),
            d1.clone(),
            d2.clone(),
            b1.clone(),
            d3.clone(),
            a2.clone(),
            b2.clone(),
        ];

        let mut opt = optimizer(vec![
            vec![a1.clone(), a2.clone()],
            vec![b1.clone(), b2.clone()],
        ]);
        opt.max_blocks = Some(2);

        for (idx, op) in ops.iter().enumerate() {
            opt.register(op);
            if idx + 1 < ops.len() {
                assert!(
                    opt.still_optimizing(),
                    "external drop must not prematurely stop optimization at op {idx}"
                );
            }
        }
        assert!(!opt.stopped);

        let res = opt.optimize(&ops);
        assert_eq!(res.ordering.len(), ops.len());
        assert_valid_order(&ops, &res.ordering);
        // Both compute chains fused despite max_blocks=2 and 4 external drops.
        match res.strategy {
            ExecutionStrategy::Composed(parts) => {
                let opt_count = parts
                    .iter()
                    .filter(|p| matches!(p.as_ref(), ExecutionStrategy::Optimization { .. }))
                    .count();
                assert_eq!(opt_count, 2, "both A and B chains must fuse");
            }
            other => panic!("expected Composed strategy with 2 optimizations, got {other:?}"),
        }
    }

    /// A dependent drop on a tensor read by two unmerged blocks at `max_blocks` must stay
    /// ordered after both readers without prematurely stopping the segment.
    #[test]
    fn dependent_drop_at_max_blocks_stays_after_readers_without_stopping() {
        // Block A reads 50; Block B produces 204; dependent Block C reads 50 and 204.
        // Then Drop(50) touches both Block A and Block C at max_blocks=3.
        let a1 = add(50, 101, 102);
        let a2 = add(102, 103, 104);
        let b1 = add(200, 201, 202);
        let b2 = add(202, 203, 204);
        let c1 = add(50, 204, 300);
        let c2 = add(300, 301, 302);
        let drop_shared = drop_tensor(50);

        let ops = vec![
            a1.clone(),
            a2.clone(),
            b1.clone(),
            b2.clone(),
            c1.clone(),
            c2.clone(),
            drop_shared.clone(),
        ];

        let mut opt = optimizer(vec![
            vec![a1.clone(), a2.clone()],
            vec![b1.clone(), b2.clone()],
            vec![c1.clone(), c2.clone()],
        ]);
        opt.max_blocks = Some(3);

        for op in &ops {
            opt.register(op);
        }
        assert!(!opt.stopped, "dependent drop must not trip max_blocks");

        let res = opt.optimize(&ops);
        assert_eq!(res.ordering.len(), ops.len());
        assert_valid_order(&ops, &res.ordering);
        // Drop(50) (index 6) must execute after every reader of 50 (indices 0 and 4).
        let drop_pos = res.ordering.iter().position(|&p| p == 6).unwrap();
        let a1_pos = res.ordering.iter().position(|&p| p == 0).unwrap();
        let c1_pos = res.ordering.iter().position(|&p| p == 4).unwrap();
        assert!(drop_pos > a1_pos && drop_pos > c1_pos);
    }

    /// At `max_blocks = 1`, a dependent drop must register only into the compute block and never
    /// also into an existing standalone drop-only block.
    #[test]
    fn dependent_drop_at_single_max_block_is_registered_once() {
        let d0 = drop_tensor(900);
        let a = add(100, 101, 102);
        let d1 = drop_tensor(102);
        let ops = vec![d0, a, d1];

        let mut opt = optimizer(vec![]);
        opt.max_blocks = Some(1);
        for op in &ops {
            opt.register(op);
        }

        let res = opt.optimize(&ops);
        let mut sorted = res.ordering.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, vec![0, 1, 2]);
        assert_valid_order(&ops, &res.ordering);
    }
}
