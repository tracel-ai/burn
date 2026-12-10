//! Tests for the [StreamOptimizer] and the underlying [BlocksOptimizer].
//!
//! These tests focus on whether the optimizer reorders operations across
//! independent blocks to find better fusion opportunities. Two operations end
//! up in distinct blocks when their tensor ids are disjoint — meaning they
//! have no data dependencies and can safely be reordered.

use std::sync::Arc;

use super::StreamOptimizer;
use crate::search::testing::add;
use crate::stream::execution::tests::{TestOptimization, TestOptimizationBuilder};
use crate::{OperationFuser, search::BlockOptimization, stream::store::ExecutionStrategy};
use burn_ir::OperationIr;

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

/// Register every op in the stream and return the resulting [BlockOptimization].
fn run(
    ops: &[OperationIr],
    patterns: Vec<Vec<OperationIr>>,
) -> BlockOptimization<TestOptimization> {
    let mut opt = optimizer(patterns);
    for op in ops {
        opt.register(op);
    }
    opt.optimize(ops)
}

// --- Strategy constructors (make expected values short and readable) -------

fn optimization(
    builder_id: usize,
    size: usize,
    ordering: Vec<usize>,
    score: u64,
) -> ExecutionStrategy<TestOptimization> {
    ExecutionStrategy::Optimization {
        opt: TestOptimization::new(builder_id, size),
        ordering: Arc::new(ordering),
        score,
    }
}

fn operations(ordering: Vec<usize>) -> ExecutionStrategy<TestOptimization> {
    ExecutionStrategy::Operations {
        ordering: Arc::new(ordering),
    }
}

fn composed(
    parts: Vec<ExecutionStrategy<TestOptimization>>,
) -> ExecutionStrategy<TestOptimization> {
    ExecutionStrategy::Composed(parts.into_iter().map(Box::new).collect())
}

// ---------------------------------------------------------------------------
// Baseline: a single block with a builder whose pattern matches the stream.
// ---------------------------------------------------------------------------

#[test]
fn single_block_fuses_full_stream() {
    let a1 = add(100, 101, 102);
    let a2 = add(102, 103, 104);
    let ops = vec![a1.clone(), a2.clone()];

    let res = run(&ops, vec![vec![a1, a2]]);

    assert_eq!(res.ordering, vec![0, 1]);
    assert_eq!(res.strategy, optimization(0, 2, vec![0, 1], 2));
}

// ---------------------------------------------------------------------------
// Two independent blocks, registered contiguously (all A then all B).
// Both should fuse — no reordering required.
// ---------------------------------------------------------------------------

#[test]
fn contiguous_independent_blocks_fuse_both() {
    let a1 = add(100, 101, 102);
    let a2 = add(102, 103, 104);
    let b1 = add(200, 201, 202);
    let b2 = add(202, 203, 204);
    let ops = vec![a1.clone(), a2.clone(), b1.clone(), b2.clone()];

    let res = run(
        &ops,
        vec![vec![a1.clone(), a2.clone()], vec![b1.clone(), b2.clone()]],
    );

    assert_eq!(res.ordering, vec![0, 1, 2, 3]);
    assert_eq!(
        res.strategy,
        composed(vec![
            optimization(0, 2, vec![0, 1], 2),
            optimization(1, 2, vec![2, 3], 2),
        ]),
    );
}

// ---------------------------------------------------------------------------
// Two independent blocks *interleaved* in the stream.
//
// Block A has no shared tensors with block B, so the two blocks have no data
// dependency — reordering them is safe. Both blocks fuse, each block's ops
// grouped contiguously.
// ---------------------------------------------------------------------------

#[test]
fn interleaved_independent_blocks_fuse_both() {
    let a1 = add(100, 101, 102);
    let a2 = add(102, 103, 104);
    let b1 = add(200, 201, 202);
    let b2 = add(202, 203, 204);
    // Stream is A1, B1, A2, B2 — each pair belongs to its own independent block.
    let ops = vec![a1.clone(), b1.clone(), a2.clone(), b2.clone()];

    let res = run(
        &ops,
        vec![vec![a1.clone(), a2.clone()], vec![b1.clone(), b2.clone()]],
    );

    assert_eq!(res.ordering, vec![0, 2, 1, 3]);
    assert_eq!(
        res.strategy,
        composed(vec![
            optimization(0, 2, vec![0, 2], 2),
            optimization(1, 2, vec![1, 3], 2),
        ]),
    );
}

// ---------------------------------------------------------------------------
// Interleaved independent blocks with only ONE builder that matches the
// *combined*, reordered stream [A1, A2, B1, B2]. The merging pass combines
// the two blocks so the builder sees its full pattern and fuses everything
// into one optimization.
// ---------------------------------------------------------------------------

#[test]
fn interleaved_blocks_with_merged_pattern_fuses_full() {
    let a1 = add(100, 101, 102);
    let a2 = add(102, 103, 104);
    let b1 = add(200, 201, 202);
    let b2 = add(202, 203, 204);
    let ops = vec![a1.clone(), b1.clone(), a2.clone(), b2.clone()];

    // Single builder whose pattern is the combined, reordered stream.
    let res = run(
        &ops,
        vec![vec![a1.clone(), a2.clone(), b1.clone(), b2.clone()]],
    );

    assert_eq!(res.ordering, vec![0, 2, 1, 3]);
    assert_eq!(res.strategy, optimization(0, 4, vec![0, 2, 1, 3], 4));
}

// ---------------------------------------------------------------------------
// Interleaved independent blocks, only one has a matching builder. Block A
// fuses; block B's ops survive as un-fused Operations in the composed
// strategy.
// ---------------------------------------------------------------------------

#[test]
fn interleaved_blocks_single_builder_preserves_other_ops() {
    let a1 = add(100, 101, 102);
    let a2 = add(102, 103, 104);
    let b1 = add(200, 201, 202);
    let b2 = add(202, 203, 204);
    let ops = vec![a1.clone(), b1.clone(), a2.clone(), b2.clone()];

    // Only a builder for block A — B's ops survive as Operations.
    let res = run(&ops, vec![vec![a1.clone(), a2.clone()]]);

    assert_eq!(res.ordering, vec![0, 2, 1, 3]);
    assert_eq!(
        res.strategy,
        composed(vec![
            optimization(0, 2, vec![0, 2], 2),
            operations(vec![1, 3]),
        ]),
    );
}

// ---------------------------------------------------------------------------
// Within a single block, operations are registered in stream order. A builder
// whose pattern would only match a *reordered* version of the stream cannot
// fuse. This documents that reordering does NOT happen inside a block (unlike
// across blocks).
// ---------------------------------------------------------------------------

#[test]
fn within_block_order_is_not_reordered() {
    let a1 = add(100, 101, 102);
    let a2 = add(102, 103, 104);
    let ops = vec![a1.clone(), a2.clone()];

    // Builder wants [a2, a1] — only reachable if we reorder within the block.
    let res = run(&ops, vec![vec![a2.clone(), a1.clone()]]);

    assert_eq!(res.ordering, vec![0]);
    assert_eq!(res.strategy, operations(vec![0]));
}

// ---------------------------------------------------------------------------
// Lazy-optimization semantics.
//
// `still_optimizing()` is a "keep feeding me" signal for the caller: it
// returns true if at least one builder might still match a longer pattern.
// `optimize()` is the commit point — it picks the best *ready* fusion, even
// if other builders are still open (this is what happens on a forced sync).
// ---------------------------------------------------------------------------

/// A builder whose pattern is longer than the stream so far. The builder's
/// actual ops match the pattern prefix, so the builder stays Open and
/// `still_optimizing` keeps signaling "feed me more". A forced `optimize`
/// (simulating a sync) falls back to unfused operations because no builder
/// has reached `ready`.
#[test]
fn pattern_longer_than_stream_stays_optimizing() {
    let a1 = add(100, 101, 102);
    let a2 = add(102, 103, 104);
    let a3 = add(104, 105, 106);

    let mut opt = optimizer(vec![vec![a1.clone(), a2.clone(), a3.clone()]]);
    opt.register(&a1);
    opt.register(&a2);

    assert!(opt.still_optimizing(), "builder still waiting for a3");

    let ops = vec![a1, a2];
    let res = opt.optimize(&ops);
    assert_eq!(res.ordering, vec![0, 1]);
    assert_eq!(res.strategy, operations(vec![0, 1]));
}

/// One builder is ready at two ops, another is still open waiting for a
/// third. `still_optimizing` stays true so the caller has the option to keep
/// feeding and pick up the longer fusion. A forced commit takes the ready
/// one.
#[test]
fn ready_and_open_coexist_keeps_optimizing() {
    let a1 = add(100, 101, 102);
    let a2 = add(102, 103, 104);
    let a3 = add(104, 105, 106);

    let mut opt = optimizer(vec![
        vec![a1.clone(), a2.clone()],             // ready after 2 ops
        vec![a1.clone(), a2.clone(), a3.clone()], // still open after 2 ops
    ]);
    opt.register(&a1);
    opt.register(&a2);

    assert!(opt.still_optimizing(), "builder 2 still waiting for a3");

    let ops = vec![a1, a2];
    let res = opt.optimize(&ops);
    assert_eq!(res.ordering, vec![0, 1]);
    assert_eq!(res.strategy, optimization(0, 2, vec![0, 1], 2));
}

/// Multiple builders are ready at commit time — the highest-scoring fusion
/// wins.
#[test]
fn commit_picks_highest_score_ready_builder() {
    let a1 = add(100, 101, 102);
    let a2 = add(102, 103, 104);
    let a3 = add(104, 105, 106);

    let mut opt = optimizer(vec![
        vec![a1.clone(), a2.clone()],             // score 2
        vec![a1.clone(), a2.clone(), a3.clone()], // score 3
    ]);
    opt.register(&a1);
    opt.register(&a2);
    opt.register(&a3);

    // Every builder is closed (everyone has seen at least as many ops as its
    // pattern) — there's nothing more to gain by feeding.
    assert!(!opt.still_optimizing());

    let ops = vec![a1, a2, a3];
    let res = opt.optimize(&ops);
    assert_eq!(res.ordering, vec![0, 1, 2]);
    assert_eq!(res.strategy, optimization(1, 3, vec![0, 1, 2], 3));
}

/// Every builder is closed with `ready=false` (the stream diverged from
/// every pattern). `still_optimizing` flips to false — caller should
/// commit. Forced commit returns unfused operations.
#[test]
fn all_closed_without_ready_bails_out() {
    let a1 = add(100, 101, 102);
    let a2 = add(102, 103, 104);
    // Builder wants [a1, b1]: stream diverges at the second op.
    let b1 = add(200, 201, 202);

    let mut opt = optimizer(vec![vec![a1.clone(), b1.clone()]]);
    opt.register(&a1);
    opt.register(&a2);

    assert!(!opt.still_optimizing(), "mismatch closes the builder");

    let ops = vec![a1, a2];
    let res = opt.optimize(&ops);
    assert_eq!(res.ordering, vec![0, 1]);
    assert_eq!(res.strategy, operations(vec![0, 1]));
}

/// A dependent chain whose head matches no pattern settles only the head;
/// the tail goes back to the search, where its own pattern fuses it.
/// (`within_block_order_is_not_reordered` above is the two-op case: the head
/// runs unfused and the second op is left to the next search, since a fresh
/// builder would start on it.)
#[test]
fn unfusable_head_leaves_the_tail_to_the_next_search() {
    let head = add(100, 101, 102);
    let t1 = add(102, 103, 104);
    let t2 = add(104, 105, 106);
    let ops = vec![head.clone(), t1.clone(), t2.clone()];
    let patterns = vec![vec![t1.clone(), t2.clone()]];

    let res = run(&ops, patterns.clone());
    assert_eq!(res.ordering, vec![0]);
    assert_eq!(res.strategy, operations(vec![0]));

    let tail = vec![t1, t2];
    let res = run(&tail, patterns);
    assert_eq!(res.ordering, vec![0, 1]);
    assert_eq!(res.strategy, optimization(0, 2, vec![0, 1], 2));
}

/// The op that closed the last builder is left to the next search whenever a
/// fresh builder would start on it, so the tail pattern `[t1, t2]` fuses on
/// the following search instead of being swallowed by the unfused head.
#[test]
fn op_that_closed_the_last_builder_is_left_to_the_next_search() {
    let head = add(100, 101, 102);
    let t1 = add(102, 103, 104);
    let t2 = add(104, 105, 106);
    let never = add(300, 301, 302);
    let ops = vec![head.clone(), t1.clone(), t2.clone()];
    let patterns = vec![vec![head, never], vec![t1.clone(), t2.clone()]];

    let res = run(&ops, patterns.clone());
    assert_eq!(res.ordering, vec![0]);
    assert_eq!(res.strategy, operations(vec![0]));

    let tail = vec![t1, t2];
    let res = run(&tail, patterns);
    assert_eq!(res.ordering, vec![0, 1]);
    assert_eq!(res.strategy, optimization(1, 2, vec![0, 1], 2));
}

/// The same closing-op chain followed by an independent fusable block: the
/// released closing op and its tail form a hole, which the hole pass fuses
/// within the same plan.
#[test]
fn op_that_closed_the_last_builder_fuses_as_a_hole() {
    let head = add(100, 101, 102);
    let t1 = add(102, 103, 104);
    let t2 = add(104, 105, 106);
    let x1 = add(200, 201, 202);
    let x2 = add(202, 203, 204);
    let never = add(300, 301, 302);
    let ops = vec![head.clone(), t1.clone(), t2.clone(), x1.clone(), x2.clone()];

    let res = run(&ops, vec![vec![head, never], vec![t1, t2], vec![x1, x2]]);

    assert_eq!(res.ordering, vec![0, 1, 2, 3, 4]);
    assert_eq!(
        res.strategy,
        composed(vec![
            operations(vec![0]),
            optimization(1, 2, vec![1, 2], 2),
            optimization(2, 2, vec![3, 4], 2),
        ]),
    );
}

/// A closing op that no fresh builder starts on still settles with the head,
/// avoiding an extra segment, while a wanted op after it starts the next
/// search.
#[test]
fn unwanted_closing_op_settles_with_head_before_fusable_tail() {
    let head = add(100, 101, 102);
    let mid = add(102, 103, 104);
    let t1 = add(104, 105, 106);
    let t2 = add(106, 107, 108);
    let never = add(300, 301, 302);
    let ops = vec![head.clone(), mid.clone(), t1.clone(), t2.clone()];
    let patterns = vec![vec![head, never], vec![t1.clone(), t2.clone()]];

    let res = run(&ops, patterns.clone());
    assert_eq!(res.ordering, vec![0, 1]);
    assert_eq!(res.strategy, operations(vec![0, 1]));

    let tail = vec![t1, t2];
    let res = run(&tail, patterns);
    assert_eq!(res.ordering, vec![0, 1]);
    assert_eq!(res.strategy, optimization(1, 2, vec![0, 1], 2));
}

/// Intermediate ops accepted before the last builder closes settle together
/// with the head in one segment, while the closing op itself is left to the
/// next search.
#[test]
fn intermediate_ops_before_closing_op_settle_together() {
    let head = add(100, 101, 102);
    let mid = add(102, 103, 104);
    let t1 = add(104, 105, 106);
    let t2 = add(106, 107, 108);
    let never = add(300, 301, 302);
    let ops = vec![head.clone(), mid.clone(), t1.clone(), t2.clone()];
    let patterns = vec![
        vec![head, mid.clone(), never.clone()],
        vec![mid, never],
        vec![t1.clone(), t2.clone()],
    ];

    let res = run(&ops, patterns.clone());
    assert_eq!(res.ordering, vec![0, 1]);
    assert_eq!(res.strategy, operations(vec![0, 1]));

    let tail = vec![t1, t2];
    let res = run(&tail, patterns);
    assert_eq!(res.ordering, vec![0, 1]);
    assert_eq!(res.strategy, optimization(2, 2, vec![0, 1], 2));
}

/// The same chain followed by an independent fusable block. The chain's tail
/// is then interior — a hole — and the hole pass fuses it in the same plan.
#[test]
fn unfusable_head_tail_is_fused_as_a_hole() {
    let head = add(100, 101, 102);
    let t1 = add(102, 103, 104);
    let t2 = add(104, 105, 106);
    let x1 = add(200, 201, 202);
    let x2 = add(202, 203, 204);
    let ops = vec![head.clone(), t1.clone(), t2.clone(), x1.clone(), x2.clone()];

    let res = run(&ops, vec![vec![t1, t2], vec![x1, x2]]);

    assert_eq!(res.ordering, vec![0, 1, 2, 3, 4]);
    assert_eq!(
        res.strategy,
        composed(vec![
            operations(vec![0]),
            optimization(0, 2, vec![1, 2], 2),
            optimization(1, 2, vec![3, 4], 2),
        ]),
    );
}

/// A single pattern that spans two independent blocks, but the last op of
/// the pattern hasn't arrived yet. The merge succeeds (builder stays Open in
/// the merged block → `merge` returns true), so `still_optimizing` stays
/// true. A forced commit falls back to unfused operations in the merged
/// block's registration order.
#[test]
fn pattern_straddles_incomplete_merged_blocks() {
    let a1 = add(100, 101, 102);
    let a2 = add(102, 103, 104);
    let b1 = add(200, 201, 202);
    let b2 = add(202, 203, 204);

    // Stream is [a1, b1, a2] — builder needs b2 too.
    let mut opt = optimizer(vec![vec![a1.clone(), a2.clone(), b1.clone(), b2.clone()]]);
    opt.register(&a1);
    opt.register(&b1);
    opt.register(&a2);

    assert!(opt.still_optimizing(), "builder waiting for b2");

    let ops = vec![a1, b1, a2];
    let res = opt.optimize(&ops);
    // After merging, the merged block's registration order is
    // [a1 (pos 0), a2 (pos 2), b1 (pos 1)].
    assert_eq!(res.ordering, vec![0, 2, 1]);
    assert_eq!(res.strategy, operations(vec![0, 2, 1]));
}

// ---------------------------------------------------------------------------
// Dependent blocks.
//
// Block A and block B each hold their own *ready* fusion. Merging them would
// hide one of the two fusions, so `Block::merge` refuses. Op C then reads an
// output of A and an output of B, so it references two un-mergeable blocks.
//
// Previously this stopped the search entirely. Now C gets its own block that
// *depends on* A and B; the search continues and every op is covered. C's
// (unfused) block is emitted after both blocks it depends on.
// ---------------------------------------------------------------------------

#[test]
fn dependent_block_created_instead_of_stopping() {
    let a1 = add(100, 101, 102);
    let a2 = add(102, 103, 104); // block A produces 104
    let b1 = add(200, 201, 202);
    let b2 = add(202, 203, 204); // block B produces 204
    let c = add(104, 204, 105); // reads A's 104 and B's 204

    let ops = vec![a1.clone(), a2.clone(), b1.clone(), b2.clone(), c.clone()];

    let res = run(
        &ops,
        vec![vec![a1.clone(), a2.clone()], vec![b1.clone(), b2.clone()]],
    );

    // All five ops are covered (the search did not stop at C) and C runs after
    // both A and B — a valid topological order.
    assert_eq!(res.ordering, vec![0, 1, 2, 3, 4]);
    assert_eq!(
        res.strategy,
        composed(vec![
            optimization(0, 2, vec![0, 1], 2),
            optimization(1, 2, vec![2, 3], 2),
            operations(vec![4]),
        ]),
    );
}
