use super::memory_management::GraphMemoryManagement;
use crate::{
    NodeId,
    checkpoint::{
        base::{Checkpointer, NodeTree},
        builder::CheckpointerBuilder,
    },
    collections::HashMap,
    grads::{BackwardMode, Gradients},
    graph::{
        NodeRef, StepBoxed,
        traversal::{GraphTraversal, TraversalItem},
    },
    scope::{StepScope, installed_capturer},
    tensor::NodeRefCount,
};
use alloc::vec::Vec;
use burn_backend::Backend;
use burn_backend::tensor::FloatTensor;

#[cfg(feature = "std")]
use crate::{distributed::DistributedGradientRegistration, grads::GradSyncContext};
#[cfg(feature = "std")]
use burn_backend::TensorMetadata;

type ScopedStep = (StepBoxed, Option<StepScope>);

struct TapeResult {
    /// The steps to run, by depth, each with the scope its operation was recorded in.
    tape: Vec<Vec<ScopedStep>>,
    checkpointer: Checkpointer,
    #[cfg(feature = "std")]
    distributed: Option<GradSyncContext>,
}

#[derive(Default)]
pub struct AutodiffServer {
    steps: HashMap<NodeId, StepBoxed>,
    actions_builder: HashMap<NodeId, CheckpointerBuilder>,
    /// The scope each operation was recorded in, looked up by the operation's node. A leaf, and
    /// an operation the installed capturer gave no scope, have none.
    scopes: HashMap<NodeId, StepScope>,
    memory_management: GraphMemoryManagement,
}

/// Defines how nodes are clean.
pub trait NodeCleaner {
    /// Initialize a new cleaner.
    fn init() -> Self;
    /// Cleans a single [node](NodeId).
    fn clean(&mut self, node: &NodeId);
}

impl AutodiffServer {
    pub fn extend(&mut self, other: AutodiffServer) {
        self.steps.extend(other.steps);
        self.actions_builder.extend(other.actions_builder);
        self.scopes.extend(other.scopes);
        self.memory_management.extend(other.memory_management);
    }

    pub fn register(&mut self, rc: NodeRefCount, step: StepBoxed, actions: CheckpointerBuilder) {
        let parents = step.parents();
        // A step with no parents is a leaf's, which does no work in the backward.
        let leaf = parents.is_empty();
        let node_id = *rc.as_ref();

        self.memory_management.register(rc, parents);

        self.steps.insert(node_id, step);
        self.actions_builder.insert(node_id, actions);
        let capturer = installed_capturer().filter(|_| !leaf);
        if let Some(scope) = capturer.and_then(|capturer| capturer.capture()) {
            self.scopes.insert(node_id, scope);
        }
    }

    pub fn backward<NC: NodeCleaner, B: Backend>(
        &mut self,
        root_node: NodeRef,
        root_tensor: FloatTensor<B>,
        node_id: NodeId,
        mode: BackwardMode,
    ) -> Gradients {
        // The graph mutex stays locked through validation and consumption. Reject invalid
        // ancestry before removing even the root so fresh branches survive the rejection.
        #[cfg(feature = "std")]
        let mut distributed: Option<GradSyncContext> = None;
        #[cfg(feature = "std")]
        let visit = |id, step: &StepBoxed| {
            if let Some(params) = step.distributed_params() {
                let (backend, device) = step
                    .distributed_location()
                    .expect("distributed parameter location");
                assert_eq!(
                    backend,
                    crate::graph::DistributedBackend::for_tensor::<B>(&root_tensor),
                    "Distributed backward requires all distributed parameters to use the same backend as the loss"
                );
                let ctx = distributed.get_or_insert_with(Default::default);
                ctx.distributed_params.insert(id, (device, params));
            }
        };
        #[cfg(not(feature = "std"))]
        let visit = |_, _: &StepBoxed| {};
        let nodes = GraphTraversal
            .collect_steps(node_id, &self.steps, visit)
            .unwrap_or_else(|missing| {
                panic!(
                    "Cannot run backward: graph tape has already been consumed at {missing}. \
                     Burn does not support retain_graph. Combine losses before backward or \
                     recompute the forward pass. Use detach() only to intentionally sever \
                     gradients through the previous computation."
                );
            });

        let tape_result = self.build_tape(
            &nodes,
            #[cfg(feature = "std")]
            distributed,
        );

        #[cfg(feature = "std")]
        let grads = {
            let registration = match (mode, tape_result.distributed) {
                (BackwardMode::Distributed, Some(ctx)) => {
                    DistributedGradientRegistration::<B>::new(
                        ctx.n_required_map,
                        ctx.distributed_params,
                        root_tensor.device(),
                    )
                }
                _ => None,
            };
            match registration {
                Some(reg) => Gradients::new_distributed::<B>(
                    root_node,
                    root_tensor,
                    alloc::boxed::Box::new(reg),
                ),
                None => Gradients::new::<B>(root_node, root_tensor),
            }
        };
        #[cfg(not(feature = "std"))]
        let grads = {
            let _ = mode;
            Gradients::new::<B>(root_node, root_tensor)
        };

        let gradients = Self::execute_steps(tape_result.tape, grads, tape_result.checkpointer);

        self.cleanup::<NC>(&nodes);

        gradients
    }

    fn cleanup<NC: NodeCleaner>(&mut self, consumed: &[NodeId]) {
        let mut cleaner = NC::init();
        self.memory_management
            .free_unavailable_nodes(|node_id: &NodeId| {
                self.steps.remove(node_id);
                self.actions_builder.remove(node_id);
                self.scopes.remove(node_id);
                NC::clean(&mut cleaner, node_id);
            });
        for node_id in consumed {
            cleaner.clean(node_id)
        }
    }

    pub(crate) fn free_unused_roots(&mut self, mut on_free_graph: impl FnMut(&NodeId)) {
        self.memory_management.free_unused_roots(|node_id| {
            self.steps.remove(node_id);
            self.actions_builder.remove(node_id);
            self.scopes.remove(node_id);
            on_free_graph(node_id);
        });
    }

    fn build_tape(
        &mut self,
        nodes: &[NodeId],
        #[cfg(feature = "std")] mut distributed: Option<GradSyncContext>,
    ) -> TapeResult {
        let root_depth = self.steps[&nodes[0]].depth();
        let mut tape = (0..root_depth + 1)
            .map(|_| Vec::with_capacity(1))
            .collect::<Vec<_>>();

        let mut builder = CheckpointerBuilder::default();
        let mut tree = HashMap::default();

        // Ancestry and duplicate visits were already handled by collect_steps. Reuse its
        // order instead of walking the graph again; the same IDs are used for cleanup.
        for &id in nodes {
            let step = self
                .steps
                .remove(&id)
                .expect("Validated steps must remain registered until tape construction");
            self.memory_management.consume_node(id);
            let scope = self.scopes.remove(&id);

            let depth = step.depth();

            if let Some(steps) = tape.get_mut(depth) {
                let parents = step
                    .parents()
                    .iter()
                    .map(|p| {
                        #[cfg(feature = "std")]
                        if let Some(ctx) = distributed.as_mut() {
                            *ctx.n_required_map.entry(p.id).or_insert(0) += 1;
                        }
                        p.id
                    })
                    .filter(|s| *s != id);
                tree.insert(id, parents.collect());
                steps.push((step, scope));
            }

            if let Some(node_builder) = self.actions_builder.remove(&id) {
                builder.extend(node_builder);
            }
        }

        let checkpointer = builder.build(NodeTree::new(tree));
        TapeResult {
            tape,
            checkpointer,
            #[cfg(feature = "std")]
            distributed,
        }
    }

    fn execute_steps(
        tape: Vec<Vec<ScopedStep>>,
        mut grads: Gradients,
        mut checkpointer: Checkpointer,
    ) -> Gradients {
        let mut placer = installed_capturer().map(|capturer| capturer.placer());
        tape.into_iter().rev().flatten().for_each(|(step, scope)| {
            if let Some(placer) = placer.as_mut() {
                placer.place(scope.as_ref());
            }
            step.step(&mut grads, &mut checkpointer)
        });
        drop(placer);

        // For checkpointing tests
        #[cfg(feature = "export_tests")]
        assert!(checkpointer.is_empty());

        grads
    }

    pub(crate) fn maybe_useful(&self) -> bool {
        self.memory_management.maybe_useful()
    }
}
