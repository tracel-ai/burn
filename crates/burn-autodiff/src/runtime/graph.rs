use super::{AutodiffClient, server::AutodiffServer};
use crate::{
    NodeId,
    checkpoint::builder::CheckpointerBuilder,
    grads::{BackwardMode, Gradients},
    graph::{Parent, StepBoxed},
    runtime::server::NodeCleaner,
    tensor::{AutodiffTensor, NodeRefCount},
};
use alloc::vec::Vec;

use burn_backend::Backend;
use burn_std::sync::Arc;

use alloc::collections::BTreeMap;
use hashbrown::HashSet;

#[cfg(feature = "std")]
use parking_lot::{Mutex, MutexGuard};

#[cfg(not(feature = "std"))]
use spin::{Mutex, MutexGuard};

/// A client for managing multiple graphs using mutex-based synchronization.
///
/// The biggest benefit of using this client implementation is that each graph can modify its own
/// data without blocking other graphs, which is essential for multi-device training.
///
/// # Notes
///
/// The [AutodiffServer] fully supports multiple graphs with sharing nodes, however those type of
/// graphs will be stored under a single mutex-protected graph by the client, limiting
/// parallelisation.
#[derive(Clone, new, Debug)]
pub struct GraphMutexClient;

/// Manages a collection of graphs, mapping [node ids](NodeId) to their respective graph.
///
/// The `GraphLocator` is responsible for selecting and merging graphs based on their IDs and parent
/// dependencies, ensuring proper synchronization and server allocation.
///
/// # Notes
///
/// Multiple node ids can point to the same graph, where the autodiff graph is stored.
#[derive(Default)]
pub struct GraphLocator {
    graphs: BTreeMap<NodeId, Arc<Graph>>,
    /// We keep a mapping of each original node id (graph id) => all nodes that point to that graph.
    /// This is to ensure that when merging graphs, we correctly move all previous graphs to
    /// the new merged one.
    keys: BTreeMap<NodeId, HashSet<NodeId>>,
}

/// Represents a single computation graph with a mutex-protected server.
///
/// Each `Graph` contains an [AutodiffServer] and the original [NodeId] where the server was
/// first created.
pub(crate) struct Graph {
    origin: NodeId,
    state: Mutex<GraphState>,
}

#[derive(Default)]
struct GraphState {
    server: AutodiffServer,
}

impl core::fmt::Debug for Graph {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Graph")
            .field("origin", &self.origin)
            .finish()
    }
}

static STATE: Mutex<Option<GraphLocator>> = Mutex::new(None);

impl GraphMutexClient {
    /// Retrieves or creates a graph for the given [NodeId] and parent dependencies.
    ///
    /// # Parameters
    /// - `node`: The unique identifier for the stream.
    /// - `parents`: A slice of parent nodes that the stream depends on.
    ///
    /// # Returns
    /// An `Arc<Graph>` representing the selected or newly created stream.
    fn graph(node: NodeId, parents: &[Parent]) -> Arc<Graph> {
        let mut state = STATE.lock();

        match state.as_mut() {
            Some(locator) => locator.select(node, parents),
            None => {
                let mut locator = GraphLocator::default();
                let stream = locator.select(node, parents);
                *state = Some(locator);
                stream
            }
        }
    }
}

impl AutodiffClient for GraphMutexClient {
    fn register(&self, node_id_ref: NodeRefCount, step: StepBoxed, actions: CheckpointerBuilder) {
        let node_id = *node_id_ref;
        let graph = GraphMutexClient::graph(node_id, step.parents());
        let mut state = graph.state.lock();

        state.server.register(node_id_ref, step, actions);
    }

    fn backward<B: Backend>(&self, root: AutodiffTensor<B>, mode: BackwardMode) -> Gradients {
        let node_id = root.node.id;
        // A failed backward must not recreate a consumed graph or replace
        // its aliases. Only registration can create a graph.
        let graph = STATE
            .lock()
            .as_ref()
            .and_then(|state| state.graphs.get(&node_id))
            .cloned();
        let graph = graph.unwrap_or_else(|| AutodiffServer::consumed(node_id));

        let grads = {
            let mut state = graph.state.lock();
            state
                .server
                .backward::<GraphCleaner, B>(root.node, root.primitive, node_id, mode)
        }; // lock released

        GraphCleaner::cleanup_orphaned_entries();

        grads
    }
}

struct GraphCleaner<'a> {
    guard: MutexGuard<'a, Option<GraphLocator>>,
}

impl<'a> GraphCleaner<'a> {
    fn cleanup_orphaned_entries() {
        let graphs = {
            // Get the available graphs and release the lock
            match STATE.lock().as_ref() {
                Some(state) => state.graphs.clone(),
                None => return,
            }
        };

        let mut should_remove = Vec::new();
        for graph in graphs.values() {
            {
                // Best-effort sweep: a graph whose mutex is contended is in
                // use — possibly by this very thread, when a `Backward` step
                // itself runs an inner `backward()` (the outer backward holds
                // its graph's lock across step execution, and this mutex is
                // not reentrant). Skip it; a later backward's sweep will
                // collect its orphans.
                let Some(mut guard) = graph.state.try_lock() else {
                    continue;
                };
                // Double safety: in case it was marked as no longer useful, but other
                // nodes are still relevant, we only check which nodes can safely be removed.
                if !guard.server.maybe_useful() {
                    guard
                        .server
                        .free_unused_roots(|node| should_remove.push(*node));
                }
            }
        }

        if !should_remove.is_empty() {
            let mut state = STATE.lock();
            if let Some(state) = state.as_mut() {
                for node in should_remove {
                    state.remove_entry(&node);
                }
            }
        }
    }
}

impl<'a> NodeCleaner for GraphCleaner<'a> {
    fn init() -> Self {
        let guard = STATE.lock();
        Self { guard }
    }

    fn clean(&mut self, node: &NodeId) {
        if let Some(state) = self.guard.as_mut() {
            state.remove_entry(node);
        }
    }
}

impl GraphLocator {
    /// Selects a single graph for the given [NodeId], considering parent dependencies.
    ///
    /// If multiple graphs are found, they are merged into a single one.
    ///
    /// # Parameters
    /// - `node`: The node ID of the graph to select.
    /// - `parents`: A slice of parent nodes that the graph depends on.
    ///
    /// # Returns
    ///
    /// An `Arc<Graph>` representing the selected or merged graph.
    pub(crate) fn select(&mut self, node: NodeId, parents: &[Parent]) -> Arc<Graph> {
        match self.analyse(node, parents) {
            GraphAnalysis::NoCollision(graph) => {
                if graph.origin != node {
                    self.graphs.insert(node, graph.clone());
                    self.register_key(graph.origin, node);
                }

                graph
            }
            GraphAnalysis::Collisions(graphs) => self.merge(node, graphs),
        }
    }

    /// Analyses the graph for a given node and its parents, returning the associated `GraphAnalysis`.
    fn analyse(&mut self, node: NodeId, parents: &[Parent]) -> GraphAnalysis {
        // If no parents, there is no collision, therefore a single graph is ok.
        if parents.is_empty() {
            let graph = match self.graphs.get(&node) {
                Some(val) => val.clone(),
                None => self.register_origin(node),
            };
            return GraphAnalysis::NoCollision(graph);
        };

        // We collect all graphs of parents and of the current node based on their origin node id.
        let mut graphs = BTreeMap::<NodeId, Arc<Graph>>::new();

        if let Some(val) = self.graphs.get(&node) {
            graphs.insert(val.origin, val.clone());
        }

        for parent in parents {
            match self.graphs.get(&parent.id) {
                Some(graph) => graphs.insert(graph.origin, graph.clone()),
                None => continue,
            };
        }

        if graphs.is_empty() {
            return match self.graphs.get(&node) {
                Some(old) => GraphAnalysis::NoCollision(old.clone()),
                None => GraphAnalysis::NoCollision(self.register_origin(node)),
            };
        }

        if graphs.len() == 1 {
            return GraphAnalysis::NoCollision(graphs.into_values().next().unwrap());
        }

        GraphAnalysis::Collisions(graphs)
    }

    /// Merges multiple graphs associated with a node into a single graph.
    fn merge(&mut self, node: NodeId, graphs: BTreeMap<NodeId, Arc<Graph>>) -> Arc<Graph> {
        // `into_values()` on the `BTreeMap` yields graphs in ascending `NodeId` order, so the "main"
        // graph and the merge order are deterministic (a `HashMap` here picked an arbitrary,
        // run-to-run-varying main, which permuted the merged steps and the backward op stream).
        let mut graphs = graphs.into_values();

        let main = graphs.next().expect("At least one graph");
        self.register_key(main.origin, node);

        let mut state = main.state.lock();

        for graph in graphs {
            self.merge_two(&mut state, &main, graph);
        }

        // Only the new node needs a mapping. Do not recreate a consumed
        // origin when the graph's surviving branch joins another graph.
        self.graphs.insert(node, main.clone());

        core::mem::drop(state);

        main
    }

    /// Registers a key for a given origin node.
    fn register_key(&mut self, origin: NodeId, key: NodeId) {
        self.keys.entry(origin).or_default();

        if origin != key {
            // Register this node to point to the origin graph
            self.keys.get_mut(&origin).unwrap().insert(key);
        }
    }

    /// Merges two graphs by combining their states and updating graph mappings.
    fn merge_two(&mut self, main_state: &mut GraphState, main: &Arc<Graph>, merged: Arc<Graph>) {
        let mut locked = merged.state.lock();
        let mut state_old = GraphState::default();
        core::mem::swap(&mut state_old, &mut locked);
        main_state.server.extend(state_old.server);

        // The old origin becomes an alias. Track it just like its children
        // so a later merge redirects it too. A backward pass may already
        // have removed the origin while a separate branch remains live.
        if let Some(entry) = self.graphs.get_mut(&merged.origin) {
            *entry = main.clone();
            self.register_key(main.origin, merged.origin);
        }

        // Move all keys (node IDs) from the merged graph to the main graph
        if let Some(locator_keys) = self.keys.remove(&merged.origin) {
            for k in locator_keys.iter() {
                self.graphs.insert(*k, main.clone());
            }

            let locator_keys_main = self
                .keys
                .get_mut(&main.origin)
                .expect("Should be init before the merge.");
            locator_keys_main.extend(locator_keys);
        }
    }

    /// An input may be tracked again after its original step was consumed.
    /// Any surviving alias still points to the graph with this origin.
    fn register_origin(&mut self, origin: NodeId) -> Arc<Graph> {
        let graph = match self.keys.entry(origin).or_default().iter().next() {
            Some(id) => self.graphs[id].clone(),
            None => Arc::new(Graph {
                origin,
                state: Mutex::new(GraphState::default()),
            }),
        };
        self.graphs.insert(origin, graph.clone());
        graph
    }

    fn remove_entry(&mut self, node: &NodeId) {
        if let Some(graph) = self.graphs.remove(node) {
            let mut remove = false;

            if let Some(entry) = self.keys.get_mut(&graph.origin) {
                entry.remove(node);
                if entry.is_empty() {
                    remove = true;
                }
            }

            if remove {
                self.keys.remove(&graph.origin);
            }
        }
    }
}

/// Represents the analysis result of graph operations for a given node and its parents.
#[derive(Debug)]
enum GraphAnalysis {
    /// No collision detected, contains the graph associated with the node.
    NoCollision(Arc<Graph>),
    /// Collision detected, contains a map of node IDs to their associated graphs.
    Collisions(BTreeMap<NodeId, Arc<Graph>>),
}

#[cfg(test)]
mod nested_merge {
    use super::*;

    #[test]
    fn a_moved_origin_follows_its_graph_through_a_second_merge() {
        let mut locator = GraphLocator::default();
        let [a, b, c, x, y, z] = core::array::from_fn(|_| NodeId::new());
        let leaf = |id| Parent::new(id, true);
        let first = locator.select(a, &[]);
        let second = locator.select(b, &[]);
        locator.select(c, &[]);
        let branch = locator.select(x, &[leaf(b), leaf(c)]);
        assert!(Arc::ptr_eq(&branch, &second));
        let result = locator.select(y, &[leaf(a), Parent::new(x, false)]);
        assert!(Arc::ptr_eq(&result, &first));
        for id in [a, b, c, x, y] {
            assert!(
                Arc::ptr_eq(&locator.graphs[&id], &first),
                "wrong graph for {id}"
            );
        }
        // Direct backward on c and a new operation using c must both reach
        // the graph holding c's root step.
        assert!(Arc::ptr_eq(&locator.select(c, &[]), &first));
        assert!(Arc::ptr_eq(&locator.select(z, &[leaf(c)]), &first));
    }

    #[test]
    fn merging_surviving_branches_does_not_recreate_consumed_origins() {
        let mut locator = GraphLocator::default();
        let [a, b, x, y, z] = core::array::from_fn(|_| NodeId::new());
        let first = locator.select(a, &[]);
        locator.select(b, &[]);
        locator.select(x, &[Parent::new(a, true)]);
        locator.select(y, &[Parent::new(b, true)]);
        locator.remove_entry(&a);
        locator.remove_entry(&b);
        locator.select(z, &[Parent::new(x, false), Parent::new(y, false)]);
        for id in [a, b] {
            assert!(!locator.graphs.contains_key(&id));
        }
        for id in [x, y, z] {
            assert!(Arc::ptr_eq(&locator.graphs[&id], &first));
            locator.remove_entry(&id);
        }
        assert!(locator.graphs.is_empty());
        assert!(locator.keys.is_empty());
    }

    #[test]
    fn tracking_an_origin_again_reuses_the_live_graph_and_releases_it() {
        let mut locator = GraphLocator::default();
        let [a, x] = core::array::from_fn(|_| NodeId::new());
        let original = Arc::downgrade(&locator.select(a, &[]));
        locator.select(x, &[Parent::new(a, true)]);
        locator.remove_entry(&a);
        assert!(Arc::ptr_eq(
            &locator.select(a, &[]),
            &original.upgrade().unwrap(),
        ));
        locator.remove_entry(&x);
        locator.remove_entry(&a);
        assert!(locator.graphs.is_empty());
        assert!(locator.keys.is_empty());
        assert!(original.upgrade().is_none());
    }
}
