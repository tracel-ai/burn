//! Segment dependency DAG with lifetime hazard verification and layout hints: [`FusionGraph`].

use super::{GraphHazardError, GraphRegion, LayoutHint, RegionId};
use burn_ir::{OperationIr, TensorId, TensorStatus};
use hashbrown::{HashMap, HashSet};
use std::cmp::Reverse;
use std::collections::BinaryHeap;

/// Lowered execution step emitted by [`FusionGraph::lower`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LoweredStep<P> {
    /// A fused region covering `node_indices` with backend payload `payload`.
    Region {
        id: RegionId,
        node_indices: Vec<usize>,
        payload: P,
    },
    /// A single unfused operation at stream index `node_index`.
    Unfused { node_index: usize },
}

/// Per-operation resource summary extracted from [`OperationIr`].
#[derive(Debug, Clone)]
struct OpResources {
    produced: Vec<TensorId>,
    read: Vec<TensorId>,
    freed: Vec<TensorId>,
}

impl OpResources {
    fn from_op(op: &OperationIr) -> Self {
        let mut produced = Vec::new();
        let mut read = Vec::new();
        let mut freed = Vec::new();
        for tensor in op.nodes() {
            match tensor.status {
                TensorStatus::NotInit => produced.push(tensor.id),
                TensorStatus::ReadOnly => read.push(tensor.id),
                TensorStatus::ReadWrite => {
                    read.push(tensor.id);
                    freed.push(tensor.id);
                }
            }
        }
        Self {
            produced,
            read,
            freed,
        }
    }
}

/// Segment dependency DAG tracking fused regions, `ReadWrite` lifetime hazards, and layout hints.
pub struct FusionGraph<P> {
    operations: Vec<OperationIr>,
    resources: Vec<OpResources>,
    /// Direct read-after-write edges: `raw_deps[i]` holds nodes that produce a tensor read by `i`.
    raw_deps: Vec<Vec<usize>>,
    regions: Vec<GraphRegion<P>>,
    node_to_region: Vec<Option<RegionId>>,
    layout_hints: HashMap<TensorId, LayoutHint>,
}

impl<P> FusionGraph<P> {
    /// Build a segment dependency DAG from a causal slice of `operations`.
    pub fn new(operations: &[OperationIr]) -> Self {
        let operations = operations.to_vec();
        let resources: Vec<OpResources> = operations.iter().map(OpResources::from_op).collect();
        let n = operations.len();

        let mut producer_of: HashMap<TensorId, usize> = HashMap::new();
        let mut raw_deps = vec![Vec::new(); n];
        for (idx, res) in resources.iter().enumerate() {
            for &tid in &res.read {
                if let Some(&prod) = producer_of.get(&tid)
                    && prod != idx
                    && !raw_deps[idx].contains(&prod)
                {
                    raw_deps[idx].push(prod);
                }
            }
            for &tid in &res.produced {
                producer_of.insert(tid, idx);
            }
        }

        Self {
            operations,
            resources,
            raw_deps,
            regions: Vec::new(),
            node_to_region: vec![None; n],
            layout_hints: HashMap::new(),
        }
    }

    /// Read-only view of the segment's operations in original arrival order.
    pub fn operations(&self) -> &[OperationIr] {
        &self.operations
    }

    /// Read-only view of all currently formed fused regions.
    pub fn regions(&self) -> &[GraphRegion<P>] {
        &self.regions
    }

    /// Region owning `node_index`, or `None` if still unfused.
    pub fn region_of(&self, node_index: usize) -> Option<RegionId> {
        self.node_to_region.get(node_index).copied().flatten()
    }

    /// Preferred layout hint recorded for `tensor_id`, if any.
    pub fn layout_hint(&self, tensor_id: TensorId) -> Option<&LayoutHint> {
        self.layout_hints.get(&tensor_id)
    }

    /// Attach or update a preferred [`LayoutHint`] for `tensor_id`.
    pub fn set_layout_hint(&mut self, tensor_id: TensorId, hint: LayoutHint) {
        self.layout_hints.insert(tensor_id, hint);
    }

    /// Check whether contracting `nodes` into one fused region is valid and hazard-free.
    ///
    /// # Errors
    ///
    /// - [`GraphHazardError::NodeOutOfBounds`] if `nodes` is empty or contains an index `>= len`.
    /// - [`GraphHazardError::DuplicateNode`] if `nodes` contains duplicates or a node already
    ///   belonging to an existing region.
    /// - [`GraphHazardError::Cycle`] if contracting `nodes` creates a read-after-write cycle.
    /// - [`GraphHazardError::LifetimeViolation`] if contracting `nodes` violates any `ReadWrite`
    ///   tensor lifetime.
    pub fn can_fuse_nodes(&self, nodes: &[usize]) -> Result<(), GraphHazardError> {
        let sorted = self.validate_candidate_set(nodes)?;
        let _order = self.compute_quotient_order(Some(&sorted))?;
        Ok(())
    }

    /// Contract `nodes` into one fused region carrying `payload`.
    ///
    /// Leaves the graph completely unchanged on error.
    ///
    /// # Errors
    ///
    /// Same preconditions and hazard checks as [`can_fuse_nodes`](Self::can_fuse_nodes).
    pub fn fuse_region(
        &mut self,
        nodes: Vec<usize>,
        payload: P,
    ) -> Result<RegionId, GraphHazardError> {
        let sorted = self.validate_candidate_set(&nodes)?;
        let _order = self.compute_quotient_order(Some(&sorted))?;

        let id = RegionId {
            index: self.regions.len(),
        };
        for &node in &sorted {
            self.node_to_region[node] = Some(id);
        }
        self.regions.push(GraphRegion {
            id,
            node_indices: sorted,
            payload,
        });
        Ok(id)
    }

    /// Lower the graph into a hazard-free topological sequence of fused regions and unfused
    /// operations covering every operation in `0..operations().len()` exactly once.
    pub fn lower(&self) -> Vec<LoweredStep<P>>
    where
        P: Clone,
    {
        let (groups, order) = self
            .compute_quotient_order(None)
            .expect("accepted FusionGraph regions should always remain acyclic and hazard-free");
        order
            .into_iter()
            .map(|group_idx| match &groups[group_idx] {
                GroupKind::Region(id) => {
                    let region = &self.regions[id.index];
                    LoweredStep::Region {
                        id: *id,
                        node_indices: region.node_indices.clone(),
                        payload: region.payload.clone(),
                    }
                }
                GroupKind::Single(node_index) => LoweredStep::Unfused {
                    node_index: *node_index,
                },
                GroupKind::Candidate => {
                    unreachable!("lower passes no candidate group")
                }
            })
            .collect()
    }

    fn validate_candidate_set(&self, nodes: &[usize]) -> Result<Vec<usize>, GraphHazardError> {
        if nodes.is_empty() {
            return Err(GraphHazardError::NodeOutOfBounds);
        }
        let n = self.operations.len();
        let mut sorted = nodes.to_vec();
        sorted.sort_unstable();
        for &idx in &sorted {
            if idx >= n {
                return Err(GraphHazardError::NodeOutOfBounds);
            }
            if self.node_to_region[idx].is_some() {
                return Err(GraphHazardError::DuplicateNode);
            }
        }
        for pair in sorted.windows(2) {
            if pair[0] == pair[1] {
                return Err(GraphHazardError::DuplicateNode);
            }
        }
        Ok(sorted)
    }

    /// Build the quotient super-node graph (optionally including a candidate contraction),
    /// verify RAW acyclicity, and verify `ReadWrite` lifetime safety along the linearized order.
    fn compute_quotient_order(
        &self,
        candidate: Option<&[usize]>,
    ) -> Result<(Vec<GroupKind>, Vec<usize>), GraphHazardError> {
        let n = self.operations.len();
        let mut groups: Vec<GroupKind> = Vec::new();
        let mut group_members: Vec<Vec<usize>> = Vec::new();
        let mut node_group = vec![usize::MAX; n];

        for region in &self.regions {
            let g = groups.len();
            groups.push(GroupKind::Region(region.id));
            group_members.push(region.node_indices.clone());
            for &node in &region.node_indices {
                node_group[node] = g;
            }
        }

        if let Some(cand) = candidate {
            let g = groups.len();
            groups.push(GroupKind::Candidate);
            group_members.push(cand.to_vec());
            for &node in cand {
                node_group[node] = g;
            }
        }

        for (node, slot) in node_group.iter_mut().enumerate() {
            if *slot == usize::MAX {
                let g = groups.len();
                *slot = g;
                groups.push(GroupKind::Single(node));
                group_members.push(vec![node]);
            }
        }

        let g_count = groups.len();
        let positions: Vec<usize> = group_members
            .iter()
            .map(|m| m.iter().copied().min().unwrap_or(0))
            .collect();

        // Build RAW quotient edges.
        let mut raw_in = vec![HashSet::<usize>::new(); g_count];
        let mut raw_out = vec![Vec::<usize>::new(); g_count];
        for (dst, deps) in self.raw_deps.iter().enumerate() {
            let dst_g = node_group[dst];
            for &src in deps {
                let src_g = node_group[src];
                if src_g != dst_g && raw_in[dst_g].insert(src_g) {
                    raw_out[src_g].push(dst_g);
                }
            }
        }

        // 1. Check RAW acyclicity first.
        let raw_order =
            topo_sort(g_count, &raw_in, &raw_out, &positions).ok_or(GraphHazardError::Cycle)?;

        // 2. Also build WAR edges (reader -> freer) to see if a valid lifetime-preserving order
        //    exists without violating ReadWrite lifetimes.
        let mut full_in = raw_in;
        let mut full_out = raw_out;
        let mut readers_of: HashMap<TensorId, Vec<usize>> = HashMap::new();
        for (idx, res) in self.resources.iter().enumerate() {
            for &tid in &res.read {
                readers_of.entry(tid).or_default().push(idx);
            }
        }
        for (freer_idx, res) in self.resources.iter().enumerate() {
            let freer_g = node_group[freer_idx];
            for &tid in &res.freed {
                if let Some(readers) = readers_of.get(&tid) {
                    for &reader_idx in readers {
                        let reader_g = node_group[reader_idx];
                        if reader_g != freer_g && full_in[freer_g].insert(reader_g) {
                            full_out[reader_g].push(freer_g);
                        }
                    }
                }
            }
        }

        // If RAW was acyclic but adding WAR edges creates a cycle, the contraction violates a
        // ReadWrite lifetime (a reader must run before a freer that was merged with the producer).
        let order = topo_sort(g_count, &full_in, &full_out, &positions)
            .ok_or(GraphHazardError::LifetimeViolation)?;

        // 3. Double-check exact lifetime simulation along the chosen order (including intra-group
        //    causal execution order).
        let _ = raw_order;
        if !self.verify_lifetimes(&group_members, &order) {
            return Err(GraphHazardError::LifetimeViolation);
        }

        Ok((groups, order))
    }

    fn verify_lifetimes(&self, group_members: &[Vec<usize>], order: &[usize]) -> bool {
        let mut produced_in_segment: HashSet<TensorId> = HashSet::new();
        for res in &self.resources {
            produced_in_segment.extend(res.produced.iter().copied());
        }

        let mut alive: HashSet<TensorId> = HashSet::new();
        let mut dead: HashSet<TensorId> = HashSet::new();

        for &g in order {
            for &node in &group_members[g] {
                let res = &self.resources[node];
                for &tid in &res.read {
                    if dead.contains(&tid) {
                        return false;
                    }
                    if !alive.contains(&tid) {
                        if produced_in_segment.contains(&tid) {
                            return false;
                        }
                        alive.insert(tid);
                    }
                }
                for &tid in &res.freed {
                    alive.remove(&tid);
                    dead.insert(tid);
                }
                for &tid in &res.produced {
                    dead.remove(&tid);
                    alive.insert(tid);
                }
            }
        }
        true
    }
}

enum GroupKind {
    Region(RegionId),
    Single(usize),
    Candidate,
}

fn topo_sort(
    count: usize,
    in_edges: &[HashSet<usize>],
    out_edges: &[Vec<usize>],
    positions: &[usize],
) -> Option<Vec<usize>> {
    let mut pending: Vec<usize> = in_edges.iter().map(HashSet::len).collect();
    let mut ready: BinaryHeap<Reverse<(usize, usize)>> = (0..count)
        .filter(|&i| pending[i] == 0)
        .map(|i| Reverse((positions[i], i)))
        .collect();

    let mut order = Vec::with_capacity(count);
    while let Some(Reverse((_, g))) = ready.pop() {
        order.push(g);
        for &dep in &out_edges[g] {
            pending[dep] -= 1;
            if pending[dep] == 0 {
                ready.push(Reverse((positions[dep], dep)));
            }
        }
    }
    (order.len() == count).then_some(order)
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn_ir::{FloatOperationIr, NumericOperationIr, TensorIr, UnaryOpIr};
    use burn_std::{DType, Shape};

    fn tensor(id: u64, status: TensorStatus) -> TensorIr {
        TensorIr {
            id: TensorId::new(id),
            shape: Shape::from([4, 8]),
            status,
            dtype: DType::F32,
        }
    }

    fn unary(input: TensorIr, out: TensorIr) -> OperationIr {
        OperationIr::Float(DType::F32, FloatOperationIr::Exp(UnaryOpIr { input, out }))
    }

    fn add_op(lhs: TensorIr, rhs: TensorIr, out: TensorIr) -> OperationIr {
        OperationIr::NumericFloat(
            DType::F32,
            NumericOperationIr::Add(burn_ir::BinaryOpIr { lhs, rhs, out }),
        )
    }

    #[test]
    fn fusion_graph_rejects_cyclic_region() {
        // Chain: op0 (x -> a), op1 (a -> b), op2 (b -> c).
        // Fusing {0, 2} leaves op1 between them -> cycle {0,2} -> 1 -> {0,2}.
        let ops = vec![
            unary(
                tensor(1, TensorStatus::ReadOnly),
                tensor(2, TensorStatus::NotInit),
            ),
            unary(
                tensor(2, TensorStatus::ReadOnly),
                tensor(3, TensorStatus::NotInit),
            ),
            unary(
                tensor(3, TensorStatus::ReadOnly),
                tensor(4, TensorStatus::NotInit),
            ),
        ];
        let mut graph: FusionGraph<&'static str> = FusionGraph::new(&ops);
        let err = graph.fuse_region(vec![0, 2], "bad").unwrap_err();
        assert_eq!(err, GraphHazardError::Cycle);
        assert!(graph.regions().is_empty());
        assert_eq!(graph.region_of(0), None);
        assert_eq!(graph.region_of(2), None);
    }

    #[test]
    fn fusion_graph_rejects_read_after_free() {
        // op0 produces t2; op1 reads t2 (ReadOnly); op2 reads & frees t2 (ReadWrite).
        // Fusing {0, 2} frees t2 inside {0, 2} before op1 can read it -> LifetimeViolation.
        let ops = vec![
            unary(
                tensor(1, TensorStatus::ReadOnly),
                tensor(2, TensorStatus::NotInit),
            ),
            unary(
                tensor(2, TensorStatus::ReadOnly),
                tensor(3, TensorStatus::NotInit),
            ),
            unary(
                tensor(2, TensorStatus::ReadWrite),
                tensor(4, TensorStatus::NotInit),
            ),
        ];
        let mut graph: FusionGraph<&'static str> = FusionGraph::new(&ops);
        let err = graph.fuse_region(vec![0, 2], "bad_lifetime").unwrap_err();
        assert_eq!(err, GraphHazardError::LifetimeViolation);
        assert!(graph.regions().is_empty());

        // Including op1 inside {0, 1, 2} preserves internal order 0 -> 1 -> 2 and succeeds.
        let region = graph.fuse_region(vec![0, 1, 2], "valid").unwrap();
        assert_eq!(region, RegionId { index: 0 });
    }

    #[test]
    fn fusion_graph_lower_preserves_all_ops() {
        // op0: t1 -> t2
        // op1: t2 -> t3
        // op2: t3 + t4 -> t5
        // op3: t5 -> t6
        let ops = vec![
            unary(
                tensor(1, TensorStatus::ReadOnly),
                tensor(2, TensorStatus::NotInit),
            ),
            unary(
                tensor(2, TensorStatus::ReadWrite),
                tensor(3, TensorStatus::NotInit),
            ),
            add_op(
                tensor(3, TensorStatus::ReadWrite),
                tensor(4, TensorStatus::ReadOnly),
                tensor(5, TensorStatus::NotInit),
            ),
            unary(
                tensor(5, TensorStatus::ReadWrite),
                tensor(6, TensorStatus::NotInit),
            ),
        ];
        let mut graph: FusionGraph<&'static str> = FusionGraph::new(&ops);
        graph.fuse_region(vec![0, 1], "first").unwrap();
        graph.fuse_region(vec![3], "tail").unwrap();

        let lowered = graph.lower();
        let mut covered = Vec::new();
        for step in &lowered {
            match step {
                LoweredStep::Region { node_indices, .. } => covered.extend(node_indices),
                LoweredStep::Unfused { node_index } => covered.push(*node_index),
            }
        }
        assert_eq!(covered, vec![0, 1, 2, 3]);
    }
}
