//! Log-likelihood computation for indel models expressed as pair transducers.
//!
//! Given an [ancestral alignment](crate::alignment::AncestralAlignment), all
//! internal sequences are observed, so the tree likelihood factorises over the
//! edges:
//!
//! ```text
//! ln P(alignment, tree) = ln P(root) + sum_edges ln P(child | parent, t_edge)
//! ```
//!
//! Every edge conditional is the score of the transducer built by the model for
//! that edge's branch length, evaluated over the (both-gap removed) pairwise
//! alignment columns.

use std::cell::RefCell;

use fixedbitset::FixedBitSet;
use lazy_static::lazy_static;
use nalgebra::DVector;

use crate::alignment::{AncestralAlignment, Mapping};
use crate::evolutionary_models::FreqVector;
use crate::likelihood::{ModelSearchCost, ParamRange, TreeSearchCost};
use crate::phylo_info::PhyloInfo;
use crate::transducer::{
    ln_block_path_score, ln_prior_from_blocks, EdgeMachine, PairBlock, PairState, PresenceBlocks,
    ReestimateResult, Reestimator, SetReestimateResult, Transducer, TransducerParams,
    MAX_SET_NODES, MAX_SET_STATE_BITS,
};
use crate::tree::NodeIdx;
use crate::tree::NodeIdx::{Internal, Leaf};
use crate::tree::{sorted_children, topology_update_path, Tree};
use crate::Result;

lazy_static! {
    static ref DUMMY_FREQS: DVector<f64> = DVector::<f64>::zeros(0);
}

/// Cached temporary values for [`TransducerIndelCost`].
///
/// All values are indexed by node, where the entry for a node describes the edge
/// above it (the root has no edge, so its entry is unused).
///
/// Three validity sets keep the caches independent:
/// - `machines_valid` depends only on the model parameters and branch lengths,
///   so re-estimating a sequence keeps the machine cache intact;
/// - `blocks_valid` / `prior_blocks_valid` depend only on the MSA mappings, so
///   parameter and branch-length changes reuse the cached block structures;
/// - `ln_edge_valid` additionally depends on the edge score inputs (MSA, params,
///   blen), so sequence changes invalidate it.
#[derive(Clone, Debug)]
pub struct TransducerModelInfo {
    /// The edge machine built for the branch above each node (cached because
    /// e.g. finite-state continuous-time models may need ODE integration).
    machines: Vec<Option<EdgeMachine>>,
    /// Whether the cached machine for a node is current (params + branch length).
    machines_valid: FixedBitSet,
    /// Run-length encoded pairwise alignment blocks of the edge above each node.
    edge_blocks: Vec<Option<Vec<PairBlock>>>,
    /// Whether the cached pairwise block structure for a node is current (MSA only).
    blocks_valid: FixedBitSet,
    /// Run-length encoded presence pattern of each node, for prior evaluation.
    prior_blocks: Vec<Option<PresenceBlocks>>,
    /// Whether the cached presence blocks of a node are current (MSA only).
    prior_blocks_valid: FixedBitSet,
    /// Log conditional `P(child | parent)` of the edge above each node.
    ln_edge: Vec<f64>,
    /// Whether the cached edge score for a node is current (MSA + params + blen).
    ln_edge_valid: FixedBitSet,
}

impl TransducerModelInfo {
    fn new<AA: AncestralAlignment>(phylo: &PhyloInfo<AA>) -> Self {
        let n_nodes = phylo.tree.len();
        TransducerModelInfo {
            machines: vec![None; n_nodes],
            machines_valid: FixedBitSet::with_capacity(n_nodes),
            edge_blocks: vec![None; n_nodes],
            blocks_valid: FixedBitSet::with_capacity(n_nodes),
            prior_blocks: vec![None; n_nodes],
            prior_blocks_valid: FixedBitSet::with_capacity(n_nodes),
            ln_edge: vec![0.0; n_nodes],
            ln_edge_valid: FixedBitSet::with_capacity(n_nodes),
        }
    }

    /// Marks the edge scores that can change when `node`'s sequence changes: the
    /// edge above `node` and the edges to `node`'s children. All other edges only
    /// depend on their own (unchanged) endpoints and stay valid.
    pub(super) fn invalidate_incident(&mut self, node: &NodeIdx, children: &[NodeIdx]) {
        let node_id = usize::from(node);
        self.ln_edge_valid.set(node_id, false);
        self.blocks_valid.set(node_id, false);
        self.prior_blocks_valid.set(node_id, false);
        for child in children {
            let child_id = usize::from(child);
            self.ln_edge_valid.set(child_id, false);
            self.blocks_valid.set(child_id, false);
        }
    }

    /// Builds and caches the pairwise state blocks of the edge above `child` if
    /// they are not current yet.
    fn ensure_edge_blocks<AA: AncestralAlignment>(
        &mut self,
        phylo: &PhyloInfo<AA>,
        child: &NodeIdx,
    ) {
        let child_id = usize::from(child);
        if self.blocks_valid[child_id] {
            return;
        }
        let parent = phylo
            .tree
            .parent(child)
            .expect("only the root has no parent");
        let blocks = pair_blocks(mapping(phylo, &parent), mapping(phylo, child));
        self.edge_blocks[child_id] = Some(blocks);
        self.blocks_valid.set(child_id, true);
    }

    /// Builds and caches the presence blocks of `node` if they are not current
    /// yet.
    fn ensure_prior_blocks<AA: AncestralAlignment>(
        &mut self,
        phylo: &PhyloInfo<AA>,
        node: &NodeIdx,
    ) {
        let node_id = usize::from(node);
        if self.prior_blocks_valid[node_id] {
            return;
        }
        let blocks = PresenceBlocks::from_mapping(mapping(phylo, node));
        self.prior_blocks[node_id] = Some(blocks);
        self.prior_blocks_valid.set(node_id, true);
    }

    /// Returns the `(node, machine)` pairs needed to re-estimate `nodes`, reusing
    /// cached machines and building (and caching) the missing ones.
    ///
    /// A key is the child of the edge it describes, because that edge uses the
    /// child's branch length. For a set of nodes this is the union of the edges
    /// above each node and the edges to their children.
    pub(super) fn machines_for_set<T: Transducer, AA: AncestralAlignment>(
        &mut self,
        phylo: &PhyloInfo<AA>,
        model: &T,
        nodes: &[NodeIdx],
    ) -> Vec<(NodeIdx, EdgeMachine)> {
        model.prepare_max_time(max_tree_blen(&phylo.tree));
        let mut keys: Vec<NodeIdx> = Vec::new();
        for node in nodes {
            if node != &phylo.tree.root && !keys.contains(node) {
                keys.push(*node);
            }
            for child in phylo.tree.children(node) {
                if !keys.contains(child) {
                    keys.push(*child);
                }
            }
        }
        keys.sort_unstable();
        keys.dedup();

        keys.into_iter()
            .map(|key| {
                let key_id = usize::from(key);
                if !self.machines_valid[key_id] {
                    self.machines[key_id] = Some(model.edge_machine(phylo.tree.node(&key).blen));
                    self.machines_valid.set(key_id, true);
                }
                (
                    key,
                    self.machines[key_id]
                        .clone()
                        .expect("machine was built above"),
                )
            })
            .collect()
    }
}

/// Computes the ln likelihood of an [ancestral alignment](`AncestralAlignment`)
/// and tree under a [`Transducer`], i.e., as a product of per-edge
/// conditional pair-transducer scores (no substitutions).
#[derive(Debug)]
pub struct TransducerIndelCost<T: Transducer, AA: AncestralAlignment> {
    pub(super) model: T,
    pub(super) phylo: PhyloInfo<AA>,
    pub(super) info: RefCell<TransducerModelInfo>,
}

impl<T: Transducer, AA: AncestralAlignment + Clone> Clone for TransducerIndelCost<T, AA> {
    fn clone(&self) -> Self {
        TransducerIndelCost {
            model: self.model.clone(),
            phylo: self.phylo.clone(),
            info: RefCell::new(self.info.borrow().clone()),
        }
    }
}

impl<T: Transducer, AA: AncestralAlignment> std::fmt::Display for TransducerIndelCost<T, AA> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.model)
    }
}

impl<T: Transducer, AA: AncestralAlignment> TransducerIndelCost<T, AA> {
    /// Returns a reference to the phylo info (tree and ancestral alignment).
    pub fn phylo(&self) -> &PhyloInfo<AA> {
        &self.phylo
    }

    /// Returns the model.
    pub fn model(&self) -> &T {
        &self.model
    }

    fn set_node(&self, node: &NodeIdx) {
        let node_id = usize::from(node);
        if self.info.borrow().ln_edge_valid[node_id] {
            return;
        }
        if node == &self.phylo.tree.root {
            self.info.borrow_mut().ln_edge_valid.set(node_id, true);
            return;
        }
        let parent = self
            .phylo
            .tree
            .parent(node)
            .expect("only the root has no parent");
        let parent_id = usize::from(parent);

        let mut info = self.info.borrow_mut();
        info.ensure_edge_blocks(&self.phylo, node);
        info.ensure_prior_blocks(&self.phylo, &parent);
        if !info.machines_valid[node_id] {
            info.machines[node_id] = Some(self.model.edge_machine(self.phylo.tree.node(node).blen));
            info.machines_valid.set(node_id, true);
        }
        let ln_edge = {
            let machine = info.machines[node_id]
                .as_ref()
                .expect("the machine was built above");
            let blocks = info.edge_blocks[node_id]
                .as_deref()
                .expect("the edge blocks were built above");
            let parent_blocks = info.prior_blocks[parent_id]
                .as_ref()
                .expect("the parent prior blocks were built above");
            ln_block_path_score(machine, blocks)
                - ln_prior_from_blocks(
                    self.model.parent_prior(),
                    parent_blocks,
                    self.model.params(),
                )
        };
        info.ln_edge[node_id] = ln_edge;
        info.ln_edge_valid.set(node_id, true);
    }

    /// Computes the ln likelihood by summing the root prior and every edge
    /// conditional, recomputing any invalidated temporary values.
    pub fn logl(&self) -> f64 {
        self.model.prepare_max_time(max_tree_blen(&self.phylo.tree));
        for node in self.phylo.tree.postorder() {
            self.set_node(node);
        }
        let root = self.phylo.tree.root;
        let root_prior = {
            let mut info = self.info.borrow_mut();
            info.ensure_prior_blocks(&self.phylo, &root);
            let root_blocks = info.prior_blocks[usize::from(root)]
                .as_ref()
                .expect("the root prior blocks were built above");
            ln_prior_from_blocks(self.model.root_prior(), root_blocks, self.model.params())
        };
        let info = self.info.borrow();
        root_prior + info.ln_edge.iter().sum::<f64>()
    }

    /// Re-estimates the ancestral sequence at `node` by Viterbi over the
    /// alignment columns, using the single-node transducer DP.
    ///
    /// The returned log-likelihood is the conditional objective of `node`'s
    /// incident edges (root prior plus the edges to the parent and children),
    /// not the full tree log-likelihood. The MSA is updated in place and the
    /// per-edge cache is invalidated.
    pub fn reestimate_node(&mut self, node: &NodeIdx) -> Result<ReestimateResult> {
        Reestimator::new(self).reestimate(node)
    }

    /// Re-estimates the ancestral sequences of `nodes` jointly by Viterbi over
    /// the alignment columns, holding every other sequence fixed.
    ///
    /// The returned log-likelihood is the part of the tree log-likelihood that
    /// depends on `nodes`. The MSA is updated in place and only the incident edge
    /// scores are invalidated.
    pub fn reestimate_nodes(&mut self, nodes: &[NodeIdx]) -> Result<SetReestimateResult> {
        Reestimator::new(self).reestimate_nodes(nodes)
    }

    /// Re-estimates the adjacent nodes `v1` and `v2` jointly.
    pub fn reestimate_pair(&mut self, v1: &NodeIdx, v2: &NodeIdx) -> Result<SetReestimateResult> {
        Reestimator::new(self).reestimate_pair(v1, v2)
    }
}

/// Returns the maximum branch length among all non-root nodes in `tree`.
fn max_tree_blen(tree: &Tree) -> f64 {
    tree.iter()
        .filter(|node| node.idx != tree.root)
        .map(|node| node.blen)
        .fold(0.0, f64::max)
}

/// Returns the mapping of `node` (its ancestral mapping for internal nodes, its
/// leaf mapping otherwise).
pub(crate) fn mapping<'a, AA: AncestralAlignment>(
    phylo: &'a PhyloInfo<AA>,
    node: &NodeIdx,
) -> &'a Mapping {
    match node {
        Internal(_) => phylo.msa.ancestral_map(node),
        Leaf(_) => phylo.msa.leaf_map(node),
    }
}

/// Projects the two mappings onto the edge `parent -> child`, returning
/// run-length encoded [`PairState`] blocks and dropping both-gap columns.
fn pair_blocks(parent: &Mapping, child: &Mapping) -> Vec<PairBlock> {
    let mut blocks: Vec<PairBlock> = Vec::new();
    for (parent, child) in parent.iter().zip(child) {
        let Some(state) = PairState::from_presence(parent.is_some(), child.is_some()) else {
            continue;
        };
        match blocks.last_mut() {
            Some(last) if last.state == state => last.len += 1,
            _ => blocks.push(PairBlock { state, len: 1 }),
        }
    }
    blocks
}

impl<T: Transducer, AA: AncestralAlignment> ModelSearchCost for TransducerIndelCost<T, AA> {
    fn cost(&self) -> f64 {
        self.logl()
    }

    fn param_count(&self) -> usize {
        self.model.params().as_slice().len()
    }

    fn param(&self, param: usize) -> f64 {
        self.model.params().as_slice()[param]
    }

    fn set_param(&mut self, param: usize, value: f64) {
        self.model.params_mut().set(param, value);
        let mut info = self.info.borrow_mut();
        info.ln_edge_valid.clear();
        info.machines_valid.clear();
    }

    fn param_range(&self, param: usize) -> ParamRange {
        self.model.params().range(param)
    }

    fn set_freqs(&mut self, _: FreqVector) -> crate::Result<()> {
        Ok(())
    }

    fn empirical_freqs(&self) -> FreqVector {
        self.phylo.freqs()
    }

    fn freqs(&self) -> &FreqVector {
        &DUMMY_FREQS
    }
}

impl<T: Transducer, AA: AncestralAlignment> TreeSearchCost for TransducerIndelCost<T, AA> {
    fn cost(&self) -> f64 {
        self.logl()
    }

    fn update_tree(&mut self, tree: Tree) {
        if self.phylo.tree.len() != tree.len() || self.phylo.tree.root != tree.root {
            panic!(
                "tree update changed the node set or root; only topology moves preserving \
                 both are supported"
            );
        }

        let old_tree = &self.phylo.tree;
        let topology_changed = old_tree.iter().any(|node| {
            node.parent != tree.node(&node.idx).parent
                || sorted_children(old_tree, &node.idx) != sorted_children(&tree, &node.idx)
        });

        let reestimation_path = if topology_changed {
            let path = topology_update_path(old_tree, &tree);
            if path.len() > MAX_SET_NODES {
                panic!(
                    "tree update requires re-estimating {} nodes on the \
                     prune_par-prune_grandparent path, but joint re-estimation supports \
                     at most {MAX_SET_NODES} nodes",
                    path.len()
                );
            }
            let state_bits = reestimation_state_bits(&tree, &self.model, &path);
            if state_bits > MAX_SET_STATE_BITS {
                panic!(
                    "tree update requires a re-estimation state space of {state_bits} bits \
                     on the prune_par-prune_grandparent path, but at most \
                     {MAX_SET_STATE_BITS} bits are supported"
                );
            }
            Some(path)
        } else {
            None
        };

        {
            let mut info = self.info.borrow_mut();
            for node in old_tree.iter() {
                let new_node = tree.node(&node.idx);
                let idx = usize::from(node.idx);
                let children_changed =
                    sorted_children(old_tree, &node.idx) != sorted_children(&tree, &node.idx);
                if node.blen != new_node.blen {
                    info.machines_valid.set(idx, false);
                }
                if node.parent != new_node.parent || node.blen != new_node.blen || children_changed
                {
                    info.ln_edge_valid.set(idx, false);
                }
                if node.parent != new_node.parent || children_changed {
                    info.blocks_valid.set(idx, false);
                    for child in old_tree
                        .children(&node.idx)
                        .iter()
                        .chain(tree.children(&node.idx))
                    {
                        let child_id = usize::from(*child);
                        info.ln_edge_valid.set(child_id, false);
                        info.blocks_valid.set(child_id, false);
                    }
                }
            }
        }

        self.phylo.tree = tree;
        self.phylo.tree.clean();

        if let Some(path) = reestimation_path {
            self.reestimate_nodes(&path)
                .expect("joint re-estimation after a tree move should succeed");
        }
    }

    fn tree(&self) -> &Tree {
        &self.phylo.tree
    }
}

/// Number of bits the re-estimation Viterbi state needs for `nodes` on `tree`.
fn reestimation_state_bits<T: Transducer>(tree: &Tree, model: &T, nodes: &[NodeIdx]) -> usize {
    let mut edge_children: Vec<NodeIdx> = Vec::new();
    for node in nodes {
        if node != &tree.root && !edge_children.contains(node) {
            edge_children.push(*node);
        }
        for child in tree.children(node) {
            if !edge_children.contains(child) {
                edge_children.push(*child);
            }
        }
    }
    let mut bits = 2 * edge_children.len();
    for node in nodes {
        if node == &tree.root {
            bits += model.root_context_bits();
        }
        bits += model.parent_context_bits();
    }
    bits
}

/// Builder for [`TransducerIndelCost`].
pub struct TransducerIndelCostBuilder<T: Transducer, AA: AncestralAlignment> {
    model: T,
    phylo: PhyloInfo<AA>,
}

impl<T: Transducer, AA: AncestralAlignment> TransducerIndelCostBuilder<T, AA> {
    pub fn new(model: T, phylo: PhyloInfo<AA>) -> Self {
        Self { model, phylo }
    }

    pub fn build(self) -> TransducerIndelCost<T, AA> {
        let info = TransducerModelInfo::new(&self.phylo);
        TransducerIndelCost {
            model: self.model,
            phylo: self.phylo,
            info: RefCell::new(info),
        }
    }
}

#[cfg(test)]
#[cfg_attr(coverage, coverage(off))]
mod private_tests {
    use std::num::NonZeroUsize;

    use approx::assert_relative_eq;

    use super::*;
    use crate::alignment::{AncestralAlignment, Sequences, MASA};
    use crate::evolutionary_models::FrequencyOptimisation;
    use crate::likelihood::ModelSearchCost;
    use crate::optimisers::{BranchOptimiser, ModelOptimiser, StopCondition};
    use crate::phylo_info::PhyloInfo;
    use crate::tkf_model::transducer::{MyTKFTransducer, Tkf92Alifritz};
    use crate::{record_wo_desc as record, tree};

    fn test_phylo() -> PhyloInfo<MASA> {
        let tree = tree!("((A0:1.0,B1:1.0)I1:1.0);");
        let seqs = Sequences::new_unchecked(vec![
            record!("A0", b"AAB---D"),
            record!("B1", b"-ARAAAW"),
            record!("I1", b"AAA---A"),
        ]);
        MASA::from_aligned_with_ancestral(seqs, tree).unwrap()
    }

    /// Tree with non-root internal nodes, for tree-move tests.
    fn nni_test_phylo() -> PhyloInfo<MASA> {
        let tree = tree!("(((A:1.0,B:1.0)I1:1.0,C:1.0)I2:1.0,D:1.0)R;");
        let seqs = Sequences::new_unchecked(vec![
            record!("R", b"-AA-"),
            record!("I2", b"AAAA"),
            record!("I1", b"AAAA"),
            record!("A", b"A-A-"),
            record!("B", b"-AA-"),
            record!("C", b"AA--"),
            record!("D", b"-A-A"),
        ]);
        MASA::from_aligned_with_ancestral(seqs, tree).unwrap()
    }

    /// Dollo-valid alignment on a tree with enough depth for an rSPR move
    /// whose `prune_par`-to-`prune_grandparent` re-estimation path has four
    /// internal nodes.
    fn spr_test_phylo() -> PhyloInfo<MASA> {
        let tree = tree!("(((A:1.0,B:1.0)I1:1.0,C:1.0)I2:1.0,(D:1.0,E:1.0)I3:1.0)R;");
        let seqs = Sequences::new_unchecked(vec![
            record!("R", b"A--AA"),
            record!("I2", b"A---A"),
            record!("I3", b"A-AA-"),
            record!("I1", b"AA--A"),
            record!("A", b"AA--A"),
            record!("B", b"AA--A"),
            record!("C", b"A----"),
            record!("D", b"A-AA-"),
            record!("E", b"A-AA-"),
        ]);
        MASA::from_aligned_with_ancestral(seqs, tree).unwrap()
    }

    /// Caterpillar with `n_internal` internal nodes and a single all-present
    /// column, used to test the re-estimation path length guard.
    fn long_caterpillar_phylo(n_internal: usize) -> PhyloInfo<MASA> {
        let mut newick = "(L0:1.0,L1:1.0)I1".to_string();
        for index in 2..=n_internal {
            newick = format!("({newick}:1.0,L{index}:1.0)I{index}");
        }
        newick = format!("({newick}:1.0,L{}:1.0)R;", n_internal + 1);
        let tree = crate::tree::tree_parser::from_newick(&newick)
            .unwrap()
            .pop()
            .unwrap();
        let mut ids: Vec<String> = (0..=n_internal + 1)
            .map(|index| format!("L{index}"))
            .collect();
        ids.extend((1..=n_internal).map(|index| format!("I{index}")));
        ids.push("R".to_string());
        let seqs =
            Sequences::new_unchecked(ids.iter().map(|id| record!(id.as_str(), b"A")).collect());
        MASA::from_aligned_with_ancestral(seqs, tree).unwrap()
    }

    fn test_cost() -> TransducerIndelCost<MyTKFTransducer, MASA> {
        TransducerIndelCostBuilder::new(MyTKFTransducer::default(), test_phylo()).build()
    }

    #[test]
    fn logl_is_computed_and_finite() {
        let logl = test_cost().logl();
        assert!(logl.is_finite(), "logl = {logl}");
    }

    #[test]
    fn logl_is_stable_across_repeated_calls() {
        let cost = test_cost();
        let first = cost.logl();
        let second = cost.logl();
        assert_eq!(first, second);
    }

    #[test]
    fn parameter_change_invalidates_cached_values() {
        let mut cost = test_cost();
        let before = cost.logl();
        cost.set_param(2, 0.3);
        let after = cost.logl();
        assert!(after.is_finite());
        assert_ne!(before, after);
    }

    #[test]
    fn sequence_reestimation_keeps_the_machine_cache() {
        let mut cost = test_cost();
        cost.logl();
        let n_machines = cost.info.borrow().machines_valid.ones().count();
        assert!(n_machines > 0, "logl must populate the machine cache");

        // The MSA changes, the branch lengths and parameters do not.
        let internal = cost.phylo().tree.by_id("I1").idx;
        cost.reestimate_node(&internal).unwrap();
        assert_eq!(cost.info.borrow().ln_edge_valid.ones().count(), 0);
        assert_eq!(cost.info.borrow().machines_valid.ones().count(), n_machines);

        // Parameters affect the machines themselves.
        cost.set_param(2, 0.3);
        assert_eq!(cost.info.borrow().ln_edge_valid.ones().count(), 0);
        assert_eq!(cost.info.borrow().machines_valid.ones().count(), 0);
    }

    #[test]
    fn reestimation_only_invalidates_incident_edges() {
        let tree = tree!("(((A:1.0,B:1.0)I1:1.0,C:1.0)I2:1.0,D:1.0)R;");
        let seqs = Sequences::new_unchecked(vec![
            record!("R", b"-AA-"),
            record!("I2", b"AAAA"),
            record!("I1", b"AAAA"),
            record!("A", b"A-A-"),
            record!("B", b"-AA-"),
            record!("C", b"AA--"),
            record!("D", b"-A-A"),
        ]);
        let phylo = MASA::from_aligned_with_ancestral(seqs, tree).unwrap();
        let mut cost = TransducerIndelCostBuilder::new(MyTKFTransducer::default(), phylo).build();
        cost.logl();

        let i1 = cost.phylo().tree.by_id("I1").idx;
        cost.reestimate_node(&i1).unwrap();

        let id = |name: &str| usize::from(cost.phylo().tree.by_id(name).idx);
        let info = cost.info.borrow();
        // `I1` and its children `A`, `B` depend on `I1`'s sequence.
        for name in ["I1", "A", "B"] {
            assert!(!info.ln_edge_valid[id(name)], "{name} should be invalid");
        }
        // Everything else only depends on its own unchanged endpoints.
        for name in ["I2", "C", "D"] {
            assert!(info.ln_edge_valid[id(name)], "{name} should stay valid");
        }
    }

    #[test]
    fn nni_update_reestimates_the_moved_pair() {
        use approx::assert_relative_eq;

        use crate::likelihood::TreeSearchCost;
        use crate::optimisers::rooted_nni;

        let phylo = nni_test_phylo();
        let model = MyTKFTransducer::default();
        let mut cost = TransducerIndelCostBuilder::new(model.clone(), phylo).build();
        let before = cost.logl();

        // Swap `A` with `I1`'s sibling `C`; the dirty node is `I1` and the
        // re-estimated pair is `(I2, I1)`.
        let i1 = cost.phylo().tree.by_id("I1").idx;
        let a = cost.phylo().tree.by_id("A").idx;
        let new_tree = rooted_nni(&cost.phylo().tree, &i1, &a).unwrap();
        cost.update_tree(new_tree);

        let after = cost.logl();
        assert!(
            after >= before - 1e-8,
            "NNI update decreased the total logl: {before} -> {after}"
        );
        // The cached, partially invalidated cost agrees with a fresh one.
        let fresh = TransducerIndelCostBuilder::new(model, cost.phylo().clone()).build();
        assert_relative_eq!(after, fresh.logl(), epsilon = 1e-10);
    }

    #[test]
    fn nni_with_branch_length_change_rebuilds_the_edge_machine() {
        use approx::assert_relative_eq;

        use crate::likelihood::TreeSearchCost;
        use crate::optimisers::rooted_nni;

        let phylo = nni_test_phylo();
        let model = MyTKFTransducer::default();
        let mut cost = TransducerIndelCostBuilder::new(model.clone(), phylo).build();
        // Populate the machine cache at the original branch lengths.
        let _ = cost.logl();

        // Swap `A` with `I1`'s sibling `C` and additionally change `I1`'s branch
        // length, as the NNI optimiser does (it optimises the dirty node's edge).
        let i1 = cost.phylo().tree.by_id("I1").idx;
        let a = cost.phylo().tree.by_id("A").idx;
        let mut new_tree = rooted_nni(&cost.phylo().tree, &i1, &a).unwrap();
        new_tree.set_blen(&i1, 2.5);
        cost.update_tree(new_tree);

        // The cached machine for the dirty edge must have been rebuilt for the
        // new branch length, so the cached cost equals a from-scratch cost.
        let fresh = TransducerIndelCostBuilder::new(model, cost.phylo().clone()).build();
        assert_relative_eq!(cost.logl(), fresh.logl(), epsilon = 1e-10);
    }

    #[test]
    fn blen_update_rebuilds_only_the_changed_edge_machine() {
        use approx::assert_relative_eq;

        use crate::likelihood::TreeSearchCost;

        let phylo = nni_test_phylo();
        let model = MyTKFTransducer::default();
        let mut cost = TransducerIndelCostBuilder::new(model.clone(), phylo).build();
        let _ = cost.logl();

        let i1 = cost.phylo().tree.by_id("I1").idx;
        let mut tree = cost.phylo().tree.clone();
        tree.set_blen(&i1, 2.5);
        cost.update_tree(tree);

        // The dirty node's machine was invalidated and is rebuilt on demand.
        assert!(!cost.info.borrow().machines_valid.contains(usize::from(i1)));
        let fresh = TransducerIndelCostBuilder::new(model, cost.phylo().clone()).build();
        assert_relative_eq!(cost.logl(), fresh.logl(), epsilon = 1e-10);
    }

    #[test]
    fn rspr_update_reestimates_prune_par_to_prune_grandparent_path() {
        use approx::assert_relative_eq;

        use crate::likelihood::TreeSearchCost;
        use crate::optimisers::rooted_spr;

        for regraft_id in ["D", "I3"] {
            let phylo = spr_test_phylo();
            phylo.check_dollos_constraint().unwrap();
            let model = MyTKFTransducer::default();
            let mut cost = TransducerIndelCostBuilder::new(model.clone(), phylo).build();
            let _ = cost.logl();

            let prune = cost.phylo().tree.by_id("A").idx;
            let regraft = cost.phylo().tree.by_id(regraft_id).idx;
            let new_tree = rooted_spr(&cost.phylo().tree, &prune, &regraft).unwrap();
            cost.update_tree(new_tree);

            // Re-estimating the path from prune_par to prune_grandparent must
            // leave a Dollo-valid ancestral alignment.
            cost.phylo().check_dollos_constraint().unwrap();
            let after = cost.logl();
            assert!(after.is_finite(), "rSPR logl is not finite: {after}");
            let fresh = TransducerIndelCostBuilder::new(model, cost.phylo().clone()).build();
            assert_relative_eq!(after, fresh.logl(), epsilon = 1e-10);
        }
    }

    #[test]
    fn rspr_update_with_branch_length_change_rebuilds_the_edge_machine() {
        use approx::assert_relative_eq;

        use crate::likelihood::TreeSearchCost;
        use crate::optimisers::rooted_spr;

        let phylo = spr_test_phylo();
        let model = MyTKFTransducer::default();
        let mut cost = TransducerIndelCostBuilder::new(model.clone(), phylo).build();
        let _ = cost.logl();

        let prune = cost.phylo().tree.by_id("A").idx;
        let regraft = cost.phylo().tree.by_id("D").idx;
        let mut new_tree = rooted_spr(&cost.phylo().tree, &prune, &regraft).unwrap();
        // The rSPR optimiser may optimise the regraft branch before returning
        // the move.
        new_tree.set_blen(&regraft, 2.5);
        cost.update_tree(new_tree);

        let fresh = TransducerIndelCostBuilder::new(model, cost.phylo().clone()).build();
        assert_relative_eq!(cost.logl(), fresh.logl(), epsilon = 1e-10);
    }

    #[test]
    #[should_panic(expected = "supports at most 16 nodes")]
    fn rspr_path_too_long_panics_before_reestimation() {
        use crate::optimisers::rooted_spr;

        // Moving L0 to the far end of the caterpillar makes the new path from
        // prune_par I1 to prune_grandparent I2 traverse 17 internal nodes.
        let phylo = long_caterpillar_phylo(16);
        phylo.check_dollos_constraint().unwrap();
        let model = MyTKFTransducer::default();
        let mut cost = TransducerIndelCostBuilder::new(model, phylo).build();

        let prune = cost.phylo().tree.by_id("L0").idx;
        let regraft = cost.phylo().tree.by_id("L17").idx;
        let new_tree = rooted_spr(&cost.phylo().tree, &prune, &regraft).unwrap();
        cost.update_tree(new_tree);
    }

    #[test]
    fn rspr_state_space_larger_than_64_bits_reestimates() {
        use crate::likelihood::TreeSearchCost;
        use crate::optimisers::rooted_spr;

        // The path has 16 nodes (within the node limit) and needs more than 64
        // state bits.
        let phylo = long_caterpillar_phylo(15);
        phylo.check_dollos_constraint().unwrap();
        let model = MyTKFTransducer::default();
        let mut cost = TransducerIndelCostBuilder::new(model, phylo).build();

        let prune = cost.phylo().tree.by_id("L0").idx;
        let regraft = cost.phylo().tree.by_id("L16").idx;
        let new_tree = rooted_spr(&cost.phylo().tree, &prune, &regraft).unwrap();
        cost.update_tree(new_tree);
        assert!(TreeSearchCost::cost(&cost).is_finite());
    }

    #[test]
    fn rspr_alifritz_13_node_path_reestimates() {
        use crate::likelihood::TreeSearchCost;
        use crate::optimisers::rooted_spr;
        use crate::tkf_model::transducer::Tkf92Alifritz;

        // A 13-node non-root path with both Alifritz priors needing one context
        // bit each needs 2 * 27 edge bits + 13 context bits = 67 state bits.
        let phylo = long_caterpillar_phylo(13);
        phylo.check_dollos_constraint().unwrap();
        let model = Tkf92Alifritz::default();
        let mut cost = TransducerIndelCostBuilder::new(model, phylo).build();

        let prune = cost.phylo().tree.by_id("L0").idx;
        let regraft = cost.phylo().tree.by_id("L13").idx;
        let new_tree = rooted_spr(&cost.phylo().tree, &prune, &regraft).unwrap();
        cost.update_tree(new_tree);
        assert!(TreeSearchCost::cost(&cost).is_finite());
    }

    #[test]
    fn rspr_optimiser_is_compatible_with_transducer_indel_cost() {
        use approx::assert_relative_eq;

        use crate::likelihood::TreeSearchCost;
        use crate::optimisers::{Compatible, MoveOptimiser, RsprOptimiser};

        fn assert_compatible<C: Compatible<RsprOptimiser>>() {}
        assert_compatible::<TransducerIndelCost<MyTKFTransducer, MASA>>();

        let phylo = spr_test_phylo();
        let model = MyTKFTransducer::default();
        let mut cost = TransducerIndelCostBuilder::new(model, phylo).build();
        let base_cost = cost.logl();
        let prune = cost.phylo().tree.by_id("A").idx;

        let info = RsprOptimiser::new(2)
            .best_move_at_location(base_cost, &cost, &prune)
            .unwrap();
        assert!(info.cost.is_finite());

        cost.update_tree(info.tree);
        assert_relative_eq!(cost.logl(), info.cost, epsilon = 1e-8);
    }

    #[test]
    fn param_update_invalidates_all_edge_machines() {
        use approx::assert_relative_eq;

        let mut cost = test_cost();
        let _ = cost.logl();
        assert!(cost.info.borrow().machines_valid.ones().count() > 0);

        cost.set_param(2, 0.3);
        assert_eq!(cost.info.borrow().machines_valid.ones().count(), 0);
        assert_eq!(cost.info.borrow().ln_edge_valid.ones().count(), 0);

        // The cached cost recomputes with the new parameter and matches a fresh one.
        let params = cost.model().params();
        let atomic = [params.lambda(), params.mu(), params.r()];
        let fresh_model = MyTKFTransducer::new(&atomic);
        let fresh = TransducerIndelCostBuilder::new(fresh_model, cost.phylo().clone()).build();
        assert_relative_eq!(cost.logl(), fresh.logl(), epsilon = 1e-10);
    }

    #[test]
    fn block_caches_are_reused_across_parameter_and_branch_length_changes() {
        use crate::likelihood::TreeSearchCost;
        use approx::assert_relative_eq;

        let mut cost = test_cost();
        let _ = cost.logl();
        let n_blocks_valid = cost.info.borrow().blocks_valid.ones().count();
        let n_prior_valid = cost.info.borrow().prior_blocks_valid.ones().count();
        assert!(n_blocks_valid > 0);
        assert!(n_prior_valid > 0);
        let edge_blocks = cost.info.borrow().edge_blocks.clone();
        let prior_blocks = cost.info.borrow().prior_blocks.clone();

        cost.set_param(2, 0.3);
        assert_eq!(
            cost.info.borrow().blocks_valid.ones().count(),
            n_blocks_valid
        );
        assert_eq!(
            cost.info.borrow().prior_blocks_valid.ones().count(),
            n_prior_valid
        );
        assert_eq!(cost.info.borrow().edge_blocks, edge_blocks);
        assert_eq!(cost.info.borrow().prior_blocks, prior_blocks);

        let _ = cost.logl();
        let mut tree = cost.phylo().tree.clone();
        let leaf = cost.phylo().tree.by_id("A0").idx;
        tree.set_blen(&leaf, 0.5);
        cost.update_tree(tree);
        assert_eq!(
            cost.info.borrow().blocks_valid.ones().count(),
            n_blocks_valid
        );
        assert_eq!(
            cost.info.borrow().prior_blocks_valid.ones().count(),
            n_prior_valid
        );
        assert_eq!(cost.info.borrow().edge_blocks, edge_blocks);
        assert_eq!(cost.info.borrow().prior_blocks, prior_blocks);

        // The recomputed score still matches a fresh cost.
        let cached = cost.logl();
        let params = cost.model().params();
        let atomic = [params.lambda(), params.mu(), params.r()];
        let fresh_model = MyTKFTransducer::new(&atomic);
        let fresh = TransducerIndelCostBuilder::new(fresh_model, cost.phylo().clone()).build();
        assert_relative_eq!(cached, fresh.logl(), epsilon = 1e-10);
    }

    #[test]
    fn reestimation_invalidates_only_incident_block_caches() {
        let cost =
            TransducerIndelCostBuilder::new(MyTKFTransducer::default(), nni_test_phylo()).build();
        let _ = cost.logl();
        assert!(cost.info.borrow().blocks_valid.ones().count() > 0);
        assert!(cost.info.borrow().prior_blocks_valid.ones().count() > 0);

        let node = cost.phylo().tree.by_id("I1").idx;
        let other = cost.phylo().tree.by_id("I2").idx;
        let root_id = usize::from(cost.phylo().tree.root);
        let other_id = usize::from(other);
        let children: Vec<NodeIdx> = cost.phylo().tree.children(&node).to_vec();
        cost.info.borrow_mut().invalidate_incident(&node, &children);
        let node_id = usize::from(node);
        assert!(!cost.info.borrow().blocks_valid[node_id]);
        for child in children {
            assert!(!cost.info.borrow().blocks_valid[usize::from(child)]);
        }
        assert!(!cost.info.borrow().prior_blocks_valid[node_id]);
        // Other nodes (for example the parent I2 and the root prior) keep their blocks.
        assert!(cost.info.borrow().blocks_valid[other_id]);
        assert!(cost.info.borrow().prior_blocks_valid[other_id]);
        assert!(cost.info.borrow().prior_blocks_valid[root_id]);
    }

    /// Re-estimates the adjacent pair `I2`/`I1` after populating all caches and
    /// asserts that at least one ancestral mapping actually changed.
    fn reestimate_pair_changing_ancestors<T: Transducer>(cost: &mut TransducerIndelCost<T, MASA>) {
        let _ = cost.logl();
        let i2 = cost.phylo().tree.by_id("I2").idx;
        let i1 = cost.phylo().tree.by_id("I1").idx;
        let before = [
            cost.phylo().msa.ancestral_map(&i2).clone(),
            cost.phylo().msa.ancestral_map(&i1).clone(),
        ];
        let result = cost.reestimate_pair(&i2, &i1).unwrap();
        assert!(
            result
                .mappings
                .iter()
                .zip(before.iter())
                .any(|((_, after), before)| after != before),
            "dataset chosen for this test does not change the re-estimated ancestors"
        );
    }

    /// Asserts that both the cached log-likelihood and the cached block
    /// structures agree with a cost built from scratch on the current state.
    fn assert_cached_cost_and_blocks_match_fresh<T: Transducer>(
        cost: &TransducerIndelCost<T, MASA>,
    ) {
        let logl = cost.logl();
        let fresh =
            TransducerIndelCostBuilder::new(cost.model().clone(), cost.phylo().clone()).build();
        let fresh_logl = fresh.logl();
        assert_relative_eq!(logl, fresh_logl, epsilon = 1e-10);
        assert_eq!(
            cost.info.borrow().edge_blocks,
            fresh.info.borrow().edge_blocks
        );
        assert_eq!(
            cost.info.borrow().prior_blocks,
            fresh.info.borrow().prior_blocks
        );
    }

    fn check_reestimation_then_parameter_optimisation<T: Transducer>(model: T) {
        let mut cost = TransducerIndelCostBuilder::new(model, nni_test_phylo()).build();
        reestimate_pair_changing_ancestors(&mut cost);

        let result = ModelOptimiser::with_stop_condition(
            cost,
            FrequencyOptimisation::Fixed,
            StopCondition::fixed_iter(NonZeroUsize::new(1).unwrap()),
        )
        .run()
        .unwrap();
        assert_relative_eq!(result.final_cost, result.cost.logl(), epsilon = 1e-10);
        assert_cached_cost_and_blocks_match_fresh(&result.cost);
    }

    fn check_reestimation_then_branch_length_optimisation<T: Transducer>(model: T) {
        let mut cost = TransducerIndelCostBuilder::new(model, nni_test_phylo()).build();
        reestimate_pair_changing_ancestors(&mut cost);

        let result = BranchOptimiser::with_stop_condition(
            cost,
            StopCondition::fixed_iter(NonZeroUsize::new(1).unwrap()),
        )
        .run()
        .unwrap();
        assert_relative_eq!(result.final_cost, result.cost.logl(), epsilon = 1e-10);
        assert_cached_cost_and_blocks_match_fresh(&result.cost);
    }

    #[test]
    fn reestimation_then_parameter_optimisation_updates_caches() {
        check_reestimation_then_parameter_optimisation(MyTKFTransducer::default());
        check_reestimation_then_parameter_optimisation(Tkf92Alifritz::new(&[1.0, 2.0, 0.3]));
    }

    #[test]
    fn reestimation_then_branch_length_optimisation_updates_caches() {
        check_reestimation_then_branch_length_optimisation(MyTKFTransducer::default());
        check_reestimation_then_branch_length_optimisation(Tkf92Alifritz::new(&[1.0, 2.0, 0.3]));
    }
}
