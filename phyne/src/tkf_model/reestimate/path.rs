//! Exact joint TKF re-estimation of a connected path of internal nodes.
//!
//! The existing [`super::EdgeSeqsReestimator`] is a dense quartet DP for a
//! parent-child pair. This module generalises the same TKF block DP to an
//! arbitrary internal path using sparse reachable states:
//!
//! ```text
//! state = (presence mask of the path nodes, deletion-history bit per incident edge)
//! ```
//!
//! Only reachable states are materialised per block. Dollo feasibility on a
//! path is restricted to the `O(k^2)` contiguous presence intervals (plus the
//! empty mask), mirroring the transducer path re-estimator.

use approx::relative_eq;
use fixedbitset::FixedBitSet;
use hashbrown::HashMap;
use log::{info, warn};
use rand::{Rng, SeedableRng};

use crate::alignment::{block_borders_enforced_by_ancestral_seqs, AncestralAlignment, Mapping};
use crate::likelihood::ModelSearchCost;
use crate::phylo_info::PhyloInfo;
use crate::random::RandomGenerator;
use crate::tkf_model::reestimate::{event_for_edge, get_map_from_any_node, mapping_from_node_seq};
use crate::tkf_model::{ln_i1, Event, TKFIndelCost, TKFModel};
use crate::tree::NodeIdx::{self, Internal};
use crate::tree::Tree;
use crate::{bail, Result};

/// Upper bound on the number of jointly re-estimated path nodes.
pub(crate) const MAX_REESTIMATION_NODES: usize = 16;
/// Upper bound on the packed sparse-state bit width (`u128` encoding).
pub(crate) const MAX_REESTIMATION_STATE_BITS: usize = 127;
/// Upper bound on the local Dollo neighbourhood (bitmask).
const MAX_LOCAL_NODES: usize = 64;

/// Validated set of path nodes and the unique nodes whose incoming/root events
/// are affected by re-estimating them.
#[derive(Clone, Debug, Default)]
pub(crate) struct PathEdges {
    variables: Vec<NodeIdx>,
    edges: Vec<NodeIdx>,
}

impl PathEdges {
    fn new(nodes: &[NodeIdx], tree: &Tree) -> Result<Self> {
        if nodes.is_empty() {
            bail!(EdgeSeqsReestimator, "no nodes to re-estimate");
        }
        if nodes.len() > MAX_REESTIMATION_NODES {
            bail!(
                EdgeSeqsReestimator,
                "joint re-estimation supports at most {MAX_REESTIMATION_NODES} nodes"
            );
        }
        for (index, node) in nodes.iter().enumerate() {
            if !matches!(node, Internal(_)) {
                bail!(
                    EdgeSeqsReestimator,
                    "reestimation can only be performed for internal nodes, got {node}"
                );
            }
            if nodes[..index].contains(node) {
                bail!(
                    EdgeSeqsReestimator,
                    "node {node} appears twice in the re-estimation path"
                );
            }
        }

        let variables = ordered_path(nodes, tree)?;
        let mut edges: Vec<NodeIdx> = Vec::new();
        for node in &variables {
            if !edges.contains(node) {
                edges.push(*node);
            }
            for child in tree.children(node) {
                if !edges.contains(child) {
                    edges.push(*child);
                }
            }
        }

        let state_bits = variables.len() + edges.len();
        if state_bits > MAX_REESTIMATION_STATE_BITS {
            bail!(
                EdgeSeqsReestimator,
                "the re-estimation state of {variables:?} needs {state_bits} bits, more than \
                 the supported {MAX_REESTIMATION_STATE_BITS}"
            );
        }

        Ok(PathEdges { variables, edges })
    }
}

/// Orders a connected set of path nodes from one endpoint to the other.
fn ordered_path(nodes: &[NodeIdx], tree: &Tree) -> Result<Vec<NodeIdx>> {
    let k = nodes.len();
    let mut adjacency: Vec<Vec<usize>> = vec![Vec::new(); k];
    for (i, node) in nodes.iter().enumerate() {
        let mut neighbours = Vec::with_capacity(tree.children(node).len() + 1);
        if let Some(parent) = tree.parent(node) {
            neighbours.push(parent);
        }
        neighbours.extend(tree.children(node).iter().copied());
        for neighbour in neighbours {
            if let Some(j) = nodes.iter().position(|candidate| *candidate == neighbour) {
                if !adjacency[i].contains(&j) {
                    adjacency[i].push(j);
                }
            }
        }
    }

    if adjacency.iter().any(|neighbours| neighbours.len() > 2) {
        bail!(
            EdgeSeqsReestimator,
            "re-estimation nodes {nodes:?} are not a path"
        );
    }
    let mut visited = vec![false; k];
    let mut stack = vec![0usize];
    visited[0] = true;
    while let Some(i) = stack.pop() {
        for &j in &adjacency[i] {
            if !visited[j] {
                visited[j] = true;
                stack.push(j);
            }
        }
    }
    if !visited.into_iter().all(|seen| seen) {
        bail!(
            EdgeSeqsReestimator,
            "re-estimation nodes {nodes:?} are not connected"
        );
    }

    if k == 1 {
        return Ok(vec![nodes[0]]);
    }
    let start = adjacency
        .iter()
        .position(|neighbours| neighbours.len() == 1)
        .ok_or_else(|| {
            crate::Error::EdgeSeqsReestimator("re-estimation path has no endpoint".to_string())
        })?;

    let mut order = Vec::with_capacity(k);
    let mut previous = None;
    let mut current = start;
    loop {
        order.push(nodes[current]);
        let next = adjacency[current]
            .iter()
            .copied()
            .find(|neighbour| Some(*neighbour) != previous);
        match next {
            Some(next_index) => {
                previous = Some(current);
                current = next_index;
            }
            None => break,
        }
    }
    if order.len() != k {
        bail!(
            EdgeSeqsReestimator,
            "re-estimation nodes {nodes:?} are not a path"
        );
    }
    Ok(order)
}

#[derive(Clone)]
struct MaskInfo {
    mask: u32,
    nothing_mask: u128,
    deletion_mask: u128,
    insertion_mask: u128,
    block_score: f64,
}

struct PathContext {
    variables: Vec<NodeIdx>,
    edges: Vec<NodeIdx>,
    eta_by_edge: Vec<f64>,
    n_edges: usize,
    blocks: Vec<Vec<MaskInfo>>,
}

impl PathContext {
    fn new<T: TKFModel, AA: AncestralAlignment>(
        cost: &TKFIndelCost<T, AA>,
        path_edges: &PathEdges,
    ) -> Result<Self> {
        let tree = &cost.phylo.tree;
        let k = path_edges.variables.len();
        let n_edges = path_edges.edges.len();
        if n_edges >= MAX_REESTIMATION_STATE_BITS {
            bail!(
                EdgeSeqsReestimator,
                "too many incident edges ({n_edges}) for packed re-estimation state"
            );
        }

        let mut local_nodes = path_edges.variables.clone();
        for node in &path_edges.variables {
            if let Some(parent) = tree.parent(node) {
                if !local_nodes.contains(&parent) {
                    local_nodes.push(parent);
                }
            }
            for child in tree.children(node) {
                if !local_nodes.contains(child) {
                    local_nodes.push(*child);
                }
            }
        }
        if local_nodes.len() > MAX_LOCAL_NODES {
            bail!(
                EdgeSeqsReestimator,
                "the Dollo neighbourhood has {} nodes, more than the supported \
                 {MAX_LOCAL_NODES}",
                local_nodes.len()
            );
        }

        let mut adjacency = vec![0u64; local_nodes.len()];
        for (i, node) in local_nodes.iter().enumerate() {
            let mut neighbours = Vec::with_capacity(tree.children(node).len() + 1);
            if let Some(parent) = tree.parent(node) {
                neighbours.push(parent);
            }
            neighbours.extend(tree.children(node).iter().copied());
            for neighbour in neighbours {
                if let Some(j) = local_nodes
                    .iter()
                    .position(|candidate| *candidate == neighbour)
                {
                    adjacency[i] |= 1u64 << j;
                }
            }
        }

        let edge_child: Vec<usize> = path_edges
            .edges
            .iter()
            .map(|edge| {
                local_nodes
                    .iter()
                    .position(|candidate| candidate == edge)
                    .expect("every edge key is in the local neighbourhood")
            })
            .collect();
        let edge_parent: Vec<Option<usize>> = path_edges
            .edges
            .iter()
            .map(|edge| {
                tree.parent(edge).map(|parent| {
                    local_nodes
                        .iter()
                        .position(|candidate| *candidate == parent)
                        .expect("every edge parent is in the local neighbourhood")
                })
            })
            .collect();
        let eta_by_edge: Vec<f64> = path_edges
            .edges
            .iter()
            .map(|edge| cost.model_info.borrow().eta[usize::from(*edge)])
            .collect();

        let fixed_mappings: Vec<Option<Mapping>> = local_nodes
            .iter()
            .enumerate()
            .map(|(index, node)| {
                if index < k {
                    None
                } else {
                    Some(get_map_from_any_node(&cost.phylo.msa, node).clone())
                }
            })
            .collect();

        let blocks = cost.model_info.borrow().blocks.clone();
        let block_lengths = cost.model_info.borrow().block_lengths.clone();
        let root_id = usize::from(cost.phylo.tree.root);
        let outside_events: Vec<f64> = (0..blocks.len())
            .map(|block| cost.model_info.borrow().ln_subtree_event_factor[(root_id, block)])
            .collect();
        let outside_eta: Vec<f64> = (0..blocks.len())
            .map(|block| cost.model_info.borrow().subtree_eta[(root_id, block)])
            .collect();

        let candidates = path_candidate_masks(k);
        let variable_mask = (1u64 << k) - 1;
        let mut block_masks = Vec::with_capacity(blocks.len());
        for (block, border) in blocks.iter().enumerate() {
            let site = border - 1;
            let mut fixed_present = 0u64;
            for (index, mapping) in fixed_mappings.iter().enumerate().skip(k) {
                if mapping.as_ref().expect("fixed local nodes have mappings")[site].is_some() {
                    fixed_present |= 1u64 << index;
                }
            }

            let mut infos = Vec::new();
            for &mask in &candidates {
                let present = fixed_present | mask as u64;
                if !mask_is_feasible(present, &adjacency, variable_mask) {
                    continue;
                }
                let mut nothing_mask = 0u128;
                let mut deletion_mask = 0u128;
                let mut insertion_mask = 0u128;
                let mut event_factor = 0.0;
                for edge_index in 0..n_edges {
                    let child_index = edge_child[edge_index];
                    let child_has_char = if child_index < k {
                        mask & (1u32 << child_index) != 0
                    } else {
                        fixed_present & (1u64 << child_index) != 0
                    };
                    let parent_has_char = edge_parent[edge_index].is_some_and(|parent_index| {
                        if parent_index < k {
                            mask & (1u32 << parent_index) != 0
                        } else {
                            fixed_present & (1u64 << parent_index) != 0
                        }
                    });
                    let event = event_for_edge(child_has_char, parent_has_char);
                    match event {
                        Event::Nothing => nothing_mask |= 1u128 << edge_index,
                        Event::Deletion => deletion_mask |= 1u128 << edge_index,
                        Event::Insertion => insertion_mask |= 1u128 << edge_index,
                        Event::Homolog => {}
                    }
                    event_factor += cost.ln_event_factor(&path_edges.edges[edge_index], event);
                }
                let block_score = cost
                    .model
                    .block_prob(outside_events[block] + event_factor, block_lengths[block])
                    + outside_eta[block];
                infos.push(MaskInfo {
                    mask,
                    nothing_mask,
                    deletion_mask,
                    insertion_mask,
                    block_score,
                });
            }
            if infos.is_empty() {
                bail!(
                    EdgeSeqsReestimator,
                    "no Dollo-feasible assignment for block {block}"
                );
            }
            block_masks.push(infos);
        }

        Ok(PathContext {
            variables: path_edges.variables.clone(),
            edges: path_edges.edges.clone(),
            eta_by_edge,
            n_edges,
            blocks: block_masks,
        })
    }
}

fn path_candidate_masks(k: usize) -> Vec<u32> {
    let mut masks = vec![0u32];
    for start in 0..k {
        let mut mask = 0u32;
        for end in start..k {
            mask |= 1u32 << end;
            masks.push(mask);
        }
    }
    masks.sort_unstable();
    masks.dedup();
    masks
}

fn present_is_connected(present: u64, adjacency: &[u64]) -> bool {
    let mut visited = present & present.wrapping_neg();
    let mut frontier = visited;
    while frontier != 0 {
        let mut neighbours = 0u64;
        let mut bits = frontier;
        while bits != 0 {
            let index = bits.trailing_zeros() as usize;
            neighbours |= adjacency[index];
            bits &= bits - 1;
        }
        frontier = neighbours & present & !visited;
        visited |= frontier;
    }
    visited & present == present
}

fn mask_is_feasible(present: u64, adjacency: &[u64], variable_mask: u64) -> bool {
    if present == 0 {
        return true;
    }
    if !present_is_connected(present, adjacency) {
        return false;
    }
    present & variable_mask == 0 || present & !variable_mask != 0
}

/// One reachable DP state at a block.
#[derive(Clone, Copy)]
struct LayerState {
    state: u128,
    score: f64,
    previous: u128,
    mask: u32,
}

fn encode_state(mask: u32, flags: u128, n_edges: usize) -> u128 {
    ((mask as u128) << n_edges) | flags
}

fn decode_flags(state: u128, n_edges: usize) -> u128 {
    let flag_mask = (1u128 << n_edges) - 1;
    state & flag_mask
}

fn eta_add(insertion_and_old_flags: u128, eta_by_edge: &[f64]) -> f64 {
    let mut bits = insertion_and_old_flags;
    let mut total = 0.0;
    while bits != 0 {
        let edge = bits.trailing_zeros() as usize;
        total += eta_by_edge[edge];
        bits &= bits - 1;
    }
    total
}

/// Re-estimator for a connected path of internal TKF ancestral nodes.
pub struct GeneralizedEdgeReestimator<'a, T: TKFModel, AA: AncestralAlignment, R: Rng + SeedableRng>
{
    cost: &'a mut TKFIndelCost<T, AA>,
    rng: &'a mut RandomGenerator<R>,
    path_edges: PathEdges,
    logl_before_reestimation: f64,
}

impl<'a, T, AA, R> GeneralizedEdgeReestimator<'a, T, AA, R>
where
    T: TKFModel,
    AA: AncestralAlignment,
    R: Rng + SeedableRng,
{
    /// Creates a new generalized re-estimator for `cost`.
    pub fn new(cost: &'a mut TKFIndelCost<T, AA>, rng: &'a mut RandomGenerator<R>) -> Self {
        if block_borders_enforced_by_ancestral_seqs(&cost.phylo.msa) {
            warn!(
                "There are block borders enforced by the ancestral sequences. \
                 Re-estimation may change the ancestral sequences and therefore the blocks \
                 that are enforced by the alignment. The log-likelihood of the current cost \
                 and the log-likelihood of a cost created from the re-estimated alignment \
                 may therefore differ."
            )
        }

        // When this reestimator is created the ancestral seqs might be in a non-Dollo
        // state, which can happen after a tree move is applied. Then the re-estimation
        // will update the mappings to be Dollo and this logl will never be read.
        let logl = cost.cost();
        Self {
            cost,
            rng,
            path_edges: PathEdges::default(),
            logl_before_reestimation: logl,
        }
    }

    /// Returns the underlying phylo information.
    pub fn phylo(&self) -> &PhyloInfo<AA> {
        &self.cost.phylo
    }

    /// Re-estimates the connected path of internal nodes jointly.
    ///
    /// Returns the log-likelihood after re-estimation. The nodes may be given
    /// in any order as long as they form a connected path.
    pub fn reestimate(&mut self, nodes: &[NodeIdx]) -> Result<f64> {
        let _ = PathEdges::new(nodes, &self.cost.phylo.tree)?;
        Ok(self.reestimate_unchecked(nodes))
    }

    /// Same as [`Self::reestimate`] without validation.
    ///
    /// Panics if `nodes` do not form a valid connected internal path.
    pub fn reestimate_unchecked(&mut self, nodes: &[NodeIdx]) -> f64 {
        let path_edges = PathEdges::new(nodes, &self.cost.phylo.tree)
            .expect("invalid generalized TKF re-estimation path");
        if !self
            .cost
            .model_info
            .borrow()
            .valid_for_reestimation
            .is_full()
        {
            info!(
                "Reestimation can only be performed on a cost with valid_for_reestimation \
                 internal nodes tmp values. Making them valid now."
            );
            self.cost.logl();
        }

        let context = self.prepare_for_dp(path_edges);
        let backtrack = self.backtrack(&context);
        self.set_invalid(&context);
        let mappings_changed = self.update_mappings(&context, &backtrack.block_masks);
        debug_assert!(self.cost.phylo.check_dollos_constraint().is_ok());
        self.make_valid_for_further_reestimate_calls(&context);
        if mappings_changed {
            let new_logl = self.cost.logl_from_root_model_info();
            debug_assert!(relative_eq!(
                new_logl,
                backtrack.logl,
                epsilon = 1e-8,
                max_relative = 1e-12
            ));
            self.logl_before_reestimation = new_logl;
            new_logl
        } else {
            self.logl_before_reestimation
        }
    }

    fn prepare_for_dp(&mut self, path_edges: PathEdges) -> PathContext {
        self.path_edges = path_edges;
        for edge in &self.path_edges.edges {
            self.cost.reset_cache(edge);
        }
        let root_id = usize::from(self.cost.phylo.tree.root);
        let num_blocks = self.cost.model_info.borrow().blocks.len();
        for block_id in 0..num_blocks {
            let mut model_info = self.cost.model_info.borrow_mut();
            for node in &self.path_edges.edges {
                let node_id = usize::from(*node);
                let event_factor = model_info.ln_node_event_factor[(node_id, block_id)];
                let eta = model_info.node_eta[(node_id, block_id)];
                model_info.ln_subtree_event_factor[(root_id, block_id)] -= event_factor;
                model_info.subtree_eta[(root_id, block_id)] -= eta;
            }
        }
        PathContext::new(self.cost, &self.path_edges)
            .expect("failed to build generalized TKF path DP context")
    }

    fn set_invalid(&mut self, context: &PathContext) {
        let mut model_info = self.cost.model_info.borrow_mut();
        for edge in &context.edges {
            let idx = usize::from(*edge);
            model_info.valid.set(idx, false);
            model_info.valid_for_reestimation.set(idx, false);
        }
    }

    fn update_mappings(&mut self, context: &PathContext, masks: &[u32]) -> bool {
        let block_lengths = self.cost.model_info.borrow().block_lengths.clone();
        let seq_len = self.cost.phylo.msa.len();
        let mut changed = false;
        for (variable_index, node) in context.variables.iter().enumerate() {
            let mut node_seq = FixedBitSet::with_capacity(masks.len());
            for (block, &mask) in masks.iter().enumerate() {
                if mask & (1u32 << variable_index) != 0 {
                    node_seq.insert(block);
                }
            }
            let new_mapping = mapping_from_node_seq(&node_seq, &block_lengths, seq_len);
            if &new_mapping != self.cost.phylo.msa.ancestral_map(node) {
                changed = true;
            }
            assert!(new_mapping.len() == seq_len);
            self.cost
                .phylo
                .msa
                .update_ancestral_map(node, new_mapping)
                .expect("Failed to update ancestral map");
        }
        changed
    }

    fn make_valid_for_further_reestimate_calls(&mut self, context: &PathContext) {
        let num_blocks = self.cost.model_info.borrow().blocks.len();
        self.cost
            .model_info
            .borrow_mut()
            .previous_event_deletion
            .clear();
        let root_id = usize::from(self.cost.phylo.tree.root);
        for block_id in 0..num_blocks {
            for edge in &context.edges {
                let event = self.cost.determine_event(edge, block_id);
                let event_factor = self.cost.ln_event_factor(edge, event);
                let eta = self.cost.eta_for_non_root(edge, event);
                let mut model_info = self.cost.model_info.borrow_mut();
                if let Some(val) = self.cost.updated_previous_is_deletion(event) {
                    model_info
                        .previous_event_deletion
                        .set(usize::from(*edge), val);
                }
                model_info.ln_node_event_factor[(usize::from(*edge), block_id)] = event_factor;
                model_info.node_eta[(usize::from(*edge), block_id)] = eta;
                model_info.ln_subtree_event_factor[(root_id, block_id)] += event_factor;
                model_info.subtree_eta[(root_id, block_id)] += eta;
            }
        }
        let mut model_info = self.cost.model_info.borrow_mut();
        for edge in &context.edges {
            model_info
                .valid_for_reestimation
                .set(usize::from(*edge), true);
        }
    }

    fn backtrack(&mut self, context: &PathContext) -> BacktrackResult {
        let n_blocks = context.blocks.len();
        let mut back_layers: Vec<Vec<(u128, u128, u32)>> = Vec::with_capacity(n_blocks);
        let mut current: Vec<LayerState> = Vec::new();

        if n_blocks == 0 {
            return BacktrackResult {
                block_masks: Vec::new(),
                logl: self.const_per_alignment(),
            };
        }

        // First block: deletion flags for non-Nothing events are fixed;
        // Nothing edges start with false flags.
        for info in &context.blocks[0] {
            let state = encode_state(info.mask, info.deletion_mask, context.n_edges);
            current.push(LayerState {
                state,
                score: info.block_score,
                previous: 0,
                mask: info.mask,
            });
        }
        back_layers.push(
            current
                .iter()
                .map(|entry| (entry.state, entry.previous, entry.mask))
                .collect(),
        );

        for block in 1..n_blocks {
            let mut next: Vec<LayerState> = Vec::new();
            let mut indices: HashMap<u128, usize> = HashMap::new();
            for previous in &current {
                let old_flags = decode_flags(previous.state, context.n_edges);
                for info in &context.blocks[block] {
                    let new_flags = (old_flags & info.nothing_mask) | info.deletion_mask;
                    let transition_eta =
                        eta_add(info.insertion_mask & old_flags, &context.eta_by_edge);
                    let score = previous.score + info.block_score + transition_eta;
                    let state = encode_state(info.mask, new_flags, context.n_edges);
                    if let Some(&index) = indices.get(&state) {
                        if score > next[index].score {
                            next[index] = LayerState {
                                state,
                                score,
                                previous: previous.state,
                                mask: info.mask,
                            };
                        }
                    } else {
                        indices.insert(state, next.len());
                        next.push(LayerState {
                            state,
                            score,
                            previous: previous.state,
                            mask: info.mask,
                        });
                    }
                }
            }
            if next.is_empty() {
                panic!("no reachable generalized TKF DP state in block {block}");
            }
            back_layers.push(
                next.iter()
                    .map(|entry| (entry.state, entry.previous, entry.mask))
                    .collect(),
            );
            current = next;
        }

        let mut best_score = f64::NEG_INFINITY;
        let mut best_states = Vec::new();
        for entry in &current {
            if entry.score > best_score {
                best_score = entry.score;
                best_states.clear();
                best_states.push(entry.state);
            } else if entry.score == best_score {
                best_states.push(entry.state);
            }
        }
        let best_state = if best_states.len() == 1 {
            best_states[0]
        } else {
            best_states[self.rng.random_range(0..best_states.len())]
        };

        let mut block_masks = vec![0u32; n_blocks];
        let mut state = best_state;
        for block in (0..n_blocks).rev() {
            let entry = back_layers[block]
                .iter()
                .find(|(candidate, _, _)| *candidate == state)
                .expect("every backtracked state has a backpointer");
            block_masks[block] = entry.2;
            if block > 0 {
                state = entry.1;
            }
        }

        BacktrackResult {
            block_masks,
            logl: best_score + self.const_per_alignment(),
        }
    }

    fn const_per_alignment(&self) -> f64 {
        let l = self.cost.model.lambda();
        let m = self.cost.model.mu();
        let mut constant = (1.0 - l / m).ln();
        let model_info = self.cost.model_info.borrow();
        for node in self.cost.phylo.tree.preorder().iter().skip(1) {
            constant += ln_i1(l, model_info.ln_beta[usize::from(node)]);
        }
        constant
    }
}

struct BacktrackResult {
    block_masks: Vec<u32>,
    logl: f64,
}

#[cfg(test)]
#[cfg_attr(coverage, coverage(off))]
mod private_tests {
    use super::*;
    use crate::alignment::{AncestralAlignment, Sequences, MASA};
    use crate::alphabets::Alphabet;
    use crate::likelihood::TreeSearchCost;
    use crate::optimisers::{rooted_spr, Compatible, MoveOptimiser, RsprOptimiser};
    use crate::phylo_info::PhyloInfo;
    use crate::random::FakeGenerator;
    use crate::substitution_models::{dna_models::JC69, SubstModel};
    use crate::tkf_model::reestimate::cache::possible_assignments_of_edge;
    use crate::tkf_model::tests::setup_test_phylo;
    use crate::tkf_model::{TKF92IndelModel, TKFCostBuilder, TKFIndelCostBuilder};
    use crate::{record_wo_desc as record, tree};
    use approx::assert_relative_eq;

    #[test]
    fn path_candidate_masks_are_quadratic() {
        for k in 1..=16 {
            assert_eq!(path_candidate_masks(k).len(), 1 + k * (k + 1) / 2);
        }
    }

    #[test]
    fn path_dollo_masks_match_tkf92_quartet_table() {
        // Local order: v1=0, v2=1, t1=2, t2=3, t3=4, t4=5.
        let mut adjacency = vec![0u64; 6];
        for &(a, b) in &[(0, 1), (0, 2), (0, 3), (1, 4), (1, 5)] {
            adjacency[a] |= 1u64 << b;
            adjacency[b] |= 1u64 << a;
        }
        for key in 0..16u64 {
            let t1 = key & 8 != 0;
            let t2 = key & 4 != 0;
            let t3 = key & 2 != 0;
            let t4 = key & 1 != 0;
            let mut fixed = 0u64;
            for (bit, present) in [t1, t2, t3, t4].into_iter().enumerate() {
                if present {
                    fixed |= 1u64 << (2 + bit);
                }
            }
            let expected = possible_assignments_of_edge(t1, t2, t3, t4);
            for v1 in [false, true] {
                for v2 in [false, true] {
                    let mask = (v1 as u64) | ((v2 as u64) << 1);
                    let got = mask_is_feasible(fixed | mask, &adjacency, 0b11);
                    let want = expected.contains(&(v1, v2));
                    assert_eq!(got, want, "key={key:04b}, v1={v1}, v2={v2}");
                }
            }
        }
    }

    #[test]
    fn generalized_single_edge_matches_current_reestimator() {
        let phylo = setup_test_phylo(Alphabet::dna());
        let model = TKF92IndelModel::new(&[0.4, 0.5, 0.8]).unwrap();
        let v2 = phylo.tree.by_id("I3").idx;
        let v1 = phylo.tree.parent(&v2).unwrap();
        let mut old_cost = TKFIndelCostBuilder::new(model.clone(), phylo.clone()).build();
        let mut new_cost = TKFIndelCostBuilder::new(model, phylo).build();
        let mut old_rng = FakeGenerator::default();
        let mut new_rng = FakeGenerator::default();
        let old_logl = super::super::EdgeSeqsReestimator::new(&mut old_cost, &mut old_rng)
            .reestimate(&v2)
            .unwrap();
        let new_logl = GeneralizedEdgeReestimator::new(&mut new_cost, &mut new_rng)
            .reestimate(&[v1, v2])
            .unwrap();
        assert_relative_eq!(old_logl, new_logl, epsilon = 1e-8);
        assert_eq!(
            old_cost.phylo.msa.ancestral_map(&v1),
            new_cost.phylo.msa.ancestral_map(&v1)
        );
        assert_eq!(
            old_cost.phylo.msa.ancestral_map(&v2),
            new_cost.phylo.msa.ancestral_map(&v2)
        );
    }

    #[test]
    fn generalized_matches_current_reestimator_on_sample_tree() {
        use std::path::Path;

        use crate::phylo_info::PhyloInfoBuilder;

        let dir = Path::new("data/tkf/reestimate/");
        let phylo = PhyloInfoBuilder::with_attrs(dir.join("masa.fasta"), dir.join("tree.newick"))
            .build_with_ancestors()
            .unwrap();
        let model = TKF92IndelModel::new(&[1.0, 2.0, 0.3]).unwrap();
        for node_id in ["N192", "N193", "N312", "N380"] {
            let v2 = phylo.tree.by_id(node_id).idx;
            let v1 = phylo.tree.parent(&v2).unwrap();
            let mut old_cost = TKFIndelCostBuilder::new(model.clone(), phylo.clone()).build();
            let mut new_cost = TKFIndelCostBuilder::new(model.clone(), phylo.clone()).build();
            let mut old_rng = FakeGenerator::default();
            let mut new_rng = FakeGenerator::default();
            let old_logl = super::super::EdgeSeqsReestimator::new(&mut old_cost, &mut old_rng)
                .reestimate(&v2)
                .unwrap();
            let new_logl = GeneralizedEdgeReestimator::new(&mut new_cost, &mut new_rng)
                .reestimate(&[v1, v2])
                .unwrap();
            assert_relative_eq!(old_logl, new_logl, epsilon = 1e-7);
            assert_relative_eq!(
                TreeSearchCost::cost(&old_cost),
                TreeSearchCost::cost(&new_cost),
                epsilon = 1e-7
            );
        }
    }

    fn spr_test_phylo() -> PhyloInfo<MASA> {
        let tree = tree!("(((A:1.0,B:1.0)I1:1.0,C:1.0)I2:1.0,(D:1.0,E:1.0)I3:1.0)R;");
        let seqs = Sequences::new_unchecked(vec![
            record!("R", b"A--AA"),
            record!("I2", b"A--AA"),
            record!("I3", b"A-AA-"),
            record!("I1", b"AA--A"),
            record!("A", b"AA--A"),
            record!("B", b"AA--A"),
            record!("C", b"A--A-"),
            record!("D", b"A-AA-"),
            record!("E", b"A-AA-"),
        ]);
        MASA::from_aligned_with_ancestral(seqs, tree).unwrap()
    }

    #[test]
    fn tkf_rspr_update_reestimates_whole_path() {
        for regraft_id in ["D", "I3"] {
            let phylo = spr_test_phylo();
            phylo.check_dollos_constraint().unwrap();
            let model = TKF92IndelModel::new(&[0.4, 0.5, 0.8]).unwrap();
            let mut cost = TKFIndelCostBuilder::new(model.clone(), phylo).build();
            let _ = TreeSearchCost::cost(&cost);

            let prune = cost.phylo.tree.by_id("A").idx;
            let regraft = cost.phylo.tree.by_id(regraft_id).idx;
            let new_tree = rooted_spr(&cost.phylo.tree, &prune, &regraft).unwrap();
            cost.update_tree(new_tree);

            cost.phylo.check_dollos_constraint().unwrap();
            let after = TreeSearchCost::cost(&cost);
            assert!(after.is_finite(), "rSPR TKF logl is not finite: {after}");
            let fresh = TKFIndelCostBuilder::new(model, cost.phylo.clone()).build();
            assert_relative_eq!(after, TreeSearchCost::cost(&fresh), epsilon = 1e-8);
        }
    }

    #[test]
    fn tkf_rspr_optimiser_is_compatible() {
        fn assert_compatible<C: Compatible<RsprOptimiser>>() {}
        assert_compatible::<TKFIndelCost<TKF92IndelModel, MASA>>();
        assert_compatible::<crate::tkf_model::TKFCost<JC69, TKF92IndelModel, MASA>>();

        let phylo = spr_test_phylo();
        let model = TKF92IndelModel::new(&[0.4, 0.5, 0.8]).unwrap();
        let cost = TKFIndelCostBuilder::new(model, phylo).build();
        let base_cost = TreeSearchCost::cost(&cost);
        let prune = cost.phylo.tree.by_id("A").idx;
        let info = RsprOptimiser::new(2)
            .best_move_at_location(base_cost, &cost, &prune)
            .unwrap();
        assert!(info.cost.is_finite());
    }

    #[test]
    fn tkf91_and_fixed_tkf92_rspr_updates() {
        use crate::tkf_model::{TKF91IndelModel, TKF92FixedIndelModel};

        for model91 in [TKF91IndelModel::new(&[0.4, 0.8]).unwrap()] {
            let phylo = spr_test_phylo();
            let mut cost = TKFIndelCostBuilder::new(model91.clone(), phylo).build();
            let _ = TreeSearchCost::cost(&cost);
            let prune = cost.phylo.tree.by_id("A").idx;
            let regraft = cost.phylo.tree.by_id("D").idx;
            let new_tree = rooted_spr(&cost.phylo.tree, &prune, &regraft).unwrap();
            cost.update_tree(new_tree);
            cost.phylo.check_dollos_constraint().unwrap();
            let after = TreeSearchCost::cost(&cost);
            assert!(after.is_finite());
            let fresh = TKFIndelCostBuilder::new(model91, cost.phylo.clone()).build();
            assert_relative_eq!(after, TreeSearchCost::cost(&fresh), epsilon = 1e-8);
        }

        let fixed = TKF92FixedIndelModel::new(&[0.4, 0.5, 0.8], vec![5]).unwrap();
        let phylo = spr_test_phylo();
        let mut cost = TKFIndelCostBuilder::new(fixed.clone(), phylo).build();
        let _ = TreeSearchCost::cost(&cost);
        let prune = cost.phylo.tree.by_id("A").idx;
        let regraft = cost.phylo.tree.by_id("I3").idx;
        let new_tree = rooted_spr(&cost.phylo.tree, &prune, &regraft).unwrap();
        cost.update_tree(new_tree);
        cost.phylo.check_dollos_constraint().unwrap();
        let after = TreeSearchCost::cost(&cost);
        assert!(after.is_finite());
        let fresh = TKFIndelCostBuilder::new(fixed, cost.phylo.clone()).build();
        assert_relative_eq!(after, TreeSearchCost::cost(&fresh), epsilon = 1e-8);
    }

    #[test]
    fn tkf_cost_updates_r_estimation_after_rspr() {
        let phylo = spr_test_phylo();
        let model = TKF92IndelModel::new(&[0.4, 0.5, 0.8]).unwrap();
        let subst = SubstModel::<JC69>::new(&[0.25; 4], &[]).unwrap();
        let mut cost = TKFCostBuilder::new(subst.clone(), model.clone(), phylo)
            .build()
            .unwrap();
        let _ = TreeSearchCost::cost(&cost);

        let prune = cost.tree().by_id("A").idx;
        let regraft = cost.tree().by_id("D").idx;
        let new_tree = rooted_spr(cost.tree(), &prune, &regraft).unwrap();
        cost.update_tree(new_tree);

        let after = TreeSearchCost::cost(&cost);
        assert!(after.is_finite());
        let new_phylo = PhyloInfo {
            msa: cost.masa().clone(),
            tree: cost.tree().clone(),
        };
        let fresh = TKFCostBuilder::new(subst, model, new_phylo)
            .build()
            .unwrap();
        assert_relative_eq!(after, TreeSearchCost::cost(&fresh), epsilon = 1e-8);
    }
}
