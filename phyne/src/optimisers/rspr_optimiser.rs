use std::collections::VecDeque;
use std::fmt::Display;

use itertools::Itertools;
use log::info;

use crate::likelihood::TreeSearchCost;
use crate::optimisers::move_optimiser::{MoveCostInfo, MoveOptimiser};
use crate::optimisers::spr_optimiser::{available_regraft_locations, calc_best_regraft_cost};
use crate::tree::{NodeIdx, Tree};
use crate::Result;

/// A restricted SPR move optimiser that only considers regraft locations within a
/// maximum SPR radius from the prune location.
#[derive(Clone, Debug)]
pub struct RsprOptimiser {
    r: usize,
}

impl RsprOptimiser {
    /// Creates a new rSPR optimiser with the given maximum SPR radius.
    ///
    /// The radius follows the conventional SPR-radius counting used by tools such as
    /// RAxML and IQ-TREE: it is the number of branch steps between the pruning position
    /// and the regrafting branch, after suppressing the root and the parent of the
    /// pruned subtree. A radius of `1` includes local NNI-style regrafts, while larger
    /// radii expand the neighbourhood up to full SPR. A radius of `0` yields no moves.
    pub fn new(r: usize) -> Self {
        RsprOptimiser { r }
    }
}

impl MoveOptimiser for RsprOptimiser {
    fn move_locations<'a, C: TreeSearchCost + Display + Send + Clone + Display>(
        &self,
        cost: &'a C,
    ) -> impl Iterator<Item = &'a NodeIdx> {
        cost.tree()
            .preorder()
            .iter()
            .filter(|&n| *n != cost.tree().root)
    }

    fn best_move_at_location<C: TreeSearchCost + Clone + Display + Send>(
        &self,
        base_cost: f64,
        cost: &C,
        node_idx: &NodeIdx,
    ) -> Result<MoveCostInfo> {
        let tree = cost.tree();
        if tree.children(&tree.root).contains(node_idx) {
            // due to topology change the current node may have become the direct child of root
            // so the move is no longer possible
            return Ok(MoveCostInfo::new(base_cost, tree.clone()));
        }

        let regraft_locations = regraft_locations_within(tree, node_idx, self.r);
        info!(
            "Node {node_idx:?}: trying to regraft within radius {}",
            self.r
        );
        calc_best_regraft_cost(base_cost, *node_idx, regraft_locations, cost)
    }
}

impl Display for RsprOptimiser {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "rSPR(r={})", self.r)
    }
}

/// Returns all valid regraft locations for `prune_location` whose conventional SPR radius
/// is at most `r`.
fn regraft_locations_within(tree: &Tree, prune_location: &NodeIdx, r: usize) -> Vec<NodeIdx> {
    let (prune_parent, prune_sibling, distances) = prune_position_distances(tree, prune_location);
    available_regraft_locations(tree, prune_location)
        .filter(|&&node| {
            let (edge_start, edge_end) =
                regraft_edge_endpoints(tree, &node, &prune_parent, &prune_sibling);
            let distance =
                distances[usize::from(edge_start)].min(distances[usize::from(edge_end)]) + 1;
            distance <= r
        })
        .copied()
        .collect_vec()
}

/// Computes distances in the tree after pruning `prune_location` from the endpoints of the
/// new edge created by suppressing the prune parent.
///
/// The root is treated as an unrooted degree-two node, i.e. suppressed by connecting its two
/// children. Returns the prune parent, prune sibling, and distances from both endpoints of
/// the merged edge (prune sibling and the parent side of the prune parent).
fn prune_position_distances(
    tree: &Tree,
    prune_location: &NodeIdx,
) -> (NodeIdx, NodeIdx, Vec<usize>) {
    let prune_parent = tree.parent(prune_location).expect("prune node has parent");
    let prune_sibling = tree
        .sibling(prune_location)
        .expect("prune node has sibling");
    let grandparent = tree.parent(&prune_parent).expect("prune parent has parent");
    let parent_side = if grandparent == tree.root {
        tree.sibling(&prune_parent)
            .expect("prune parent has root sibling")
    } else {
        grandparent
    };

    let mut distances = vec![usize::MAX; tree.len()];
    let mut queue = VecDeque::new();
    distances[usize::from(prune_sibling)] = 0;
    queue.push_back(prune_sibling);
    if distances[usize::from(parent_side)] == usize::MAX {
        distances[usize::from(parent_side)] = 0;
        queue.push_back(parent_side);
    }

    while let Some(node) = queue.pop_front() {
        let next_distance = distances[usize::from(node)] + 1;
        let mut neighbors = Vec::with_capacity(tree.children(&node).len() + 1);
        if let Some(parent) = tree.parent(&node) {
            neighbors.push(parent);
        }
        neighbors.extend(tree.children(&node).iter().copied());

        for neighbor in neighbors {
            let mut mapped = neighbor;
            if mapped == tree.root {
                mapped = tree.sibling(&node).expect("child of root has root sibling");
            }
            if mapped == prune_parent {
                mapped = if node == prune_sibling {
                    parent_side
                } else {
                    prune_sibling
                };
            }
            if mapped == tree.root || mapped == prune_parent || mapped == node {
                continue;
            }
            let mapped_idx = usize::from(mapped);
            if distances[mapped_idx] == usize::MAX {
                distances[mapped_idx] = next_distance;
                queue.push_back(mapped);
            }
        }
    }

    (prune_parent, prune_sibling, distances)
}

/// Returns the endpoints of the regraft edge for `regraft_location` in the equivalent
/// unrooted tree where the root is suppressed and the prune parent is removed.
fn regraft_edge_endpoints(
    tree: &Tree,
    regraft_location: &NodeIdx,
    prune_parent: &NodeIdx,
    prune_sibling: &NodeIdx,
) -> (NodeIdx, NodeIdx) {
    let regraft = *regraft_location;
    let regraft_parent = tree.parent(&regraft).expect("regraft node has parent");
    let mut mapped_parent = if regraft_parent == tree.root {
        tree.sibling(&regraft)
            .expect("child of root has root sibling")
    } else {
        regraft_parent
    };
    if mapped_parent == *prune_parent {
        mapped_parent = *prune_sibling;
    }
    (regraft, mapped_parent)
}

#[cfg(test)]
#[cfg_attr(coverage, coverage(off))]
mod private_rspr_tests {
    use hashbrown::HashSet;

    use super::*;
    use crate::alignment::{Alignment, Sequences, MSA};
    use crate::substitution_models::{SubstModel, SubstitutionCostBuilder as SCB, JC69};
    use crate::{record_wo_desc as record, tree};

    fn node_id_set(tree: &Tree, nodes: Vec<NodeIdx>) -> HashSet<String> {
        nodes
            .into_iter()
            .map(|node| tree.node_id(&node).to_string())
            .collect()
    }

    fn expected_id_set(ids: &[&str]) -> HashSet<String> {
        ids.iter().map(|id| (*id).to_string()).collect()
    }

    #[test]
    fn prune_position_distances_contract_root_and_prune_parent() {
        let tree =
            tree!("((((((A:1.0,B:1.0)E:1.0,C:1.0)F:1.0,D:1.0)G:1.0,H:1.0)I:1.0,J:1.0)K:1.0);");
        let prune = tree.idx("A");
        let (prune_parent, prune_sibling, distances) = prune_position_distances(&tree, &prune);

        assert_eq!(prune_parent, tree.idx("E"));
        assert_eq!(prune_sibling, tree.idx("B"));
        assert_eq!(distances[usize::from(tree.idx("B"))], 0);
        assert_eq!(distances[usize::from(tree.idx("F"))], 0);
        assert_eq!(distances[usize::from(tree.idx("C"))], 1);
        assert_eq!(distances[usize::from(tree.idx("G"))], 1);
        assert_eq!(distances[usize::from(tree.idx("D"))], 2);
        assert_eq!(distances[usize::from(tree.idx("I"))], 2);
        assert_eq!(distances[usize::from(tree.idx("H"))], 3);
        assert_eq!(distances[usize::from(tree.idx("J"))], 3);
        assert_eq!(distances[usize::from(tree.idx("A"))], usize::MAX);
        assert_eq!(distances[usize::from(tree.idx("E"))], usize::MAX);
        assert_eq!(distances[usize::from(tree.idx("K"))], usize::MAX);
    }

    #[test]
    fn regraft_locations_respect_radius() {
        let tree =
            tree!("((((((A:1.0,B:1.0)E:1.0,C:1.0)F:1.0,D:1.0)G:1.0,H:1.0)I:1.0,J:1.0)K:1.0);");
        let prune = tree.idx("A");

        assert_eq!(regraft_locations_within(&tree, &prune, 0), Vec::new());

        let within_1 = regraft_locations_within(&tree, &prune, 1);
        assert_eq!(node_id_set(&tree, within_1), expected_id_set(&["F", "C"]));

        let within_2 = regraft_locations_within(&tree, &prune, 2);
        assert_eq!(
            node_id_set(&tree, within_2),
            expected_id_set(&["F", "C", "G", "D"])
        );

        let within_3 = regraft_locations_within(&tree, &prune, 3);
        assert_eq!(
            node_id_set(&tree, within_3),
            expected_id_set(&["F", "C", "G", "D", "I", "H", "J"])
        );

        let within_large = regraft_locations_within(&tree, &prune, 100);
        let all_valid: HashSet<String> = available_regraft_locations(&tree, &prune)
            .map(|node| tree.node_id(node).to_string())
            .collect();
        assert_eq!(node_id_set(&tree, within_large), all_valid);
    }

    #[test]
    fn radius_one_includes_local_nni_regrafts() {
        let tree = tree!("(((A:1.0,B:1.0)E:1.0,(C:3.0,D:4.0)F:6.2)G:7.3);");
        let prune = tree.idx("A");
        let within_1 = regraft_locations_within(&tree, &prune, 1);

        assert_eq!(
            node_id_set(&tree, within_1),
            expected_id_set(&["F", "C", "D"])
        );
    }

    #[test]
    fn no_improvement_when_radius_too_small() {
        let tree = tree!("(((A:1.0,B:1.0)E:1.0,(C:1.0,D:1.0)F:1.0)G:1.0);");
        let seqs = Sequences::new_unchecked(vec![
            record!("A", b"CTATATATAC"),
            record!("B", b"ATATATATAA"),
            record!("C", b"TTATATATAT"),
            record!("D", b"TTATATATAT"),
        ]);
        let info = MSA::from_aligned(seqs, tree).unwrap();
        let cost = SCB::new(SubstModel::<JC69>::default(), info)
            .build()
            .unwrap();
        let prune = cost.tree().idx("A");
        let base_cost = cost.cost();

        let result = RsprOptimiser::new(0)
            .best_move_at_location(base_cost, &cost, &prune)
            .unwrap();

        assert_eq!(result.cost, base_cost);
        assert_eq!(result.tree, cost.tree().clone());
    }

    #[test]
    fn rspr_display() {
        assert_eq!(format!("{}", RsprOptimiser::new(4)), "rSPR(r=4)");
    }
}
