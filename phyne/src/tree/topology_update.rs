use crate::tree::NodeIdx::{self, Internal};
use crate::tree::Tree;

/// Returns the node's children in a fixed order, so child sets can be compared
/// independently of their storage order.
pub(crate) fn sorted_children(tree: &Tree, node: &NodeIdx) -> Vec<NodeIdx> {
    let mut children = tree.children(node).clone();
    children.sort_unstable();
    children
}

/// Returns the undirected path from `start` to `end` in `tree`, including both
/// endpoints.
pub(crate) fn tree_path(tree: &Tree, start: NodeIdx, end: NodeIdx) -> Vec<NodeIdx> {
    let mut start_chain = Vec::new();
    let mut current = Some(start);
    while let Some(node) = current {
        start_chain.push(node);
        if node == tree.root {
            break;
        }
        current = tree.parent(&node);
    }

    let mut end_chain = Vec::new();
    current = Some(end);
    while let Some(node) = current {
        if let Some(position) = start_chain.iter().position(|candidate| *candidate == node) {
            let mut path = start_chain[..=position].to_vec();
            path.extend(end_chain.iter().rev().copied());
            return path;
        }
        end_chain.push(node);
        if node == tree.root {
            break;
        }
        current = tree.parent(&node);
    }
    unreachable!("start and end belong to the same tree")
}

/// Validates a topology update and returns the internal nodes that must be
/// re-estimated.
///
/// Only a single rooted NNI or rooted rSPR is supported. Their changed child
/// sets are internal nodes lying on one path: for an rSPR this is the path
/// from `prune_par` to `prune_grandparent` in the new tree (including any
/// intermediate nodes), and for an NNI it is the affected parent-child pair.
pub(crate) fn topology_update_path(old_tree: &Tree, new_tree: &Tree) -> Vec<NodeIdx> {
    let changed: Vec<NodeIdx> = old_tree
        .iter()
        .filter(|node| sorted_children(old_tree, &node.idx) != sorted_children(new_tree, &node.idx))
        .map(|node| node.idx)
        .collect();

    assert!(
        !changed.is_empty(),
        "tree update changed topology without changing any node's children"
    );
    assert!(
        changed.len() <= 3,
        "unsupported topology update: child sets changed at {} nodes",
        changed.len()
    );

    let mut path = Vec::new();
    for (index, start) in changed.iter().enumerate() {
        for end in changed.iter().skip(index + 1) {
            let candidate = tree_path(new_tree, *start, *end);
            if candidate.len() > path.len() {
                path = candidate;
            }
        }
    }
    if path.is_empty() {
        path.push(changed[0]);
    }
    assert!(
        changed.iter().all(|node| path.contains(node)),
        "unsupported topology update: affected internal nodes do not lie on a \
         single path"
    );
    assert!(
        path.iter().all(|node| matches!(node, Internal(_))),
        "unsupported topology update: re-estimation path contains a leaf"
    );
    path
}
