//! Generic dynamic programming over the columns of a pairwise alignment.

use crate::transducer::machine::{EdgeMachine, PairState};

/// How to accumulate over the hidden state paths of a transducer.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Accum {
    /// Sum over hidden state paths (the forward algorithm). In log-space this is
    /// a `logsumexp`, yielding the marginal log-probability of the alignment.
    Forward,
    /// Keep only the best hidden state path (the Viterbi algorithm), i.e. decode.
    Viterbi,
}

/// Returns `ln(exp(a) + exp(b))` without overflow or underflow.
#[inline]
pub fn logsumexp(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        return b;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    let (hi, lo) = if a > b { (a, b) } else { (b, a) };
    hi + (lo - hi).exp().ln_1p()
}

#[inline]
fn combine(accum: Accum, a: f64, b: f64) -> f64 {
    match accum {
        Accum::Forward => logsumexp(a, b),
        Accum::Viterbi => a.max(b),
    }
}

/// A maximal run of pairwise-alignment columns with the same [`PairState`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PairBlock {
    /// The pair state shared by every column in the block.
    pub state: PairState,
    /// Number of columns in the block.
    pub len: usize,
}

/// Computes the forward score of a block-compressed pairwise alignment.
///
/// Each [`PairBlock`] is a run of `len` columns with constant pair state. For
/// machines with one emitting state per [`PairState`] class (the case for the
/// shipped TKF92/Alifritz/H20 machines), the hidden state path is uniquely
/// determined by the pair-state sequence. Within a block the first column uses
/// the entry transition and the remaining `len - 1` columns use the diagonal
/// self-transition of that state, so the whole block is folded into one step.
///
/// If a machine has several states per class, the blocks are expanded and the
/// ordinary per-column forward pass is used as a fallback.
pub(crate) fn ln_block_path_score(machine: &EdgeMachine, blocks: &[PairBlock]) -> f64 {
    if blocks.is_empty() {
        return machine.ln_start_to_end();
    }
    let n_states = machine.n_states();
    let mut state_for_class = [usize::MAX; 3];
    for state in 0..n_states {
        let class = machine.class(state) as usize;
        if state_for_class[class] != usize::MAX {
            return ln_block_path_score_fallback(machine, blocks);
        }
        state_for_class[class] = state;
    }
    if state_for_class.iter().any(|&state| state == usize::MAX) {
        return ln_block_path_score_fallback(machine, blocks);
    }

    let state_of = |pair_state: PairState| state_for_class[pair_state as usize];
    let first = blocks[0];
    let first_state = state_of(first.state);
    let mut total = machine.ln_start(first_state);
    if first.len > 1 {
        total += (first.len - 1) as f64 * machine.ln_trans(first_state, first_state);
    }
    let mut previous = first_state;
    for block in &blocks[1..] {
        let state = state_of(block.state);
        if state == previous {
            total += block.len as f64 * machine.ln_trans(state, state);
        } else {
            total += machine.ln_trans(previous, state);
            if block.len > 1 {
                total += (block.len - 1) as f64 * machine.ln_trans(state, state);
            }
        }
        previous = state;
    }
    total + machine.ln_end(previous)
}

fn ln_block_path_score_fallback(machine: &EdgeMachine, blocks: &[PairBlock]) -> f64 {
    let n_columns: usize = blocks.iter().map(|block| block.len).sum();
    let mut columns = Vec::with_capacity(n_columns);
    for block in blocks {
        columns.extend(std::iter::repeat(block.state).take(block.len));
    }
    ln_path_score(machine, &columns, Accum::Forward)
}

/// Computes the log score of a pairwise alignment, given as the sequence of
/// [`PairState`] columns (both-gap columns already removed), under `machine`.
///
/// For [`Accum::Forward`] this is the marginal log-probability over all hidden
/// state paths that emit exactly these columns; for [`Accum::Viterbi`] it is the
/// log score of the single best such path.
pub fn ln_path_score(machine: &EdgeMachine, columns: &[PairState], accum: Accum) -> f64 {
    if columns.is_empty() {
        return machine.ln_start_to_end();
    }
    let n = machine.n_states();
    let mut current = vec![f64::NEG_INFINITY; n];
    for (state, value) in current.iter_mut().enumerate() {
        if machine.class(state) == columns[0] {
            *value = machine.ln_start(state);
        }
    }
    for &column in &columns[1..] {
        let mut next = vec![f64::NEG_INFINITY; n];
        for (dest, dest_value) in next.iter_mut().enumerate() {
            if machine.class(dest) != column {
                continue;
            }
            let mut acc = f64::NEG_INFINITY;
            for (src, &src_value) in current.iter().enumerate() {
                if src_value == f64::NEG_INFINITY {
                    continue;
                }
                acc = combine(accum, acc, src_value + machine.ln_trans(src, dest));
            }
            *dest_value = acc;
        }
        current = next;
    }
    let mut total = f64::NEG_INFINITY;
    for (state, &value) in current.iter().enumerate() {
        if value == f64::NEG_INFINITY {
            continue;
        }
        total = combine(accum, total, value + machine.ln_end(state));
    }
    total
}

#[cfg(test)]
#[cfg_attr(coverage, coverage(off))]
mod private_tests {
    use approx::assert_relative_eq;

    use super::*;

    /// Reference implementation that explicitly enumerates all hidden state paths.
    fn brute_force(machine: &EdgeMachine, columns: &[PairState], accum: Accum) -> f64 {
        fn recurse(
            machine: &EdgeMachine,
            columns: &[PairState],
            idx: usize,
            previous: Option<usize>,
            accum: Accum,
        ) -> f64 {
            if idx == columns.len() {
                return match previous {
                    None => machine.ln_start_to_end(),
                    Some(state) => machine.ln_end(state),
                };
            }
            let mut total = f64::NEG_INFINITY;
            for state in 0..machine.n_states() {
                if machine.class(state) != columns[idx] {
                    continue;
                }
                let step = match previous {
                    None => machine.ln_start(state),
                    Some(prev) => machine.ln_trans(prev, state),
                };
                if step == f64::NEG_INFINITY {
                    continue;
                }
                let rest = recurse(machine, columns, idx + 1, Some(state), accum);
                if rest == f64::NEG_INFINITY {
                    continue;
                }
                total = combine(accum, total, step + rest);
            }
            total
        }
        recurse(machine, columns, 0, None, accum)
    }

    fn test_machine() -> EdgeMachine {
        let class = vec![PairState::Match, PairState::Insert, PairState::Delete];
        let ln_start = vec![0.8f64.ln(), 0.1f64.ln(), 0.1f64.ln()];
        let ln_end = vec![0.9f64.ln(), 0.05f64.ln(), 0.05f64.ln()];
        let transitions: [[f64; 3]; 3] = [[0.7, 0.2, 0.1], [0.5, 0.4, 0.1], [0.6, 0.3, 0.1]];
        EdgeMachine::from_fn(
            class,
            ln_start,
            ln_end,
            |src, dest| transitions[src][dest].ln(),
            0.01f64.ln(),
        )
    }

    #[test]
    fn ln_path_score_matches_brute_force_forward() {
        let machine = test_machine();
        let cases = [
            vec![],
            vec![PairState::Match],
            vec![PairState::Insert],
            vec![PairState::Delete],
            vec![PairState::Match, PairState::Insert, PairState::Match],
            vec![PairState::Delete, PairState::Delete],
            vec![PairState::Insert, PairState::Delete, PairState::Match],
            vec![
                PairState::Match,
                PairState::Match,
                PairState::Insert,
                PairState::Delete,
                PairState::Match,
            ],
        ];
        for columns in cases {
            assert_relative_eq!(
                ln_path_score(&machine, &columns, Accum::Forward),
                brute_force(&machine, &columns, Accum::Forward)
            );
            assert_relative_eq!(
                ln_path_score(&machine, &columns, Accum::Viterbi),
                brute_force(&machine, &columns, Accum::Viterbi)
            );
        }
    }

    #[test]
    fn viterbi_is_at_most_forward() {
        let machine = test_machine();
        let columns = vec![
            PairState::Match,
            PairState::Insert,
            PairState::Match,
            PairState::Delete,
            PairState::Match,
        ];
        assert!(
            ln_path_score(&machine, &columns, Accum::Viterbi)
                <= ln_path_score(&machine, &columns, Accum::Forward)
        );
    }

    #[test]
    fn logsumexp_handles_infinities_and_order() {
        assert_eq!(logsumexp(f64::NEG_INFINITY, 3.0), 3.0);
        assert_eq!(logsumexp(3.0, f64::NEG_INFINITY), 3.0);
        assert_relative_eq!(
            logsumexp(-2.0f64.ln(), -2.0f64.ln()),
            -0.0f64,
            epsilon = 1e-12
        );
        assert_relative_eq!(logsumexp(1.0, 2.0), logsumexp(2.0, 1.0));
    }

    #[test]
    fn deterministic_machine_behaves_like_single_path() {
        // A machine whose only reachable path for a valid column sequence is unique
        // should give the same score for Forward and Viterbi.
        let class = vec![PairState::Match];
        let machine =
            EdgeMachine::from_fn(class, vec![(-1.0f64)], vec![(-2.0f64)], |_, _| -0.5, 0.0);
        let columns = vec![PairState::Match; 4];
        let expected = -1.0 + (-0.5) * 3.0 - 2.0;
        assert_relative_eq!(ln_path_score(&machine, &columns, Accum::Forward), expected);
        assert_relative_eq!(ln_path_score(&machine, &columns, Accum::Viterbi), expected);
    }

    fn blocks_of(columns: &[PairState]) -> Vec<PairBlock> {
        let mut blocks: Vec<PairBlock> = Vec::new();
        for &state in columns {
            match blocks.last_mut() {
                Some(last) if last.state == state => last.len += 1,
                _ => blocks.push(PairBlock { state, len: 1 }),
            }
        }
        blocks
    }

    #[test]
    fn block_score_matches_column_forward_score() {
        let machine = test_machine();
        let cases = [
            vec![],
            vec![PairState::Match],
            vec![PairState::Match; 5],
            vec![PairState::Insert, PairState::Insert, PairState::Insert],
            vec![
                PairState::Match,
                PairState::Insert,
                PairState::Insert,
                PairState::Match,
            ],
            vec![
                PairState::Delete,
                PairState::Delete,
                PairState::Insert,
                PairState::Match,
                PairState::Match,
            ],
        ];
        for columns in cases {
            let blocks = blocks_of(&columns);
            assert_relative_eq!(
                ln_block_path_score(&machine, &blocks),
                ln_path_score(&machine, &columns, Accum::Forward)
            );
        }
    }

    #[test]
    fn block_score_handles_adjacent_same_state_blocks() {
        let machine = test_machine();
        let blocks = [
            PairBlock {
                state: PairState::Match,
                len: 2,
            },
            PairBlock {
                state: PairState::Match,
                len: 3,
            },
        ];
        let columns = vec![PairState::Match; 5];
        assert_relative_eq!(
            ln_block_path_score(&machine, &blocks),
            ln_path_score(&machine, &columns, Accum::Forward)
        );
    }

    #[test]
    fn block_score_falls_back_for_multiple_states_per_class() {
        let class = vec![
            PairState::Match,
            PairState::Match,
            PairState::Insert,
            PairState::Delete,
        ];
        let machine = EdgeMachine::from_fn(
            class,
            vec![-1.0, -2.0, -1.5, -1.2],
            vec![-0.5, -0.4, -0.6, -0.7],
            |src, dest| -((src * 4 + dest) as f64) * 0.1,
            -3.0,
        );
        let columns = vec![
            PairState::Match,
            PairState::Match,
            PairState::Insert,
            PairState::Delete,
            PairState::Delete,
        ];
        assert_relative_eq!(
            ln_block_path_score(&machine, &blocks_of(&columns)),
            ln_path_score(&machine, &columns, Accum::Forward)
        );
    }
}
