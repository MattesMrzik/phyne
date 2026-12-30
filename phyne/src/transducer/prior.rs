//! Node priors: root priors and edge parent priors (normalisers).

use std::fmt::Display;

use crate::alignment::Mapping;

use super::TransducerParams;

/// Run-length encoded presence pattern of a node's mapping.
///
/// The structure depends only on the alignment and is cached independently of
/// model parameters. Evaluating a [`NodePrior`] from it avoids rescanning the
/// full mapping whenever parameters change.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PresenceBlocks {
    runs: Vec<(bool, usize)>,
}

impl PresenceBlocks {
    pub(crate) fn from_mapping(mapping: &Mapping) -> Self {
        let mut runs: Vec<(bool, usize)> = Vec::new();
        for position in mapping {
            let present = position.is_some();
            match runs.last_mut() {
                Some(last) if last.0 == present => last.1 += 1,
                _ => runs.push((present, 1)),
            }
        }
        PresenceBlocks { runs }
    }
}

fn repeat_context(next: impl Fn(usize) -> usize, mut context: usize, len: usize) -> usize {
    for _ in 0..len {
        let next_context = next(context);
        if next_context == context {
            return context;
        }
        context = next_context;
    }
    context
}

fn repeat_present_run<P: NodePrior>(
    prior: &P,
    params: &P::Params,
    mut context: usize,
    len: usize,
) -> (f64, usize) {
    let mut total = 0.0;
    let mut steps = 0;
    while steps < len {
        total += prior.increment(context, params);
        steps += 1;
        let next_context = prior.next_context(context, true);
        if next_context == context {
            total += (len - steps) as f64 * prior.increment(context, params);
            break;
        }
        context = next_context;
    }
    (total, context)
}

/// Evaluates a prior from cached presence blocks, using the same linear
/// potential definition as [`NodePrior::ln_prior`].
pub(crate) fn ln_prior_from_blocks<P: NodePrior>(
    prior: &P,
    blocks: &PresenceBlocks,
    params: &P::Params,
) -> f64 {
    let mut total = prior.base(params);
    let mut context = 0usize;
    for &(has_char, len) in &blocks.runs {
        if has_char {
            let (add, next) = repeat_present_run(prior, params, context, len);
            total += add;
            context = next;
        } else {
            context = repeat_context(|ctx| prior.next_context(ctx, false), context, len);
        }
    }
    total
}

/// A prior (or normaliser) over a node's sequence, expressed as a linear
/// potential: an empty sequence contributes `base`, the first character of a
/// "unit" contributes `start`, and every further character contributes `step`.
///
/// The same trait is used for the root prior and for the edge parent prior
/// (normaliser); the two are independent, so they can be different types. The
/// parameters are owned by the [`Transducer`](super::Transducer) and passed in
/// on every call.
pub trait NodePrior: Clone + Display {
    /// The parameter layout this prior interprets.
    type Params: TransducerParams;

    /// Prior of a complete observed sequence, given the node's mapping.
    ///
    /// The mapping encodes the node's presence pattern (`Some` = a character at
    /// that alignment column); each prior decides how to summarise it, e.g. via
    /// the fragment lengths or the sequence length.
    fn ln_prior(&self, mapping: &Mapping, params: &Self::Params) -> f64;

    /// Contribution of an empty sequence.
    fn base(&self, params: &Self::Params) -> f64;

    /// Contribution of the first character of a unit.
    fn start(&self, params: &Self::Params) -> f64;

    /// Contribution of every further character of a unit.
    fn step(&self, params: &Self::Params) -> f64;

    /// Number of persistent context bits this prior needs across columns.
    /// Stateless priors override this to `0`.
    fn context_bits(&self) -> usize {
        1
    }

    /// Advances the persistent context by one column and returns the new value.
    ///
    /// The prior decides what the bit means: the previous column's presence
    /// (fragment-based priors) or whether any character has been placed yet
    /// (sequence-length priors).
    fn next_context(&self, prev_context: usize, has_char: bool) -> usize;

    /// Weight of a character at a column, given the persistent context.
    ///
    /// Gaps contribute nothing; the empty-sequence contribution is
    /// [`NodePrior::base`]. The default pays `start` on the first character of a
    /// unit (context bit 0 clear) and `step` afterwards, but a prior with more
    /// context bits or another rule can override it.
    fn increment(&self, prev_context: usize, params: &Self::Params) -> f64 {
        if prev_context & 1 == 0 {
            self.start(params)
        } else {
            self.step(params)
        }
    }
}

#[cfg(test)]
#[cfg_attr(coverage, coverage(off))]
mod private_tests {
    use approx::assert_relative_eq;

    use super::*;
    use crate::tkf_model::transducer::{
        FragmentAwarePrior, FragmentLengthPrior, SeqLenPrior, Tkf92Params, ZeroPrior,
    };
    use crate::transducer::TransducerParams;

    fn mapping_from_presence(presence: &[bool]) -> Mapping {
        let mut next = 0usize;
        presence
            .iter()
            .map(|&present| {
                if present {
                    let position = next;
                    next += 1;
                    Some(position)
                } else {
                    None
                }
            })
            .collect()
    }

    fn check_prior<P: NodePrior>(prior: &P, params: &P::Params) {
        let patterns: [&[bool]; 6] = [
            &[],
            &[false, false, false],
            &[true],
            &[true, true, true, true],
            &[
                false, true, true, false, true, false, false, true, true, true,
            ],
            &[true, false, true, false, true],
        ];
        for presence in patterns {
            let mapping = mapping_from_presence(presence);
            let blocks = PresenceBlocks::from_mapping(&mapping);
            assert_relative_eq!(
                ln_prior_from_blocks(prior, &blocks, params),
                prior.ln_prior(&mapping, params),
                epsilon = 1e-12
            );
        }
    }

    #[test]
    fn cached_blocks_match_prior_evaluations() {
        let params = Tkf92Params::from_slice(&[1.0, 2.0, 0.3]);
        check_prior(&FragmentAwarePrior, &params);
        check_prior(&FragmentLengthPrior, &params);
        check_prior(&SeqLenPrior, &params);
        check_prior(&ZeroPrior, &params);
    }
}
