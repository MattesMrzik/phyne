//! Typed parameter vectors of transducer models.

use std::fmt::Display;

use crate::likelihood::ParamRange;

/// The parameters of a transducer model, in a fixed, typed layout.
///
/// Strategies ([`PairMachine`](super::PairMachine),
/// [`NodePrior`](super::NodePrior)) are handed this typed value, so a machine and
/// its priors cannot disagree about the index layout. The optimisers see the flat
/// slice from [`TransducerParams::as_slice`].
pub trait TransducerParams: Clone + Display {
    /// Builds the parameters from the model's natural parameter slice (e.g.
    /// `[lambda, mu, r]` for TKF92), validating them.
    fn from_slice(params: &[f64]) -> Self;

    /// The flat parameter vector the optimisers act on. These may be derived
    /// coordinates rather than the natural parameters, e.g. `[ratio, rate, r]`
    /// for TKF92.
    fn as_slice(&self) -> &[f64];

    /// Sets the parameter at `idx`.
    fn set(&mut self, idx: usize, value: f64);

    /// The valid range for the parameter at `idx`, inclusive.
    fn range(&self, idx: usize) -> ParamRange;
}
