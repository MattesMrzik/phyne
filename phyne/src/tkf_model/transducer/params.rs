//! TKF92 parameters in a fixed, typed layout.

use std::fmt::Display;

use log::warn;

use crate::likelihood::{ParamRange, PARAM_RANGE_UNIT_INTERVAL_EXCLUSIVE};
use crate::tkf_model::tkf_indel::{
    valid_lambda_mu, valid_r, DEFAULT_LAMBDA, DEFAULT_MU, DEFAULT_R,
};
use crate::transducer::TransducerParams;

/// Search coordinates exposed to the optimisers: `[ratio, rate, r]`, where
/// `ratio = lambda / mu` and `rate = (lambda + mu) / 2`.
const SEARCH_PARAM_COUNT: usize = 3;
const RATIO: usize = 0;
const RATE: usize = 1;
const R: usize = 2;
const LAMBDA: usize = 3;
const MU: usize = 4;

/// The TKF92 parameters.
///
/// Mirrors [`TKF92IndelModel`](crate::tkf_model::TKF92IndelModel): the model is
/// constructed from the atomic `[lambda, mu, r]`, while the optimisers see the
/// helper coordinates `[lambda/mu, (lambda+mu)/2, r]`. The atomic parameters and
/// the helper coordinates are kept in sync on every [`TransducerParams::set`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tkf92Params([f64; 5]);

impl Tkf92Params {
    /// The insertion rate `lambda`.
    pub fn lambda(&self) -> f64 {
        self.0[LAMBDA]
    }

    /// The deletion rate `mu`.
    pub fn mu(&self) -> f64 {
        self.0[MU]
    }

    /// The fragment length parameter `r`.
    pub fn r(&self) -> f64 {
        self.0[R]
    }

    /// The helper coordinate `lambda / mu`.
    pub fn ratio(&self) -> f64 {
        self.0[RATIO]
    }

    /// The helper coordinate `(lambda + mu) / 2`.
    pub fn rate(&self) -> f64 {
        self.0[RATE]
    }

    /// Builds the atomic parameters and their helper coordinates.
    fn from_atomic(lambda: f64, mu: f64, r: f64) -> Self {
        Self([lambda / mu, (lambda + mu) / 2.0, r, lambda, mu])
    }

    /// Recomputes the helper coordinates from the atomic parameters.
    fn sync_helpers_with_params(&mut self) {
        self.0[RATIO] = self.0[LAMBDA] / self.0[MU];
        self.0[RATE] = (self.0[LAMBDA] + self.0[MU]) / 2.0;
    }

    /// Recomputes the atomic parameters from the helper coordinates.
    fn sync_params_with_helpers(&mut self) {
        let ratio = self.0[RATIO];
        let rate = self.0[RATE];
        self.0[LAMBDA] = 2.0 * rate * ratio / (1.0 + ratio);
        self.0[MU] = 2.0 * rate / (1.0 + ratio);
    }
}

impl TransducerParams for Tkf92Params {
    /// Interprets the slice as the atomic `[lambda, mu, r]`. Invalid parameters
    /// are replaced by defaults.
    fn from_slice(params: &[f64]) -> Self {
        // An empty slice means "use the defaults"; do not warn about zeros that
        // were never supplied.
        if params.is_empty() {
            return Self::from_atomic(DEFAULT_LAMBDA, DEFAULT_MU, DEFAULT_R);
        }
        let mut values = [0.0; 3];
        let n = params.len().min(3);
        values[..n].copy_from_slice(&params[..n]);
        let [mut lambda, mut mu, mut r] = values;
        let ratio = DEFAULT_LAMBDA / DEFAULT_MU;

        if lambda <= 0.0 && mu <= 0.0 {
            warn!(
                "Both lambda and mu must be positive. Setting lambda to {DEFAULT_LAMBDA} \
                 and mu to {DEFAULT_MU}."
            );
            lambda = DEFAULT_LAMBDA;
            mu = DEFAULT_MU;
        } else if lambda <= 0.0 {
            lambda = ratio * mu;
            warn!(
                "Tried to set lambda to an invalid value. Setting lambda to \
                 {ratio}*mu = {lambda}."
            );
        } else if mu <= lambda {
            mu = lambda / ratio;
            warn!("Tried to set mu to an invalid value. Setting mu to lambda/{ratio} = {mu}.");
        }

        if valid_lambda_mu(lambda, mu).is_err() {
            warn!(
                "Invalid TKF92 parameters lambda = {lambda}, mu = {mu}. Falling back to \
                 the defaults {DEFAULT_LAMBDA}, {DEFAULT_MU}."
            );
            lambda = DEFAULT_LAMBDA;
            mu = DEFAULT_MU;
        }
        if valid_r(r).is_err() {
            warn!("Invalid TKF92 parameter r = {r}. Falling back to the default {DEFAULT_R}.");
            r = DEFAULT_R;
        }

        Self::from_atomic(lambda, mu, r)
    }

    /// The optimiser coordinates `[lambda/mu, (lambda+mu)/2, r]`.
    fn as_slice(&self) -> &[f64] {
        &self.0[..SEARCH_PARAM_COUNT]
    }

    fn set(&mut self, idx: usize, value: f64) {
        match idx {
            RATIO | RATE => {
                self.0[idx] = value;
                self.sync_params_with_helpers();
            }
            R => self.0[R] = value,
            LAMBDA | MU => {
                self.0[idx] = value;
                self.sync_helpers_with_params();
            }
            _ => panic!("invalid TKF92 parameter index: {idx}"),
        }
    }

    fn range(&self, idx: usize) -> ParamRange {
        match idx {
            RATIO => (f64::EPSILON, 1.0 - f64::EPSILON),
            RATE => (f64::EPSILON, f64::MAX),
            R => PARAM_RANGE_UNIT_INTERVAL_EXCLUSIVE,
            LAMBDA => (f64::EPSILON, self.mu() - f64::EPSILON),
            MU => (self.lambda() + f64::EPSILON, f64::MAX),
            _ => panic!("invalid TKF92 parameter index: {idx}"),
        }
    }
}

impl Default for Tkf92Params {
    /// The validated defaults (`DEFAULT_LAMBDA`, `DEFAULT_MU`, `DEFAULT_R`).
    fn default() -> Self {
        Self::from_slice(&[])
    }
}

impl Display for Tkf92Params {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "lambda = {}, mu = {}, r = {}",
            self.lambda(),
            self.mu(),
            self.r()
        )
    }
}

#[cfg(test)]
#[cfg_attr(coverage, coverage(off))]
mod private_tests {
    use super::*;
    use crate::tkf_model::tkf_indel::{DEFAULT_LAMBDA, DEFAULT_MU, DEFAULT_R};

    #[test]
    fn default_params_match_the_tkf_model_defaults() {
        let p = Tkf92Params::default();
        assert_eq!(p.lambda(), DEFAULT_LAMBDA);
        assert_eq!(p.mu(), DEFAULT_MU);
        assert_eq!(p.r(), DEFAULT_R);
        assert_eq!(p.ratio(), DEFAULT_LAMBDA / DEFAULT_MU);
        assert_eq!(p.rate(), (DEFAULT_LAMBDA + DEFAULT_MU) / 2.0);
    }

    #[test]
    fn search_slice_is_ratio_rate_r() {
        let p = Tkf92Params::from_slice(&[1.0, 2.0, 0.5]);
        assert_eq!(p.as_slice(), &[0.5, 1.5, 0.5]);
    }

    #[test]
    fn set_lambda_updates_helpers() {
        let mut p = Tkf92Params::from_slice(&[1.0, 2.0, 0.5]);
        p.set(LAMBDA, 0.5);
        assert_eq!(p.lambda(), 0.5);
        assert_eq!(p.mu(), 2.0);
        assert_eq!(p.r(), 0.5);
        assert_eq!(p.ratio(), 0.25);
        assert_eq!(p.rate(), 1.25);
    }

    #[test]
    fn set_mu_updates_helpers() {
        let mut p = Tkf92Params::from_slice(&[1.0, 2.0, 0.5]);
        p.set(MU, 3.0);
        assert_eq!(p.lambda(), 1.0);
        assert_eq!(p.mu(), 3.0);
        assert_eq!(p.r(), 0.5);
        assert_eq!(p.ratio(), 1.0 / 3.0);
        assert_eq!(p.rate(), 2.0);
    }

    #[test]
    fn set_ratio_updates_atomic_params_keeping_rate() {
        let mut p = Tkf92Params::from_slice(&[1.0, 5.0, 0.5]);
        let rate = p.rate();
        p.set(RATIO, 0.5);
        assert_eq!(p.rate(), rate);
        assert_eq!(p.lambda(), 2.0 * rate * 0.5 / 1.5);
        assert_eq!(p.mu(), 2.0 * rate / 1.5);
        assert_eq!(p.r(), 0.5);
    }

    #[test]
    fn set_rate_updates_atomic_params_keeping_ratio() {
        let mut p = Tkf92Params::from_slice(&[1.0, 5.0, 0.5]);
        let ratio = p.ratio();
        p.set(RATE, 3.0);
        assert_eq!(p.ratio(), ratio);
        assert_eq!(p.lambda(), 2.0 * 3.0 * ratio / (1.0 + ratio));
        assert_eq!(p.mu(), 2.0 * 3.0 / (1.0 + ratio));
        assert_eq!(p.r(), 0.5);
    }

    #[test]
    fn set_r_keeps_atomic_and_helpers() {
        let mut p = Tkf92Params::from_slice(&[1.0, 2.0, 0.5]);
        p.set(R, 0.25);
        assert_eq!(p.r(), 0.25);
        assert_eq!(p.lambda(), 1.0);
        assert_eq!(p.mu(), 2.0);
        assert_eq!(p.ratio(), 0.5);
        assert_eq!(p.rate(), 1.5);
    }

    #[test]
    fn setting_helpers_does_not_drift() {
        let mut a = Tkf92Params::from_slice(&[1.0, 2.0, 0.3]);
        let mut b = a;
        a.set(RATE, f64::EPSILON);
        a.set(RATE, 2.0);
        b.set(RATE, 2.0);
        assert_eq!(a, b);

        let mut a = Tkf92Params::from_slice(&[1.0, 2.0, 0.3]);
        let mut b = a;
        a.set(RATIO, 1.0 - f64::EPSILON);
        a.set(RATIO, 0.5);
        b.set(RATIO, 0.5);
        assert_eq!(a, b);
    }

    #[test]
    fn param_ranges_match_the_tkf_model() {
        let p = Tkf92Params::from_slice(&[1.0, 2.0, 0.5]);
        assert_eq!(p.range(RATIO), (f64::EPSILON, 1.0 - f64::EPSILON));
        assert_eq!(p.range(RATE), (f64::EPSILON, f64::MAX));
        assert_eq!(p.range(R), PARAM_RANGE_UNIT_INTERVAL_EXCLUSIVE);
        assert_eq!(p.range(LAMBDA), (f64::EPSILON, 2.0 - f64::EPSILON));
        assert_eq!(p.range(MU), (1.0 + f64::EPSILON, f64::MAX));
    }

    #[test]
    #[should_panic]
    fn invalid_param_index_panics() {
        Tkf92Params::default().range(SEARCH_PARAM_COUNT + 2);
    }
}
