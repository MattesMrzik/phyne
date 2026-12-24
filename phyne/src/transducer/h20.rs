//! H20 (Holmes 2020) pair transducer for the general geometric indel (GGI) model.
//!
//! The H20 approximation describes a three-state Match/Insert/Delete pair HMM
//! whose transition probabilities are functions of evolutionary time `t` and the
//! GGI parameters `(lambda, mu, x, y)`. They are obtained by numerically solving
//! four ordinary differential equations for the expected transition counts
//! `(T_MM, T_MI, T_IM, T_DI)` derived by Holmes (2020), and then turning those
//! counts into the pair-HMM probabilities `a..r`:
//!
//! ```text
//! T(t) = (T_MM, T_MI, T_IM, T_DI),  T(0) = (1, 0, 0, 0)
//! SI(t) = exp(lambda*t/(1-x)) - 1
//! SD(t) = exp(mu*t/(1-y)) - 1
//! ```
//!
//! The finite-sequence boundary heuristic is the one from the paper's
//! supplementary material: start in Match and allow termination with weights
//! `1-b` (Match), `1-g` (Insert), `1-q` (Delete). A first column of any type is
//! obtained by the first transition out of Match, so `ln_start` is the log of
//! Match's transition row `[a, b, c]`.
//!
//! This is a conditional per-edge transducer with no extra root/parent
//! normalisation (`H20ZeroPrior`), matching the pair-HMM interpretation where
//! the ancestral sequence is observed in the MASA.

use std::cell::RefCell;
use std::fmt::Display;

use log::warn;
use nalgebra::SVector;
use ode_solvers::continuous_output_model::ContinuousOutputModel;
use ode_solvers::{Dopri5, System};

/// H20 ODE state with exponentially growing and decaying moments rescaled.
///
/// Layout:
/// `[TMM*E_a, TMI, TIM*E_b, TDM, TMD*E_c, TDI/E_m, TII/E_i, TID/E_m, TDD/E_d]`
/// where the two components that can decay use `E_a = exp(alpha_a*t)`,
/// `E_c = exp(alpha_c*t)`, `E_b = exp(beta*t)`, while the growing moments use
/// `E_i = exp(r_i*t)`, `E_d = exp(r_d*t)`, and
/// `E_m = exp(min(r_i, r_d)*t)`. Note that the scaled state stores
/// `TMM * E_a`, `TIM * E_b`, and `TMD * E_c` (so the inverse factors multiply
/// the stored values).
type H20State = SVector<f64, 9>;

use crate::alignment::Mapping;
use crate::likelihood::{ParamRange, PARAM_RANGE_POSITIVE};
use crate::transducer::{
    ComposedTransducer, EdgeMachine, NodePrior, PairMachine, PairState, TransducerParams,
};

/// Default GGI parameters used when invalid/partial input is supplied.
const DEFAULT_LAMBDA: f64 = 1.0;
const DEFAULT_MU: f64 = 1.0;
const DEFAULT_X: f64 = 0.5;
const DEFAULT_Y: f64 = 0.5;
/// `x`, `y` live in `[0, 1)`.
const EXTENSION_RANGE: ParamRange = (0.0, 1.0 - f64::EPSILON);

/// Adaptive DOPRI5 tolerances for the four-dimensional moments ODE.
const RTOL: f64 = 1e-11;
const ATOL: f64 = 1e-22;
/// Upper bound on the scaling exponents used for cached horizons.
const MAX_HORIZON_EXPONENT: f64 = 500.0;

/// The GGI/H20 parameters `[lambda, mu, x, y]`.
///
/// `lambda` and `mu` are positive insertion/deletion rates; `x` and `y` are
/// the geometric insertion/deletion extension probabilities in `[0, 1)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct H20Params([f64; 4]);

impl H20Params {
    /// Insertion rate `lambda`.
    pub fn lambda(&self) -> f64 {
        self.0[0]
    }

    /// Deletion rate `mu`.
    pub fn mu(&self) -> f64 {
        self.0[1]
    }

    /// Insertion length extension probability `x`.
    pub fn x(&self) -> f64 {
        self.0[2]
    }

    /// Deletion length extension probability `y`.
    pub fn y(&self) -> f64 {
        self.0[3]
    }
}

impl TransducerParams for H20Params {
    /// Invalid parameters are replaced by defaults (with a warning).
    fn from_slice(params: &[f64]) -> Self {
        if params.len() != 4 {
            warn!(
                "Expected 4 parameters for H20 model (lambda, mu, x, y), but got {}. \
                 Falling back to default values.",
                params.len()
            );
            return Self::default();
        }
        let mut values = [params[0], params[1], params[2], params[3]];
        if !(values[0].is_finite() && values[0] > 0.0) {
            warn!(
                "Invalid H20 insertion rate lambda = {}. Setting it to {}.",
                values[0], DEFAULT_LAMBDA
            );
            values[0] = DEFAULT_LAMBDA;
        }
        if !(values[1].is_finite() && values[1] > 0.0) {
            warn!(
                "Invalid H20 deletion rate mu = {}. Setting it to {}.",
                values[1], DEFAULT_MU
            );
            values[1] = DEFAULT_MU;
        }
        if !(values[2].is_finite() && (0.0..1.0).contains(&values[2])) {
            warn!(
                "Invalid H20 insertion extension x = {}. Setting it to {}.",
                values[2], DEFAULT_X
            );
            values[2] = DEFAULT_X;
        }
        if !(values[3].is_finite() && (0.0..1.0).contains(&values[3])) {
            warn!(
                "Invalid H20 deletion extension y = {}. Setting it to {}.",
                values[3], DEFAULT_Y
            );
            values[3] = DEFAULT_Y;
        }
        Self(values)
    }

    fn as_slice(&self) -> &[f64] {
        &self.0
    }

    fn set(&mut self, idx: usize, value: f64) {
        self.0[idx] = value;
    }

    fn range(&self, idx: usize) -> ParamRange {
        match idx {
            0 | 1 => PARAM_RANGE_POSITIVE,
            2 | 3 => EXTENSION_RANGE,
            _ => panic!("invalid H20 parameter index: {idx}"),
        }
    }
}

impl Default for H20Params {
    fn default() -> Self {
        Self([DEFAULT_LAMBDA, DEFAULT_MU, DEFAULT_X, DEFAULT_Y])
    }
}

impl Display for H20Params {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "H20: lambda = {}, mu = {}, x = {}, y = {}",
            self.lambda(),
            self.mu(),
            self.x(),
            self.y()
        )
    }
}

/// The derived transitions of the H20 three-state pair HMM.
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq)]
struct H20Transitions {
    a: f64,
    b: f64,
    c: f64,
    f: f64,
    g: f64,
    h: f64,
    p: f64,
    q: f64,
    r: f64,
}

/// Differential-equation right-hand side of the H20 expected transition counts.
#[derive(Clone, Copy, Debug)]
struct H20System {
    lambda: f64,
    mu: f64,
    x: f64,
    y: f64,
}

impl H20System {
    fn from_params(params: &H20Params) -> Self {
        Self {
            lambda: params.lambda(),
            mu: params.mu(),
            x: params.x(),
            y: params.y(),
        }
    }
}

#[derive(Clone, Copy)]
struct H20Scaling {
    r_i: f64,
    r_d: f64,
    r_min: f64,
    alpha_a: f64,
    beta: f64,
    alpha_c: f64,
    inv_ei: f64,
    inv_ed: f64,
    inv_emin: f64,
    inv_ea: f64,
    inv_eb: f64,
    inv_ec: f64,
    denom_i: f64,
    denom_d: f64,
}

/// Scaling factors for the exponentially growing and decaying H20 moments.
///
/// The decay exponents are chosen from the asymptotic regimes of the coupled
/// ODE so that the rescaled components stay bounded even when their raw
/// probabilities fall far below `f64` resolution.
fn h20_scaling(lambda: f64, mu: f64, x: f64, y: f64, t: f64) -> H20Scaling {
    let r_i = lambda / (1.0 - x);
    let r_d = mu / (1.0 - y);
    let r_min = r_i.min(r_d);
    let kappa = mu - (1.0 - y) * r_i;
    let alpha_a = (lambda + mu).min(r_i + kappa.max(0.0));
    let beta = kappa.max(0.0).min(lambda + mu);
    let alpha_c = (r_i - r_d).min(lambda).max(0.0);
    let xi = r_i * t;
    let xd = r_d * t;
    let xm = r_min * t;
    H20Scaling {
        r_i,
        r_d,
        r_min,
        alpha_a,
        beta,
        alpha_c,
        inv_ei: (-xi).exp(),
        inv_ed: (-xd).exp(),
        inv_emin: (-xm).exp(),
        inv_ea: (-alpha_a * t).exp(),
        inv_eb: (-beta * t).exp(),
        inv_ec: (-alpha_c * t).exp(),
        denom_i: -(-xi).exp_m1(),
        denom_d: -(-xd).exp_m1(),
    }
}

/// Returns the normalized weights `(h/(f+h), f/(f+h))` for the row-I
/// probabilities, avoiding overflow/underflow in the ratio between `TID` and
/// `TIM`.
fn normalized_weights(log_first: f64, log_second: f64) -> (f64, f64) {
    if log_first == f64::NEG_INFINITY && log_second == f64::NEG_INFINITY {
        (1.0, 0.0)
    } else if log_first >= log_second {
        let ratio = (log_second - log_first).exp();
        (1.0 / (1.0 + ratio), ratio / (1.0 + ratio))
    } else {
        let ratio = (log_first - log_second).exp();
        (ratio / (1.0 + ratio), 1.0 / (1.0 + ratio))
    }
}

/// Returns normalized weights `(h/(f+h), f/(f+h))` for row I.
fn insertion_weights(tim_scaled: f64, beta: f64, tid_s: f64, r_min: f64, t: f64) -> (f64, f64) {
    let log_tid = if tid_s > 0.0 {
        tid_s.ln() + r_min * t
    } else {
        f64::NEG_INFINITY
    };
    let log_tim = if tim_scaled > 0.0 {
        tim_scaled.ln() - beta * t
    } else {
        f64::NEG_INFINITY
    };
    normalized_weights(log_tid, log_tim)
}

/// Returns normalized weights `(p/(p+q), q/(p+q))` for row D.
fn deletion_weights(tdm: f64, tdi_s: f64, r_min: f64, t: f64) -> (f64, f64) {
    let log_tdm = if tdm > 0.0 {
        tdm.ln()
    } else {
        f64::NEG_INFINITY
    };
    let log_tdi = if tdi_s > 0.0 {
        tdi_s.ln() + r_min * t
    } else {
        f64::NEG_INFINITY
    };
    normalized_weights(log_tdm, log_tdi)
}

impl System<f64, H20State> for H20System {
    fn system(&self, t: f64, state: &H20State, dy: &mut H20State) {
        let lambda = self.lambda;
        let mu = self.mu;
        let x = self.x;
        let y = self.y;
        let sc = h20_scaling(lambda, mu, x, y, t);
        if t == 0.0 {
            let a = state[0];
            let b = state[1];
            let c = state[4];
            let f = 1.0 - x;
            let g = x;
            let h = 0.0;
            let (alpha_w, beta_w) = (0.0, 1.0);
            let (gamma, delta) = (1.0 - y, y);
            let denom = 1.0 - g * y;
            let hp_den = alpha_w * gamma + beta_w;
            let d0 = -a * (lambda + mu) + b * f * mu * (1.0 - y) / denom;
            let d1 = lambda * (a + c) - b * (f + h) * mu / denom;
            let d2 = a * lambda - f * mu * (c * delta + b) / (hp_den * denom);
            let d3 = mu * (c * g * delta + b * (1.0 - h * delta)) / (hp_den * denom);
            let dtdm = a * mu - b * f * mu * (1.0 - y) / denom
                + f * mu * (c * delta + b) / (hp_den * denom);
            let dtmd = a * mu - lambda * c + b * mu * (f * y + h) / denom;
            dy[0] = sc.alpha_a * a + d0;
            dy[1] = d1;
            dy[2] = sc.beta * state[2] + d2;
            dy[3] = dtdm;
            dy[4] = sc.alpha_c * c + dtmd;
            dy[5] = d3 - sc.r_min * state[5];
            dy[6] = sc.r_i - (d1 + d3) - sc.r_i * state[6];
            dy[7] = (d1 + d3 - d2) - sc.r_min * state[7];
            dy[8] = sc.r_d - (dtdm + d3) - sc.r_d * state[8];
            return;
        }
        let (a, b, c, f, g, h, _, _, _) = ratios_at_derivative_time(lambda, mu, x, y, t, state);
        let tdi_s = state[5];
        let tii_s = state[6];
        let tid_s = state[7];
        let tdd_s = state[8];
        let (alpha_w, beta_w) = insertion_weights(state[2], sc.beta, tid_s, sc.r_min, t);
        let (gamma, delta) = deletion_weights(state[3], tdi_s, sc.r_min, t);
        let denom = 1.0 - g * y;
        let hp_den = alpha_w * gamma + beta_w;
        let d1 = lambda * (a + c) - b * (f + h) * mu / denom;
        let d2 = a * lambda - f * mu * (c * delta + b) / (hp_den * denom);
        let d3 = mu * (c * g * delta + b * (1.0 - h * delta)) / (hp_den * denom);
        let dtdm =
            a * mu - b * f * mu * (1.0 - y) / denom + f * mu * (c * delta + b) / (hp_den * denom);

        // Fold all positive scaling exponents into time-dependent factors that
        // are guaranteed non-positive, so no scaled derivative ever constructs
        // an exploding exponential directly.
        let exp_a_f = ((sc.alpha_a - sc.beta - sc.r_i) * t).min(0.0).exp();
        dy[0] = (sc.alpha_a - lambda - mu) * state[0]
            + b * mu * (1.0 - y) / denom * state[2] * exp_a_f / sc.denom_i;

        let exp_beta_a = ((sc.beta - sc.alpha_a) * t).min(0.0).exp();
        let f_scaled_beta = state[2] * sc.inv_ei / sc.denom_i;
        dy[2] = sc.beta * state[2] + lambda * state[0] * exp_beta_a
            - f_scaled_beta * mu * (c * delta + b) / (hp_den * denom);

        let exp_c_a = ((sc.alpha_c - sc.alpha_a) * t).min(0.0).exp();
        let exp_c_f = ((sc.alpha_c - sc.beta - sc.r_i) * t).min(0.0).exp();
        let exp_c_h = ((sc.alpha_c + sc.r_min - sc.r_i) * t).min(0.0).exp();
        dy[4] = (sc.alpha_c - lambda) * state[4]
            + mu * state[0] * exp_c_a
            + b * mu * y / denom * state[2] * exp_c_f / sc.denom_i
            + b * mu / denom * tid_s * exp_c_h / sc.denom_i;

        dy[1] = d1; // TMI
        dy[3] = dtdm; // TDM
        dy[5] = d3 * sc.inv_emin - sc.r_min * tdi_s; // TDI / E_m
        dy[6] = sc.r_i - (d1 + d3) * sc.inv_ei - sc.r_i * tii_s; // TII / E_i
        dy[7] = (d1 + d3 - d2) * sc.inv_emin - sc.r_min * tid_s; // TID / E_m
        dy[8] = sc.r_d - (dtdm + d3) * sc.inv_ed - sc.r_d * tdd_s; // TDD / E_d
    }
}

/// Derives the nine ratio quantities used by the ODE right-hand side from the
/// scaled state and time.
fn ratios_at_derivative_time(
    lambda: f64,
    mu: f64,
    x: f64,
    y: f64,
    t: f64,
    state: &H20State,
) -> (f64, f64, f64, f64, f64, f64, f64, f64, f64) {
    let sc = h20_scaling(lambda, mu, x, y, t);
    let a = if t > 0.0 {
        state[0] * sc.inv_ea
    } else {
        state[0]
    };
    let b = state[1];
    let c = if t > 0.0 {
        state[4] * sc.inv_ec
    } else {
        state[4]
    };
    if t > 0.0 {
        let tim = state[2] * sc.inv_eb;
        let tdm = state[3];
        let tdi_s = state[5];
        let tii_s = state[6];
        let tid_s = state[7];
        let tdd_s = state[8];
        let (f, g, h) = if sc.denom_i > 0.0 {
            (
                tim * sc.inv_ei / sc.denom_i,
                tii_s / sc.denom_i,
                tid_s * ((sc.r_min - sc.r_i) * t).exp() / sc.denom_i,
            )
        } else {
            (1.0 - x, x, 0.0)
        };
        let (p, q, r) = if sc.denom_d > 0.0 {
            (
                tdm * sc.inv_ed / sc.denom_d,
                tdi_s * ((sc.r_min - sc.r_d) * t).exp() / sc.denom_d,
                tdd_s / sc.denom_d,
            )
        } else {
            (1.0 - y, y, 0.0)
        };
        (a, b, c, f, g, h, p, q, r)
    } else {
        // Exact t -> 0 limits in moments.h.
        (a, b, c, 1.0 - x, x, 0.0, 1.0 - y, y, 0.0)
    }
}

/// Derives the pair-HMM transition probabilities from the ODE state at `t`.
#[cfg(test)]
fn transitions_at(
    lambda: f64,
    mu: f64,
    x: f64,
    y: f64,
    t: f64,
    state: &H20State,
) -> H20Transitions {
    let (a, b, c, f, g, h, p, q, r) = ratios_at_derivative_time(lambda, mu, x, y, t, state);
    H20Transitions {
        a,
        b,
        c,
        f,
        g,
        h,
        p,
        q,
        r,
    }
}

#[cfg(test)]
fn log_prob(value: f64) -> f64 {
    if value > 0.0 {
        value.ln()
    } else {
        // Probabilities should be non-negative; tiny negative round-off is
        // treated as an exact zero.
        debug_assert!(value >= -1e-8, "negative transition probability: {value}");
        f64::NEG_INFINITY
    }
}

fn ln_positive(value: f64) -> f64 {
    if value > 0.0 {
        value.ln()
    } else {
        f64::NEG_INFINITY
    }
}

fn log_add_exp(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        return b;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    let (hi, lo) = if a >= b { (a, b) } else { (b, a) };
    hi + (1.0 + (lo - hi).exp()).ln()
}

/// Computes all nine H20 log transition probabilities directly from the scaled
/// state, avoiding underflow of exponentially small probabilities.
fn log_transitions_at(lambda: f64, mu: f64, x: f64, y: f64, t: f64, state: &H20State) -> [f64; 9] {
    let sc = h20_scaling(lambda, mu, x, y, t);
    let ln_a = ln_positive(state[0]) - sc.alpha_a * t;
    let ln_b = ln_positive(state[1]);
    let ln_c = ln_positive(state[4]) - sc.alpha_c * t;
    if t == 0.0 {
        return [
            ln_positive(state[0]),
            ln_positive(state[1]),
            ln_positive(state[4]),
            ln_positive(1.0 - x),
            ln_positive(x),
            f64::NEG_INFINITY,
            ln_positive(1.0 - y),
            ln_positive(y),
            f64::NEG_INFINITY,
        ];
    }
    let (ln_f, ln_g, ln_h) = if sc.denom_i > 0.0 {
        let ln_denom_i = sc.denom_i.ln();
        (
            ln_positive(state[2]) - (sc.beta + sc.r_i) * t - ln_denom_i,
            ln_positive(state[6]) - ln_denom_i,
            ln_positive(state[7]) + (sc.r_min - sc.r_i) * t - ln_denom_i,
        )
    } else {
        (ln_positive(1.0 - x), ln_positive(x), f64::NEG_INFINITY)
    };
    let (ln_p, ln_q, ln_r) = if sc.denom_d > 0.0 {
        let ln_denom_d = sc.denom_d.ln();
        (
            ln_positive(state[3]) - sc.r_d * t - ln_denom_d,
            ln_positive(state[5]) + (sc.r_min - sc.r_d) * t - ln_denom_d,
            ln_positive(state[8]) - ln_denom_d,
        )
    } else {
        (ln_positive(1.0 - y), ln_positive(y), f64::NEG_INFINITY)
    };
    [ln_a, ln_b, ln_c, ln_f, ln_g, ln_h, ln_p, ln_q, ln_r]
}

fn machine_from_log_transitions(ln_trans: [f64; 9]) -> EdgeMachine {
    let class = vec![PairState::Match, PairState::Insert, PairState::Delete];
    let ln_start = ln_trans[..3].to_vec();
    let ln_end = vec![
        log_add_exp(ln_trans[0], ln_trans[2]),
        log_add_exp(ln_trans[3], ln_trans[5]),
        log_add_exp(ln_trans[6], ln_trans[8]),
    ];
    EdgeMachine::new(
        class,
        ln_start,
        ln_trans.to_vec(),
        ln_end,
        log_add_exp(ln_trans[0], ln_trans[2]),
    )
}

#[cfg(test)]
fn machine_from_transitions(tr: H20Transitions) -> EdgeMachine {
    machine_from_log_transitions([
        log_prob(tr.a),
        log_prob(tr.b),
        log_prob(tr.c),
        log_prob(tr.f),
        log_prob(tr.g),
        log_prob(tr.h),
        log_prob(tr.p),
        log_prob(tr.q),
        log_prob(tr.r),
    ])
}

fn integrate_h20(params: &H20Params, time: f64) -> ContinuousOutputModel<f64, H20State> {
    let system = H20System::from_params(params);
    let initial = H20State::from([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    let mut stepper = Dopri5::new(system, 0.0, time, time, initial, RTOL, ATOL);
    let mut solution = ContinuousOutputModel::default();
    stepper
        .integrate_with_continuous_output_model(&mut solution)
        .unwrap_or_else(|err| panic!("H20 ODE integration failed for {params} t={time}: {err:?}"));
    solution
}

/// Cached dense ODE solution for a single parameter vector and horizon.
#[derive(Debug, Clone)]
struct H20SolutionCache {
    params: H20Params,
    solution: ContinuousOutputModel<f64, H20State>,
    t_max: f64,
}

/// Pair-machine strategy for the H20 three-state pair HMM.
///
/// The strategy caches one dense ODE solution per parameter vector up to the
/// largest branch length requested; evaluating another shorter edge length is
/// an interpolation lookup.
pub struct H20Machine {
    cache: RefCell<Option<H20SolutionCache>>,
}

impl Default for H20Machine {
    fn default() -> Self {
        Self {
            cache: RefCell::new(None),
        }
    }
}

impl Clone for H20Machine {
    fn clone(&self) -> Self {
        Self {
            cache: RefCell::new(self.cache.borrow().clone()),
        }
    }
}

impl std::fmt::Debug for H20Machine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("H20Machine").finish_non_exhaustive()
    }
}

impl Display for H20Machine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "H20 machine")
    }
}

impl H20Machine {
    /// Ensures the cached dense solution covers `time` for `params`.
    ///
    /// The solution is integrated to twice the largest requested time and is only
    /// replaced when the parameters change or a time larger than the cached
    /// horizon is requested. The horizon never shrinks.
    fn ensure_solution(&self, time: f64, params: &H20Params) {
        assert!(
            time.is_finite() && time >= 0.0,
            "H20 branch length must be finite and non-negative, got {time}"
        );
        if time == 0.0 {
            return;
        }
        let mut cache = self.cache.borrow_mut();
        let needs_solution = match cache.as_ref() {
            Some(entry) => entry.params != *params || time > entry.t_max,
            None => true,
        };
        if needs_solution {
            let max_rate =
                (params.lambda() / (1.0 - params.x())).max(params.mu() / (1.0 - params.y()));
            let safe_horizon = if max_rate.is_finite() && max_rate > 0.0 {
                MAX_HORIZON_EXPONENT / max_rate
            } else {
                f64::INFINITY
            };
            let horizon = (time * 2.0).min(safe_horizon).max(time);
            let solution = integrate_h20(params, horizon);
            *cache = Some(H20SolutionCache {
                params: *params,
                solution,
                t_max: horizon,
            });
        }
    }
}

impl PairMachine for H20Machine {
    type Params = H20Params;

    fn for_edge(&self, time: f64, params: &H20Params) -> EdgeMachine {
        assert!(
            time.is_finite() && time >= 0.0,
            "H20 branch length must be finite and non-negative, got {time}"
        );
        if time == 0.0 {
            let state = H20State::from([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
            let ln = log_transitions_at(
                params.lambda(),
                params.mu(),
                params.x(),
                params.y(),
                0.0,
                &state,
            );
            return machine_from_log_transitions(ln);
        }

        self.ensure_solution(time, params);
        let cache = self.cache.borrow();
        let entry = cache.as_ref().expect("cache was populated above");
        let state = match entry.solution.evaluate(time) {
            Some(state) => state,
            None => {
                // ode_solvers 0.6.2 can leave the dense output ending one ULP
                // below the horizon it was integrated to. Evaluate at the
                // stored upper bound instead of re-integrating; the time
                // difference is negligible compared with the ODE tolerance.
                let (_, upper) = entry.solution.bounds();
                debug_assert!(
                    time >= upper && time - upper <= upper.abs() * 1e-12 + f64::EPSILON,
                    "H20 dense output ending at {upper} does not cover time {time}"
                );
                entry
                    .solution
                    .evaluate(upper)
                    .expect("dense output upper bound should be evaluable")
            }
        };
        let ln = log_transitions_at(
            params.lambda(),
            params.mu(),
            params.x(),
            params.y(),
            time,
            &state,
        );
        machine_from_log_transitions(ln)
    }

    fn prepare_max_time(&self, max_time: f64, params: &H20Params) {
        self.ensure_solution(max_time, params);
    }
}

/// Zero sequence prior, used as both root and parent prior for H20.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct H20ZeroPrior;

impl NodePrior for H20ZeroPrior {
    type Params = H20Params;

    fn ln_prior(&self, _mapping: &Mapping, _params: &H20Params) -> f64 {
        0.0
    }

    fn base(&self, _params: &H20Params) -> f64 {
        0.0
    }

    fn start(&self, _params: &H20Params) -> f64 {
        0.0
    }

    fn step(&self, _params: &H20Params) -> f64 {
        0.0
    }

    fn context_bits(&self) -> usize {
        0
    }

    fn next_context(&self, prev_context: usize, _has_char: bool) -> usize {
        prev_context
    }
}

impl Display for H20ZeroPrior {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "no prior")
    }
}

/// H20 transducer: three-state pair machine with zero root and parent priors.
pub type H20Transducer = ComposedTransducer<H20Machine, H20ZeroPrior, H20ZeroPrior>;

impl H20Transducer {
    /// Creates the H20 transducer from `[lambda, mu, x, y]`, replacing invalid
    /// parameters by defaults.
    pub fn new(params: &[f64]) -> Self {
        ComposedTransducer::compose(H20Machine::default(), H20ZeroPrior, H20ZeroPrior, params)
    }
}

#[cfg(test)]
#[cfg_attr(coverage, coverage(off))]
mod private_tests {
    use std::collections::BTreeMap;

    use approx::assert_relative_eq;
    use rstest::rstest;

    use super::*;
    use crate::alignment::{AncestralAlignment, Sequences, MASA};
    use crate::transducer::{ln_path_score, Accum, Transducer, TransducerIndelCostBuilder};
    use crate::{record_wo_desc as record, tree};

    fn golden_moments() -> Vec<Vec<f64>> {
        let csv = include_str!("../../data/transducer/h20/moments_golden.csv");
        let mut rows = Vec::new();
        for line in csv.lines().skip(1).filter(|l| !l.trim().is_empty()) {
            let values: Vec<f64> = line
                .split(',')
                .map(|v| v.parse().expect("valid golden value"))
                .collect();
            assert_eq!(values.len(), 19, "unexpected golden row width");
            rows.push(values);
        }
        assert_eq!(rows.len(), 38);
        rows
    }

    /// Compares a log-probability against a golden *probability*.
    ///
    /// Probability-space absolute tolerance is important for near-saturated
    /// cases where a transition probability can be ~1e-17 (e.g. T_MM at
    /// lambda=mu=1, x=y=0.5, t=20); absolute solver tolerance can only give a
    /// modest relative accuracy there, while the contribution to a log
    /// likelihood is negligible.
    fn assert_ln_prob_matches(golden_prob: f64, actual_ln: f64, eps: f64, max_relative: f64) {
        if golden_prob <= 0.0 {
            assert!(
                !actual_ln.is_finite() || actual_ln <= -700.0,
                "expected ~0 probability (ln <= -700), got {actual_ln}"
            );
        } else {
            let actual = actual_ln.exp();
            assert_relative_eq!(
                actual,
                golden_prob,
                epsilon = eps,
                max_relative = max_relative
            );
        }
    }

    /// Fixed-step RK4 integration of the H20 moments, used to match the
    /// upstream `Moments` implementation at the same grid step.
    fn integrate_rk4_moments(params: &H20Params, time: f64, dt: f64) -> H20State {
        let system = H20System::from_params(params);
        let initial = H20State::from([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        let mut stepper = ode_solvers::Rk4::new(system, 0.0, initial, time, dt);
        stepper.integrate().expect("RK4 integration failed");
        *stepper
            .y_out()
            .last()
            .expect("RK4 produced at least the initial state")
    }

    fn unscaled_base_moments(params: &H20Params, time: f64, state: &H20State) -> [f64; 4] {
        let sc = h20_scaling(params.lambda(), params.mu(), params.x(), params.y(), time);
        [
            state[0] * sc.inv_ea,
            state[1],
            state[2] * sc.inv_eb,
            state[5] / sc.inv_emin,
        ]
    }

    fn unscaled_extra_moments(params: &H20Params, time: f64, state: &H20State) -> [f64; 5] {
        let sc = h20_scaling(params.lambda(), params.mu(), params.x(), params.y(), time);
        [
            state[3],
            state[4] * sc.inv_ec,
            state[6] / sc.inv_ei,
            state[7] / sc.inv_emin,
            state[8] / sc.inv_ed,
        ]
    }

    #[test]
    fn golden_moments_and_transitions_match_reference() {
        for row in golden_moments() {
            let (lambda, mu, x, y, time, dt) = (row[0], row[1], row[2], row[3], row[4], row[5]);
            let golden_state = [row[6], row[7], row[8], row[9]];
            let golden_probs = &row[10..19];
            // golden_probs order: a, b, c, f, g, h, p, q, r.

            let params = H20Params::from_slice(&[lambda, mu, x, y]);
            assert_eq!(
                params.as_slice(),
                &[lambda, mu, x, y],
                "valid golden parameters must be preserved"
            );

            // 1. Equation/RHS check at the reference fixed step: our RK4 with
            // the same grid must reproduce the upstream `Moments` state.
            let rk_state = integrate_rk4_moments(&params, time, dt);
            let rk_base = unscaled_base_moments(&params, time, &rk_state);
            for (&actual, &expected) in rk_base.iter().zip(golden_state.iter()) {
                assert_relative_eq!(actual, expected, epsilon = 1e-5, max_relative = 1e-5);
            }
            // The upstream golden file stores the four base moments and the
            // nine probabilities. Recover the five extra numerators from those
            // golden probabilities to verify the augmented state components.
            let si = (lambda * time / (1.0 - x)).exp_m1();
            let sd = (mu * time / (1.0 - y)).exp_m1();
            let golden_extra = [
                golden_probs[6] * sd, // TDM = p * SD
                golden_probs[2],      // TMD = c
                golden_probs[4] * si, // TII = g * SI
                golden_probs[5] * si, // TID = h * SI
                golden_probs[8] * sd, // TDD = r * SD
            ];
            let rk_extra = unscaled_extra_moments(&params, time, &rk_state);
            for (&actual, &expected) in rk_extra.iter().zip(golden_extra.iter()) {
                assert_relative_eq!(actual, expected, epsilon = 1e-5, max_relative = 1e-5);
            }
            let rk_trans = transitions_at(lambda, mu, x, y, time, &rk_state);
            let rk_probs = [
                rk_trans.a, rk_trans.b, rk_trans.c, rk_trans.f, rk_trans.g, rk_trans.h, rk_trans.p,
                rk_trans.q, rk_trans.r,
            ];
            for (&actual, &expected) in rk_probs.iter().zip(golden_probs.iter()) {
                assert_relative_eq!(actual, expected, epsilon = 1e-7, max_relative = 1e-7);
            }

            // 2. Production adaptive DOPRI5 solve: raw moments and all log
            // weights of our edge machine.
            let solution = if time == 0.0 {
                None
            } else {
                Some(integrate_h20(&params, time))
            };
            let state = match &solution {
                Some(model) => {
                    let value = model.evaluate(time).expect("time is in range");
                    unscaled_base_moments(&params, time, &value)
                }
                None => [1.0, 0.0, 0.0, 0.0],
            };
            for (&actual, &expected) in state.iter().zip(golden_state.iter()) {
                assert_relative_eq!(actual, expected, epsilon = 1e-9, max_relative = 1e-9);
            }

            let machine = H20Machine::default().for_edge(time, &params);
            let (a, b, c, f, g, h, p, q, r) = (
                golden_probs[0],
                golden_probs[1],
                golden_probs[2],
                golden_probs[3],
                golden_probs[4],
                golden_probs[5],
                golden_probs[6],
                golden_probs[7],
                golden_probs[8],
            );
            // Start row is Match's transition row.
            for (state_idx, expected) in [a, b, c].into_iter().enumerate() {
                assert_ln_prob_matches(expected, machine.ln_start(state_idx), 1e-9, 1e-7);
            }
            let expected_trans = [a, b, c, f, g, h, p, q, r];
            for src in 0..3 {
                for dest in 0..3 {
                    assert_ln_prob_matches(
                        expected_trans[src * 3 + dest],
                        machine.ln_trans(src, dest),
                        1e-9,
                        1e-7,
                    );
                }
            }
            // Finite-sequence heuristic end weights: 1-b, 1-g, 1-q; empty path 1-b.
            for (state_idx, expected) in [1.0 - b, 1.0 - g, 1.0 - q].into_iter().enumerate() {
                assert_ln_prob_matches(expected, machine.ln_end(state_idx), 1e-9, 1e-7);
            }
            assert_ln_prob_matches(1.0 - b, machine.ln_start_to_end(), 1e-9, 1e-7);
        }
    }

    #[test]
    fn chopzone_probabilities_match_golden_reference() {
        let csv = include_str!("../../data/transducer/h20/chopzone_golden.csv");
        // Group by (lambda, mu, x, y, time, dt, max_len).
        type Key = (u64, u64, u64, u64, u64, u64, usize);
        let mut groups: BTreeMap<Key, Vec<(usize, usize, f64)>> = BTreeMap::new();
        for line in csv.lines().skip(1).filter(|l| !l.trim().is_empty()) {
            let fields: Vec<&str> = line.split(',').collect();
            assert_eq!(fields.len(), 10);
            let values: Vec<f64> = fields[..6].iter().map(|v| v.parse().unwrap()).collect();
            let key: Key = (
                values[0].to_bits(),
                values[1].to_bits(),
                values[2].to_bits(),
                values[3].to_bits(),
                values[4].to_bits(),
                values[5].to_bits(),
                fields[6].parse().unwrap(),
            );
            groups.entry(key).or_default().push((
                fields[7].parse().unwrap(),
                fields[8].parse().unwrap(),
                fields[9].parse().unwrap(),
            ));
        }
        assert_eq!(groups.len(), 6);

        for ((lb, mb, xb, yb, tb, dtb, max_len), entries) in groups {
            let lambda = f64::from_bits(lb);
            let mu = f64::from_bits(mb);
            let x = f64::from_bits(xb);
            let y = f64::from_bits(yb);
            let time = f64::from_bits(tb);
            let _dt = f64::from_bits(dtb);
            let params = H20Params::from_slice(&[lambda, mu, x, y]);
            let machine = H20Machine::default().for_edge(time, &params);
            let computed = chop_zone_probs(&machine, max_len);
            let mut seen = vec![vec![false; max_len + 1]; max_len + 1];
            for (i, j, expected) in entries {
                seen[i][j] = true;
                assert_relative_eq!(
                    computed[i][j],
                    expected,
                    epsilon = 1e-8,
                    max_relative = 1e-8
                );
            }
            assert!(seen.iter().flatten().all(|&s| s));
        }
    }

    /// Reimplementation of upstream `MID_HMM::chopZoneLikelihoods` from the
    /// machine transitions, used to compare against the golden chop-zone CSVs.
    fn chop_zone_probs(machine: &EdgeMachine, max_len: usize) -> Vec<Vec<f64>> {
        let p = |src, dst| match machine.ln_trans(src, dst) {
            f64::NEG_INFINITY => 0.0,
            v => v.exp(),
        };
        let a = p(0, 0);
        let b = p(0, 1);
        let c = p(0, 2);
        let f = p(1, 0);
        let g = p(1, 1);
        let h = p(1, 2);
        let pp = p(2, 0);
        let q = p(2, 1);
        let r = p(2, 2);

        let mut p_gap = vec![vec![0.0; max_len + 1]; max_len + 1];
        let mut fwd = vec![vec![[0.0f64; 2]; max_len + 1]; 2];
        for i in 0..=max_len {
            let row = i % 2;
            for j in 0..=max_len {
                let ins = if i == 0 {
                    0.0
                } else {
                    let prev = (i - 1) % 2;
                    let base = if i == 1 && j == 0 { b } else { 0.0 };
                    base + fwd[prev][j][1] * q + fwd[prev][j][0] * g
                };
                fwd[row][j][0] = ins;
                let del = if j == 0 {
                    0.0
                } else {
                    let base = if j == 1 && i == 0 { c } else { 0.0 };
                    base + fwd[row][j - 1][0] * h + fwd[row][j - 1][1] * r
                };
                fwd[row][j][1] = del;
                p_gap[i][j] = if i == 0 && j == 0 {
                    a
                } else {
                    fwd[row][j][0] * f + fwd[row][j][1] * pp
                };
            }
        }
        p_gap
    }

    #[rstest]
    #[case(0.5, 1.1, 0.5)]
    #[case(0.5, 1.1, 2.0)]
    #[case(2.0, 0.4, 0.25)]
    #[case(1.0, 1.0, 1.0)]
    fn tkf91_limit_matches_closed_form(#[case] lambda: f64, #[case] mu: f64, #[case] time: f64) {
        let params = H20Params::from_slice(&[lambda, mu, 0.0, 0.0]);
        let machine = H20Machine::default().for_edge(time, &params);

        let alpha = (-mu * time).exp();
        let beta = if (lambda - mu).abs() < 1e-12 {
            lambda * time / (1.0 + lambda * time)
        } else {
            lambda * ((-lambda * time).exp() - (-mu * time).exp())
                / (mu * (-lambda * time).exp() - lambda * (-mu * time).exp())
        };
        let gamma = 1.0 - mu * beta / (lambda * (1.0 - alpha));
        let expected = [
            (1.0 - beta) * alpha,          // a
            beta,                          // b
            (1.0 - beta) * (1.0 - alpha),  // c
            (1.0 - beta) * alpha,          // f
            beta,                          // g
            (1.0 - beta) * (1.0 - alpha),  // h
            (1.0 - gamma) * alpha,         // p
            gamma,                         // q
            (1.0 - gamma) * (1.0 - alpha), // r
        ];
        for src in 0..3 {
            for dest in 0..3 {
                assert_ln_prob_matches(
                    expected[src * 3 + dest],
                    machine.ln_trans(src, dest),
                    1e-8,
                    1e-7,
                );
            }
        }
        for (state_idx, expected_start) in [expected[0], expected[1], expected[2]]
            .into_iter()
            .enumerate()
        {
            assert_ln_prob_matches(expected_start, machine.ln_start(state_idx), 1e-8, 1e-7);
        }
    }

    #[test]
    fn zero_branch_length_is_identity_on_matches() {
        let params = H20Params::default();
        let machine = H20Machine::default().for_edge(0.0, &params);
        // All-match alignment gets probability 1: start a=1, M->M a=1, end 1-b=1.
        assert_relative_eq!(
            ln_path_score(
                &machine,
                &[PairState::Match, PairState::Match, PairState::Match],
                Accum::Forward
            ),
            0.0,
            epsilon = 1e-12
        );
        // First column cannot be Insert/Delete at t=0.
        assert_eq!(
            ln_path_score(&machine, &[PairState::Insert], Accum::Forward),
            f64::NEG_INFINITY
        );
        assert_eq!(
            ln_path_score(&machine, &[PairState::Delete], Accum::Forward),
            f64::NEG_INFINITY
        );
        assert_eq!(
            ln_path_score(
                &machine,
                &[PairState::Match, PairState::Delete],
                Accum::Forward
            ),
            f64::NEG_INFINITY
        );
    }

    #[test]
    fn for_edge_handles_dense_output_endpoint_gap() {
        let params = H20Params::default();
        let time: f64 = 0.5;
        // Simulate the ode_solvers 0.6.2 state where the cached dense output
        // ends slightly below the horizon recorded as t_max.
        let upper_time = time * (1.0 - 1e-13);
        let solution = integrate_h20(&params, upper_time);
        assert!(solution.evaluate(time).is_none());

        let machine = H20Machine::default();
        *machine.cache.borrow_mut() = Some(H20SolutionCache {
            params,
            solution,
            t_max: time,
        });

        let result = machine.for_edge(time, &params);
        let fresh = H20Machine::default().for_edge(time, &params);
        assert!(result.ln_start_to_end().is_finite());
        for src in 0..3 {
            for dest in 0..3 {
                let a = result.ln_trans(src, dest);
                let b = fresh.ln_trans(src, dest);
                if a == f64::NEG_INFINITY || b == f64::NEG_INFINITY {
                    assert_eq!(a, b);
                } else {
                    assert_relative_eq!(a, b, epsilon = 1e-8, max_relative = 1e-8);
                }
            }
        }
    }

    #[test]
    fn large_exponential_rates_are_integrated_in_scaled_form() {
        let params = H20Params::from_slice(&[61.803_398_874_989_48, 1.0, 0.5, 0.5]);
        let time = 3.177_835_289_314_395;
        let machine = H20Machine::default();
        let _ = machine.for_edge(time, &params);
        let t_max = machine.cache.borrow().as_ref().unwrap().t_max;
        assert!(t_max >= time);
        assert!(t_max < 2.0 * time);
    }

    #[rstest]
    #[case(61.803_398_874_989_48, 1.0)]
    #[case(1.0, 61.803_398_874_989_48)]
    fn extreme_rate_ratios_remain_stable(#[case] lambda: f64, #[case] mu: f64) {
        let params = H20Params::from_slice(&[lambda, mu, 0.5, 0.5]);
        let time = 7.450_417_838_500_363;
        let machine = H20Machine::default().for_edge(time, &params);
        assert!(machine.ln_start_to_end().is_finite());
        for src in 0..3 {
            assert!(machine.ln_start(src).is_finite());
            assert!(machine.ln_end(src).is_finite());
            for dest in 0..3 {
                assert!(
                    machine.ln_trans(src, dest).is_finite(),
                    "src={src} dest={dest}: {}",
                    machine.ln_trans(src, dest)
                );
            }
        }
    }

    #[test]
    fn high_precision_scaling_golden() {
        let csv = include_str!("../../data/transducer/h20/scaling_golden.csv");
        for (row_idx, line) in csv
            .lines()
            .skip(1)
            .filter(|l| !l.trim().is_empty())
            .enumerate()
        {
            let values: Vec<f64> = line
                .split(',')
                .map(|v| v.parse().expect("valid high-precision golden value"))
                .collect();
            assert_eq!(values.len(), 14, "unexpected scaling golden row width");
            let (lambda, mu, x, y, time) = (values[0], values[1], values[2], values[3], values[4]);
            let expected = &values[5..14];
            let params = H20Params::from_slice(&[lambda, mu, x, y]);
            let machine = H20Machine::default().for_edge(time, &params);
            for (idx, &ln) in expected.iter().enumerate() {
                let src = idx / 3;
                let dst = idx % 3;
                let actual = machine.ln_trans(src, dst);
                assert!(
                    actual.is_finite(),
                    "row {row_idx} transition ({src},{dst}) was not finite: {actual}"
                );
                assert!(
                    (actual - ln).abs() < 1e-5,
                    "row {row_idx} transition ({src},{dst}): actual {actual}, expected {ln}"
                );
            }
            assert!(machine.ln_start_to_end().is_finite());
        }
    }

    #[rstest]
    #[case(0.1, 0.2)]
    #[case(0.5, 1.1)]
    #[case(0.01, 1.0)]
    fn tkf91_limit_cost_matches_tkf91_indel_cost(#[case] lambda: f64, #[case] mu: f64) {
        use crate::likelihood::ModelSearchCost;
        use crate::tkf_model::{TKF91IndelModel, TKFIndelCostBuilder};
        use crate::transducer::TransducerIndelCostBuilder;

        let cases = [
            (
                tree!("(A:0.5,B:0.5)R;"),
                vec![
                    record!("R", b"A-AAA"),
                    record!("A", b"AAA-A"),
                    record!("B", b"A-AAA"),
                ],
            ),
            (
                tree!("(A:0.5,B:0.5)R;"),
                vec![
                    record!("R", b"AAAA"),
                    record!("A", b"AAAA"),
                    record!("B", b"AAAA"),
                ],
            ),
            (
                tree!("(A:0.5,B:0.5)R;"),
                vec![
                    record!("R", b"AAA"),
                    record!("A", b"AAA"),
                    record!("B", b"AAA"),
                ],
            ),
            (
                tree!("((A:0.2,B:0.3)I:0.4,C:0.6)R;"),
                vec![
                    record!("R", b"A-AAA"),
                    record!("I", b"AAAAA"),
                    record!("A", b"A-A-A"),
                    record!("B", b"AAAAA"),
                    record!("C", b"A-AAA"),
                ],
            ),
        ];
        for (tree, seqs) in cases {
            let phylo =
                MASA::from_aligned_with_ancestral(Sequences::new_unchecked(seqs), tree).unwrap();
            // H20 has a zero root prior, so in the TKF91 limit it equals the
            // TKF91 joint cost with the root-sequence prior removed.
            let root_mapping = phylo.msa.ancestral_map(&phylo.tree.root);
            let root_len = root_mapping.iter().filter(|v| v.is_some()).count() as f64;
            let root_prior = (1.0 - lambda / mu).ln() + root_len * (lambda / mu).ln();

            let h20 = H20Transducer::new(&[lambda, mu, 0.0, 0.0]);
            let h20_cost = TransducerIndelCostBuilder::new(h20, phylo.clone()).build();
            let h20_logl = h20_cost.logl();

            let tkf = TKF91IndelModel::new(&[lambda, mu]).unwrap();
            let tkf_cost = TKFIndelCostBuilder::new(tkf, phylo).build();
            let tkf_conditional_logl = ModelSearchCost::cost(&tkf_cost) - root_prior;

            assert_relative_eq!(
                h20_logl,
                tkf_conditional_logl,
                epsilon = 1e-9,
                max_relative = 1e-9
            );
        }
    }

    #[test]
    fn raw_high_precision_oracle_matches_transition_logs() {
        let csv = include_str!("../../data/transducer/h20/raw_oracle_golden.csv");
        let rows: Vec<Vec<f64>> = csv
            .lines()
            .skip(1)
            .filter(|l| !l.trim().is_empty())
            .map(|line| {
                line.split(',')
                    .map(|v| v.parse().expect("valid raw-oracle golden value"))
                    .collect()
            })
            .collect();
        assert!(rows.len() >= 12, "expected a variety of oracle cases");
        for (row_idx, values) in rows.iter().enumerate() {
            assert_eq!(values.len(), 14, "unexpected raw-oracle row width");
            let (lambda, mu, x, y, time) = (values[0], values[1], values[2], values[3], values[4]);
            let expected = &values[5..14];
            let params = H20Params::from_slice(&[lambda, mu, x, y]);
            let machine = H20Machine::default().for_edge(time, &params);
            for (idx, &ln) in expected.iter().enumerate() {
                let src = idx / 3;
                let dst = idx % 3;
                let actual = machine.ln_trans(src, dst);
                assert!(
                    actual.is_finite(),
                    "row {row_idx} transition ({src},{dst}) was not finite: {actual}"
                );
                assert!(
                    (actual - ln).abs() < 1e-5,
                    "row {row_idx} transition ({src},{dst}): actual {actual}, expected {ln}"
                );
            }
            let expected_match_end = log_add_exp(expected[0], expected[2]);
            assert!((machine.ln_start_to_end() - expected_match_end).abs() < 1e-5);
            for state_idx in 0..3 {
                assert!(machine.ln_start(state_idx).is_finite());
                assert!(machine.ln_end(state_idx).is_finite());
            }
        }
    }

    #[test]
    fn cpp_golden_accurate_rows_match_direct_log_transitions() {
        let mut checked = 0;
        for row in golden_moments() {
            let time = row[4];
            let golden_probs = &row[10..19];
            // Restrict to well-conditioned rows where the upstream fixed-step
            // C++ RK4 values are not dominated by rounding/cancellation.
            if time == 0.0
                || golden_probs
                    .iter()
                    .any(|&p| !(1e-6..=0.999_999).contains(&p))
            {
                continue;
            }
            let params = H20Params::from_slice(&row[0..4]);
            let machine = H20Machine::default().for_edge(time, &params);
            for (idx, &golden_prob) in golden_probs.iter().enumerate() {
                let src = idx / 3;
                let dst = idx % 3;
                let actual = machine.ln_trans(src, dst);
                let expected = golden_prob.ln();
                assert!(
                    (actual - expected).abs() < 1e-5,
                    "lambda={} mu={} x={} y={} t={}: ({src},{dst}) actual={actual} expected={expected}",
                    row[0],
                    row[1],
                    row[2],
                    row[3],
                    time
                );
            }
            checked += 1;
        }
        assert!(
            checked >= 15,
            "expected at least 15 accurate C++ golden rows"
        );
    }

    #[test]
    fn match_end_weight_avoids_one_minus_b_cancellation() {
        let tr = H20Transitions {
            a: 1e-15,
            b: 1.0 + 1e-15,
            c: 1.5e-15,
            f: 0.1,
            g: 0.2,
            h: 0.3,
            p: 0.4,
            q: 0.5,
            r: 0.6,
        };
        assert!(1.0 - tr.b < 0.0);
        let machine = machine_from_transitions(tr);
        let expected = (tr.a + tr.c).ln();
        assert!(machine.ln_end(0).is_finite());
        assert_relative_eq!(machine.ln_end(0), expected, epsilon = 1e-12);
        assert_relative_eq!(machine.ln_start_to_end(), expected, epsilon = 1e-12);

        let params = H20Params::from_slice(&[50.105_971_129_540_116, 1.0, 0.5, 0.5]);
        let machine = H20Machine::default().for_edge(0.67, &params);
        assert!(machine.ln_end(0).is_finite());
        assert!(machine.ln_start_to_end().is_finite());
    }

    #[test]
    fn negative_roundoff_in_probability_rows_is_normalised() {
        // With one rate*time very large and the other tiny, cancellations in
        // the H20 moment ratios can make a row probability slightly negative.
        let params = H20Params::from_slice(&[1e12, 1.0, 0.5, 0.5]);
        let time = 1e-10;
        let solution = integrate_h20(&params, time * 2.0);
        let state = solution.evaluate(time).unwrap();
        let raw = ratios_at_derivative_time(1e12, 1.0, 0.5, 0.5, time, &state);
        assert!(
            [raw.0, raw.1, raw.2, raw.3, raw.4, raw.5, raw.6, raw.7, raw.8]
                .iter()
                .all(|&v| v >= -1e-12),
            "augmented ODE state should avoid negative probabilities, got {raw:?}"
        );

        let machine = H20Machine::default().for_edge(time, &params);
        assert!(!machine.ln_start_to_end().is_nan());
        for src in 0..3 {
            for dest in 0..3 {
                assert!(!machine.ln_trans(src, dest).is_nan());
            }
        }
    }

    #[test]
    fn small_rate_transition_ratios_stay_finite() {
        // Previously `exp(x) - 1` cancelled to 0 for tiny rates, and the
        // ratios divided by zero producing -inf transition probabilities.
        let state = H20State::from([0.9, 0.05, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        let ratios = ratios_at_derivative_time(1.0, 1e-20, 0.5, 0.5, 1.0, &state);
        for value in [ratios.3, ratios.4, ratios.5, ratios.6, ratios.7, ratios.8] {
            assert!(value.is_finite(), "ratio was not finite: {value}");
        }

        // ODE round-off can produce a tiny negative transition probability.
        let params = H20Params::from_slice(&[
            1.043_889_731_046_296_5,
            0.000_251_351_428_865_637_15,
            0.441_311_560_019_515_55,
            0.090_233_112_835_259_3,
        ]);
        let machine = H20Machine::default().for_edge(43.304_952_428_717_05, &params);
        assert!(!machine.ln_start_to_end().is_nan());
        for src in 0..3 {
            for dest in 0..3 {
                assert!(!machine.ln_trans(src, dest).is_nan());
            }
        }
    }

    #[test]
    fn clone_preserves_solution_cache() {
        let params = H20Params::default();
        let machine = H20Machine::default();
        let _ = machine.for_edge(0.5, &params);
        let original_t_max = machine.cache.borrow().as_ref().map(|entry| entry.t_max);

        let cloned = machine.clone();
        let cloned_t_max = cloned.cache.borrow().as_ref().map(|entry| entry.t_max);
        assert_eq!(cloned_t_max, original_t_max);
        assert_eq!(
            cloned.for_edge(0.25, &params),
            machine.for_edge(0.25, &params)
        );
    }

    #[test]
    fn cache_horizon_is_twice_max_and_never_shrinks() {
        let params = H20Params::default();
        let machine = H20Machine::default();

        let _ = machine.for_edge(0.5, &params);
        assert_eq!(machine.cache.borrow().as_ref().unwrap().t_max, 1.0);

        // Within the 2x horizon: no re-integration.
        let _ = machine.for_edge(0.75, &params);
        assert_eq!(machine.cache.borrow().as_ref().unwrap().t_max, 1.0);

        // Exceeds the cached horizon: re-integrate to 2 * new max.
        let _ = machine.for_edge(1.5, &params);
        assert_eq!(machine.cache.borrow().as_ref().unwrap().t_max, 3.0);

        // Shrinking branch lengths never shrinks the horizon.
        let _ = machine.for_edge(0.25, &params);
        assert_eq!(machine.cache.borrow().as_ref().unwrap().t_max, 3.0);
        let _ = machine.for_edge(2.5, &params);
        assert_eq!(machine.cache.borrow().as_ref().unwrap().t_max, 3.0);

        let _ = machine.for_edge(3.5, &params);
        assert_eq!(machine.cache.borrow().as_ref().unwrap().t_max, 7.0);
    }

    #[test]
    fn prepare_max_time_uses_same_horizon_policy() {
        let params = H20Params::default();
        let machine = H20Machine::default();

        machine.prepare_max_time(1.0, &params);
        assert_eq!(machine.cache.borrow().as_ref().unwrap().t_max, 2.0);

        machine.prepare_max_time(1.5, &params);
        assert_eq!(machine.cache.borrow().as_ref().unwrap().t_max, 2.0);

        machine.prepare_max_time(2.5, &params);
        assert_eq!(machine.cache.borrow().as_ref().unwrap().t_max, 5.0);

        machine.prepare_max_time(1.0, &params);
        assert_eq!(machine.cache.borrow().as_ref().unwrap().t_max, 5.0);
    }

    #[test]
    fn machine_cache_reuses_and_invalidates_solution() {
        let p1 = H20Params::default();
        let p2 = H20Params::from_slice(&[0.5, 1.1, 0.3, 0.7]);
        let machine = H20Machine::default();
        let first = machine.for_edge(0.5, &p1);
        let again = machine.for_edge(0.5, &p1);
        assert_eq!(first, again);

        let cached_shorter = machine.for_edge(0.25, &p1);
        let fresh_shorter = H20Machine::default().for_edge(0.25, &p1);
        for src in 0..3 {
            for dest in 0..3 {
                let a = cached_shorter.ln_trans(src, dest);
                let b = fresh_shorter.ln_trans(src, dest);
                if a == f64::NEG_INFINITY || b == f64::NEG_INFINITY {
                    assert_eq!(a, b);
                } else {
                    assert_relative_eq!(a, b, epsilon = 1e-8, max_relative = 1e-8);
                }
            }
        }

        // Changing parameters must not reuse the previous parameter's solution.
        let changed = machine.for_edge(0.5, &p2);
        let fresh_changed = H20Machine::default().for_edge(0.5, &p2);
        for src in 0..3 {
            for dest in 0..3 {
                let a = changed.ln_trans(src, dest);
                let b = fresh_changed.ln_trans(src, dest);
                if a == f64::NEG_INFINITY || b == f64::NEG_INFINITY {
                    assert_eq!(a, b);
                } else {
                    assert_relative_eq!(a, b, epsilon = 1e-8, max_relative = 1e-8);
                }
            }
        }
    }

    #[test]
    fn params_validation_defaults_and_ranges() {
        let default = H20Params::default();
        assert_eq!(default.lambda(), 1.0);
        assert_eq!(default.mu(), 1.0);
        assert_eq!(default.x(), 0.5);
        assert_eq!(default.y(), 0.5);

        // Wrong length falls back to defaults.
        assert_eq!(H20Params::from_slice(&[2.0, 3.0]), H20Params::default());
        // Invalid fields individually fall back.
        let p = H20Params::from_slice(&[-1.0, 0.0, 1.0, 0.0]);
        assert_eq!(p.lambda(), 1.0);
        assert_eq!(p.mu(), 1.0);
        assert_eq!(p.x(), 0.5);
        assert_eq!(p.y(), 0.0);

        let mut p = H20Params::default();
        p.set(0, 2.0);
        assert_eq!(p.lambda(), 2.0);
        assert_eq!(p.range(0), PARAM_RANGE_POSITIVE);
        assert_eq!(p.range(1), PARAM_RANGE_POSITIVE);
        assert_eq!(p.range(2), EXTENSION_RANGE);
        assert_eq!(p.range(3), EXTENSION_RANGE);
    }

    #[test]
    #[should_panic]
    fn params_invalid_index_panics() {
        let p = H20Params::default();
        let _ = p.range(4);
    }

    /// Tree likelihood is the sum of edge pair-HMM scores with zero root and
    /// parent priors; check it against a manual product of golden transitions.
    #[test]
    fn tree_logl_matches_manual_golden_transition_product() {
        let tree = tree!("(A:0.5,B:0.5)R;");
        // R -> A projection: M, I, M, D, M; R -> B projection: M, M, M, M.
        let seqs = Sequences::new_unchecked(vec![
            record!("R", b"A-AAA"),
            record!("A", b"AAA-A"),
            record!("B", b"A-AAA"),
        ]);
        let phylo = MASA::from_aligned_with_ancestral(seqs, tree).unwrap();
        let params = [1.0, 1.0, 0.5, 0.5];
        let model = H20Transducer::new(&params);
        let cost = TransducerIndelCostBuilder::new(model.clone(), phylo.clone()).build();
        let logl = cost.logl();

        // Find the golden row for lambda=mu=1, x=y=0.5, time=0.5.
        let golden = golden_moments()
            .into_iter()
            .find(|row| {
                row[0] == 1.0 && row[1] == 1.0 && row[2] == 0.5 && row[3] == 0.5 && row[4] == 0.5
            })
            .expect("golden row for baseline t=0.5");
        let a = golden[10];
        let b = golden[11];
        let c = golden[12];
        let f = golden[13];
        let p = golden[16];
        // Edge R->B: [M,M,M,M] => start a, 3 transitions M->M (a),
        // end 1-b.
        let edge_rb = a.ln() + 3.0 * a.ln() + (1.0 - b).ln();
        // Edge R->A: [M,I,M,D,M] => start a, M->I b, I->M f, M->D c,
        // D->M p, end 1-b.
        let edge_ra = a.ln() + b.ln() + f.ln() + c.ln() + p.ln() + (1.0 - b).ln();
        assert_relative_eq!(logl, edge_rb + edge_ra, epsilon = 1e-8);

        // Root and parent priors of H20 are zero.
        let root_mapping = phylo.msa.ancestral_map(&phylo.tree.root);
        assert_eq!(model.root_ln_prior(root_mapping), 0.0);
        assert_eq!(model.parent_ln_prior(root_mapping), 0.0);
    }

    #[test]
    fn model_display_and_defaults() {
        let model = H20Transducer::default();
        assert_eq!(model.params().lambda(), 1.0);
        assert!(!format!("{model}").is_empty());
        assert_eq!(format!("{}", H20ZeroPrior), "no prior");
        assert_eq!(format!("{}", H20Machine::default()), "H20 machine");
    }
}
