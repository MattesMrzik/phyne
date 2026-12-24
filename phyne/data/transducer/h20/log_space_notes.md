# H20 full log-space integration: evaluation notes

This note records the evaluation of rewriting the H20 ODE integration in
log-space. It is not the implementation currently used; the current code uses
regime-aware exponential scaling plus log-domain transition reconstruction.

## Idea

Track the moments in log variables (or time-power-normalized log variables)
and compute all H20 ratios and transition log-probabilities directly with
log-sum-exp identities, never exponentiating tiny probabilities back into
`f64`.

All H20 transition weights are already consumed as logs by `EdgeMachine`, so
the log-space form can represent probabilities below `f64` subnormal range:
for example `ln(f) = -1687.8` is a perfectly valid log weight, while the
corresponding probability underflows to zero in `f64`.

## Benefits

- **No underflow or spurious sign change**: decaying moments such as
  `TMM`/`TMD` remain valid and positive by construction, even at `~1e-300` or
  smaller, where current raw `f64` probabilities underflow.
- **Finite transition logs for arbitrarily small probabilities**: ratios such
  as `f`, `h`, `p`, `q`, `r` keep finite logs even when their probability
  values are below `f64` resolution. This avoids `-inf` costs at high
  `lambda`/long branches and removes the negative-roundoff source of
  `NaN` optimiser parameters.
- **Stable row identities**: end weights can be evaluated without cancellation
  using `ln(a+c)`, `ln(f+h)`, `ln(p+r)` (instead of `ln(1-b)`, etc.).
- **Same asymptotic complexity**: still one 9-component ODE solve per cached
  parameter/horizon; state dimension, memory, dense-output cache, and DP cost
  are unchanged.
- **Potential step-count benefit**: exponentially decaying components become
  nearly linear in log coordinates, so the solver no longer wastes steps on
  absolute-tolerance noise.

## Downsides

- **Large rewriting surface (~300–500 LOC)**: every RHS derivative, ratio,
  dense-output reconstruction, end weight, test helper, and golden comparison
  must move to log algebra.
- **Zero-start singularities at `t = 0`**: only `TMM(0) = 1`; eight moments
  start at zero. Their behavior is `x_i ~ C_i t^{p_i}`, and the powers depend
  on `x`/`y` (e.g. `x = 0` changes the TII power). This needs time-power
  normalized log variables with exact initial limits, or a series/RK handoff
  to a small positive `t`.
- **Signed cancellation remains**: derivatives such as `TMI'`, `TMD'`,
  `TIM'`, and `TID'` are differences of positive terms. Signed log-sum-exp is
  required; log-space removes underflow but not subtraction error.
- **Harder edge cases**: `t -> 0`, `x = y = 0` (TKF91 limit), `x,y` near 1,
  very long horizons, and dense-output interpolation across orders of
  magnitude.
- **Higher per-RHS cost**: extra `ln`/`exp` and log-sum-exp operations on
  every RHS evaluation. Step counts may drop, but common-case runtime can still
  increase, and debugging numerical failures becomes harder.
- **Not a free optimizer fix**: the optimiser still needs finite-cost and
  finite-parameter guards for other invalid inputs.

## Ground truth for tests

Accurate reference values come from independent high-precision mpmath adaptive
DOPRI5 implementations (60–120 decimal digits, `rtol <= 1e-11`, very small
absolute tolerance):

- `h20_mp_reference.py` integrates the scaled 9-state ODE and generated
  `scaling_golden.csv` (checked by `high_precision_scaling_golden`).
- `h20_mp_reference_raw.py` integrates the **unscaled** 9-moment ODE
  `[TMM, TMI, TIM, TDM, TMD, TDI, TII, TID, TDD]` with no rescaling at all and
  generated `raw_oracle_golden.csv` (checked by
  `raw_high_precision_oracle_matches_transition_logs`). The raw oracle covers
  baseline, tail-decay, rate-asymmetry, `x != y`, near-1 extension, TKF91
  (`x = y = 0`), tiny-rate, and extreme insertion/deletion cases.
- The upstream C++ golden files (`moments_golden.csv`, `chopzone_golden.csv`)
  remain end-to-end checks. Direct log-transition comparisons against
  `moments_golden.csv` are restricted to well-conditioned rows where the
  upstream fixed-step `f64` RK4 values are not dominated by cancellation or
  underflow.
