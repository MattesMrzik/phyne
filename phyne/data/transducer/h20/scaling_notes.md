# H20 moment scaling and numerical stability

This note records why the H20 ODE state is rescaled, how the reconstructed
pair-HMM probabilities are evaluated, and the numerical observations that
motivate the current implementation in `phyne/src/transducer/h20.rs`.

## Why scaling is needed

The H20 equations track expected transition counts in match, insert, and delete
states. Some of these counts grow exponentially with branch length `t`:

```text
r_i = lambda / (1 - x)
r_d = mu / (1 - y)
E_i = exp(r_i * t)
E_d = exp(r_d * t)
SI  = E_i - 1
SD  = E_d - 1
```

At large `r_i * t` or `r_d * t`, raw moments such as `TII`, `TID`, `TDI`, and
`TDD` become huge and overflow `f64`, while ratios such as `TID / SI` and
`TDI / SD` involve huge or tiny intermediates. Under extreme rate asymmetry
(for example `lambda = 61.8`, `mu = 1`), scaling `TID` by `E_i` or `TDI` by
`E_d` also underflows the scaled value to subnormal territory (around
`1e-312`). The H20 right-hand side then divides through quantities like

```text
h * p + f * (p + q)
```

which collapse to about `1.8e-317`, below the smallest normal `f64` value
(`2.2250738585072014e-308`). DOPRI5 responds by shrinking its step until it
reports `MaxNumStepReached` or step-size underflow.

## 9-component scaled state

The integrated state is

```text
[TMM*E_a, TMI, TIM*E_b, TDM, TMD*E_c, TDI/E_m, TII/E_i, TID/E_m, TDD/E_d]
```

with

```text
r_i   = lambda / (1 - x)
r_d   = mu / (1 - y)
r_min = min(r_i, r_d)
kappa = mu - (1 - y) * r_i
E_i   = exp(r_i * t)
E_d   = exp(r_d * t)
E_m   = exp(r_min * t)
```

The growing moments are handled as before:

`TII` grows on the insertion scale and is divided by `E_i`; `TDD` grows on the
deletion scale and is divided by `E_d`. Both `TDI` and `TID` are divided by the
smaller growth factor `E_m`. The previous choice (`TDI/E_d` and `TID/E_i`)
failed in the two asymmetric limits because one denominator used the larger
exponential rate, driving the corresponding scaled moment down to `~1e-312`.
Using `E_m` keeps both components near order 1.

The decaying components are also rescaled using regime-dependent exponents:

```text
E_a    = exp(alpha_a * t)
E_b    = exp(beta * t)
E_c    = exp(alpha_c * t)

alpha_a = min(lambda + mu, r_i + max(kappa, 0))
beta    = min(max(kappa, 0), lambda + mu)
alpha_c = max(0, min(lambda, r_i - r_d))
```

- `TMM` is always scaled by `E_a`, since it decays exponentially in every
  parameter regime.
- `TMD` is scaled by `E_c` only when `r_i > r_d`; in the deletion-dominated
  regime (`r_i < r_d`) it tends to a positive constant, so `alpha_c = 0`.
- `TIM` is scaled by `E_b` only when `kappa > 0` (deletion-dominated regime);
  otherwise `beta = 0`.
- `TDM` and `TMI` are not scaled; they tend to positive constants.

All positive scaling exponents are folded into non-positive time factors in
the RHS, so the scaled derivatives never construct an exploding exponential.

Transition log-probabilities are reconstructed directly in log space from the
scaled state, e.g.

```text
ln(TMM) = ln(TMM*E_a) - alpha_a*t
ln(f)   = ln(TIM*E_b) - (beta + r_i)*t - ln(D_i)
ln(h)   = ln(TID/E_m) + (r_min - r_i)*t - ln(D_i)
```

and end weights use the positive sums `ln(a+c)`, `ln(f+h)`, `ln(p+r)`. This
keeps finite log-probabilities even when the raw probabilities are far below
`f64` subnormal range.

## Stable reconstruction of the H20 ratios

For `t > 0`, define `D_i = 1 - exp(-r_i t)` and
`D_d = 1 - exp(-r_d t)`. The ratios used by the RHS are reconstructed as

```text
f = TIM * exp(-r_i t) / D_i
g = (TII/E_i) / D_i
h = (TID/E_m) * exp((r_min - r_i) t) / D_i

p = TDM * exp(-r_d t) / D_d
q = (TDI/E_m) * exp((r_min - r_d) t) / D_d
r = (TDD/E_d) / D_d
```

Because `r_min <= r_i` and `r_min <= r_d`, the two correction exponentials are
non-positive and cannot overflow.

The RHS derivatives of the scaled moments follow from the product rule, for
example

```text
d(TDI/E_m)/dt = (dTDI/dt) * exp(-r_min t) - r_min * (TDI/E_m)
d(TID/E_m)/dt = (dTID/dt) * exp(-r_min t) - r_min * (TID/E_m)
```

and similarly for `TII/E_i` and `TDD/E_d`.

To avoid forming the tiny ratio denominator `f*(f+h)*(p+q)`, the RHS uses
normalised weights computed from logs:

```text
alpha = h / (f + h),  beta = f / (f + h)
gamma = p / (p + q),  delta = q / (p + q)

hp_den = alpha * gamma + beta
```

where `log(TID) = log(TID/E_m) + r_min * t`. With
`denom = 1 - g * y`, the cancellation-sensitive derivatives are evaluated as

```text
dTIM/dt = a*lambda - f*mu*(c*delta + b) / (hp_den*denom)
dTDI/dt = mu*(c*g*delta + b*(1 - h*delta)) / (hp_den*denom)
dTDM/dt = a*mu - b*f*mu*(1-y)/denom
          + f*mu*(c*delta + b) / (hp_den*denom)
```

This avoids both the subnormal denominator and the `b + c = 1 - TMM`
cancellation in the match-state tail.

## Numerical evidence

### Failure case 1: large insertion rate

Parameters:

```text
lambda = 61.80339887498948
mu     = 1.0
x = y  = 0.5
t      = 7.450417838500363
```

`r_i = 123.60679774997897`, `r_d = 2.0`, `(r_i - r_d) = 121.60679774997897`.
The unscaled failure was:

```text
MaxNumStepReached { x: 5.956119394761011, n_step: 100001 }
```

At `t = 5.9`, the old scaled state contained:

```text
TID/E_i = 2.4410643795e-312
TDI/E_d = 0.9664411965329146
f       = 1.861963e-317
h       = 2.4410643795e-312
p       = 1.3193141913618e-7
q       = 0.9664484493012744
```

The old denominator was

```text
h*p + f*(p+q) = 1.8316965e-317
```

which is subnormal. With the minimum-rate scaling, `TID/E_m` becomes

```text
TID/E_m = 0.966563652270057
```

and the normalised denominator becomes

```text
alpha*gamma + beta = 7.764120768559286e-6
```

roughly `4.2e11` times larger and safely in normal `f64` range.

### Failure case 2: large deletion rate

Swapping the rates:

```text
lambda = 1.0
mu     = 61.80339887498948
x = y  = 0.5
t      = 5.9 (probe), t = 7.450417838500363 (regression)
```

At `t = 5.9`, the old scaled state contained:

```text
TDI/E_d = 2.445382230264e-312
TID/E_i = 0.9681509976688617
f       = 3.099156172443145e-113
h       = 0.9681509976688617
p       = 1.8952823e-317
q       = 2.445382230264e-312
```

The old denominator was again subnormal:

```text
h*p + f*(p+q) = 1.8349193e-317
```

With the minimum-rate scaling:

```text
TDI/E_m = 0.9682733481056051
alpha*gamma + beta = 7.75039397513435e-6
```

Again, the scaled state and denominator are order `1` and `1e-6`, respectively.

Both parameter orientations now complete at `t = 7.450417838500363`; the
regression test `extreme_rate_ratios_remain_stable` checks that integration
finishes, no log transition is `NaN`, every source state has a finite
transition, and `ln_start_to_end()` is finite.

## Related precision note: match-to-match tail

For the baseline `lambda = mu = 1`, `x = y = 0.5`, `t = 20`:

```text
golden TMM               = 5.550468951017839e-17
scaled RK4 converged TMM = 1.632867623e-17
```

The golden value is limited by the original formula reconstructing
`TMM = 1 - b - c` and evaluating `-1 + b + c`. Near `1.0`, the spacing of
`f64` values is `1.11e-16`, and the rounding boundary to `1.0` is about
`5.55e-17`, exactly where the golden tail sits. The scaled form integrates
`TMM` directly and uses `-TMM * (lambda + mu)`, so the `~1.63e-17` value is
consistent across decreasing RK4 step sizes and is the more trustworthy tail
value. Normal-scale moments and transition probabilities still agree with the
golden reference; measured adaptive DOPRI5 agreement was:

```text
max absolute probability error       ~6.63e-12
max absolute base-moment error        6.57e6  (on TDI ~ 2.20e19, relative 3.0e-13)
max relative extra-moment error      ~4.24e-8
```

Fixed-step RK4 checks use `1e-5` relative/absolute tolerance for base and extra
moments and `1e-7` for transitions; adaptive DOPRI5 base moments use `1e-9`,
and production edge-machine log transitions use `1e-9` absolute / `1e-7`
relative tolerance.
