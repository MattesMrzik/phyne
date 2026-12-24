"""High-precision H20 reference using the unscaled 9-moment ODE.

This integrates the raw moments
`[TMM, TMI, TIM, TDM, TMD, TDI, TII, TID, TDD]` without any exponential
rescaling. Arbitrary precision (mpmath) prevents overflow/underflow, so this is
an independent oracle for the scaled-variable Rust solver.

Requires mpmath. Input lines on stdin: lambda mu x y time
Output rows: lambda,mu,x,y,time,ln_a,ln_b,ln_c,ln_f,ln_g,ln_h,ln_p,ln_q,ln_r
"""

import sys
import mpmath as mp

# Dormand-Prince 5(4) coefficients.
C2 = mp.mpf(1) / 5
C3 = mp.mpf(3) / 10
C4 = mp.mpf(4) / 5
C5 = mp.mpf(8) / 9
A21 = mp.mpf(1) / 5
A31 = mp.mpf(3) / 40
A32 = mp.mpf(9) / 40
A41 = mp.mpf(44) / 45
A42 = mp.mpf(-56) / 15
A43 = mp.mpf(32) / 9
A51 = mp.mpf(19372) / 6561
A52 = mp.mpf(-25360) / 2187
A53 = mp.mpf(64448) / 6561
A54 = mp.mpf(-212) / 729
A61 = mp.mpf(9017) / 3168
A62 = mp.mpf(-355) / 33
A63 = mp.mpf(46732) / 5247
A64 = mp.mpf(49) / 176
A65 = mp.mpf(-5103) / 18656
B1 = mp.mpf(35) / 384
B3 = mp.mpf(500) / 1113
B4 = mp.mpf(125) / 192
B5 = mp.mpf(-2187) / 6784
B6 = mp.mpf(11) / 84
E1 = mp.mpf(71) / 57600
E3 = mp.mpf(-71) / 16695
E4 = mp.mpf(71) / 1920
E5 = mp.mpf(-17253) / 339200
E6 = mp.mpf(22) / 525
E7 = mp.mpf(-1) / 40


class H20Raw:
    def __init__(self, lam, mu, x, y, dps=80):
        mp.mp.dps = dps
        self.lam = mp.mpf(lam)
        self.mu = mp.mpf(mu)
        self.x = mp.mpf(x)
        self.y = mp.mpf(y)
        self.r_i = self.lam / (1 - self.x)
        self.r_d = self.mu / (1 - self.y)

    def ratios(self, t, s):
        a, b, tim, tdm, c, tdi, tii, tid, tdd = s
        if t == 0:
            return a, b, c, 1 - self.x, self.x, mp.mpf(0), 1 - self.y, self.y, mp.mpf(0)
        si = mp.expm1(self.r_i * t)
        sd = mp.expm1(self.r_d * t)
        return a, b, c, tim / si, tii / si, tid / si, tdm / sd, tdi / sd, tdd / sd

    def derivatives(self, t, s):
        a, b, c, f, g, h, p, q, _ = self.ratios(t, s)
        _, _, _, _, _, tdi, _, _, _ = s
        lam, mu, y = self.lam, self.mu, self.y
        denom = 1 - g * y
        # Normalised row weights, computed directly (high precision).
        fh = f + h
        pq = p + q
        if fh == 0:
            alpha_w, beta_w = mp.mpf(1), mp.mpf(0)
        else:
            alpha_w, beta_w = h / fh, f / fh
        if pq == 0:
            gamma, delta = mp.mpf(1), mp.mpf(0)
        else:
            gamma, delta = p / pq, q / pq
        hp_den = alpha_w * gamma + beta_w
        d0 = -a * (lam + mu) + b * f * mu * (1 - y) / denom
        d1 = lam * (a + c) - b * (f + h) * mu / denom
        d2 = a * lam - f * mu * (c * delta + b) / (hp_den * denom)
        d3 = mu * (c * g * delta + b * (1 - h * delta)) / (hp_den * denom)
        dtdm = a * mu - b * f * mu * (1 - y) / denom + f * mu * (c * delta + b) / (hp_den * denom)
        dtmd = a * mu - lam * c + b * mu * (f * y + h) / denom
        si = mp.expm1(self.r_i * t)
        sd = mp.expm1(self.r_d * t)
        r_i_ei = self.r_i * (si + 1)
        r_d_ed = self.r_d * (sd + 1)
        return [
            d0,
            d1,
            d2,
            dtdm,
            dtmd,
            d3,
            r_i_ei - (d1 + d3),
            d1 + d3 - d2,
            r_d_ed - (dtdm + d3),
        ]

    def integrate(self, t_end, rtol, atol, max_steps=500000):
        t = mp.mpf(0)
        s = [mp.mpf(1)] + [mp.mpf(0)] * 8
        t_end = mp.mpf(t_end)
        if t_end == 0:
            return t, s, 0
        k1 = self.derivatives(t, s)
        scale_rate = max(self.r_i, self.r_d, self.lam + self.mu, mp.mpf(1))
        h = min(t_end, mp.mpf("0.01") / scale_rate)
        steps = 0
        while t < t_end:
            if t + h > t_end:
                h = t_end - t
            k2 = self.derivatives(t + C2 * h, [s[i] + h * A21 * k1[i] for i in range(9)])
            k3 = self.derivatives(
                t + C3 * h,
                [s[i] + h * (A31 * k1[i] + A32 * k2[i]) for i in range(9)],
            )
            k4 = self.derivatives(
                t + C4 * h,
                [s[i] + h * (A41 * k1[i] + A42 * k2[i] + A43 * k3[i]) for i in range(9)],
            )
            k5 = self.derivatives(
                t + C5 * h,
                [
                    s[i] + h * (A51 * k1[i] + A52 * k2[i] + A53 * k3[i] + A54 * k4[i])
                    for i in range(9)
                ],
            )
            k6 = self.derivatives(
                t + h,
                [
                    s[i]
                    + h * (A61 * k1[i] + A62 * k2[i] + A63 * k3[i] + A64 * k4[i] + A65 * k5[i])
                    for i in range(9)
                ],
            )
            s_new = [
                s[i] + h * (B1 * k1[i] + B3 * k3[i] + B4 * k4[i] + B5 * k5[i] + B6 * k6[i])
                for i in range(9)
            ]
            k7 = self.derivatives(t + h, s_new)
            errs = [
                abs(h * (E1 * k1[i] + E3 * k3[i] + E4 * k4[i] + E5 * k5[i] + E6 * k6[i] + E7 * k7[i]))
                for i in range(9)
            ]
            err = max(errs[i] / (rtol * abs(s_new[i]) + atol) for i in range(9))
            if err <= 1:
                t += h
                s = s_new
                k1 = k7
                steps += 1
                if steps > max_steps:
                    raise RuntimeError("max_steps")
                fac = mp.mpf("0.9") * (1 / err if err > 0 else 10) ** (mp.mpf(1) / 5)
                h *= min(mp.mpf(5), max(mp.mpf("0.2"), fac))
            else:
                fac = mp.mpf("0.9") * err ** (-mp.mpf(1) / 5)
                h *= min(mp.mpf("0.5"), max(mp.mpf("0.1"), fac))
                if abs(h) < mp.mpf("1e-30"):
                    raise RuntimeError(f"step too small at t={t}")
        return t, s, steps

    def probabilities(self, t, s):
        return self.ratios(t, s)


def main():
    dps = int(sys.argv[1]) if len(sys.argv) > 1 else 80
    rtol = mp.mpf(sys.argv[2]) if len(sys.argv) > 2 else mp.mpf("1e-11")
    atol = mp.mpf(sys.argv[3]) if len(sys.argv) > 3 else mp.mpf("1e-500")
    print("lambda,mu,x,y,time," + ",".join(f"ln_{n}" for n in "abcfghpqr"))
    for line in sys.stdin:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        lam, mu, x, y, t = map(mp.mpf, line.split())
        ref = H20Raw(lam, mu, x, y, dps=dps)
        tcur, state, steps = ref.integrate(t, rtol=rtol, atol=atol)
        probs = ref.probabilities(tcur, state)
        logs = [mp.log(v) if v > 0 else mp.ninf for v in probs]
        print(
            ",".join(
                [mp.nstr(lam, 20), mp.nstr(mu, 20), mp.nstr(x, 20), mp.nstr(y, 20), mp.nstr(t, 20)]
                + [mp.nstr(v, 20) for v in logs]
            )
        )
        print(f"# steps={steps}", file=sys.stderr)


if __name__ == "__main__":
    main()
