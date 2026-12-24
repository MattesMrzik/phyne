"""High-precision H20 reference integrator for golden test values.

Requires mpmath. Example:

    python3 h20_mp_reference.py 61.80339887498948 1 0.5 0.5 7.450417838500363

The static log-transition goldens in scaling_golden.csv were generated from
this scaled H20 ODE integrated at high precision (rtol=1e-11 or tighter).
"""

import sys, time
import mpmath as mp

# Dormand-Prince 5(4) coefficients
C2 = mp.mpf(1)/5
C3 = mp.mpf(3)/10
C4 = mp.mpf(4)/5
C5 = mp.mpf(8)/9
A21 = mp.mpf(1)/5
A31 = mp.mpf(3)/40; A32 = mp.mpf(9)/40
A41 = mp.mpf(44)/45; A42 = mp.mpf(-56)/15; A43 = mp.mpf(32)/9
A51 = mp.mpf(19372)/6561; A52 = mp.mpf(-25360)/2187; A53 = mp.mpf(64448)/6561; A54 = mp.mpf(-212)/729
A61 = mp.mpf(9017)/3168; A62 = mp.mpf(-355)/33; A63 = mp.mpf(46732)/5247; A64 = mp.mpf(49)/176; A65 = mp.mpf(-5103)/18656
B1 = mp.mpf(35)/384; B3 = mp.mpf(500)/1113; B4 = mp.mpf(125)/192; B5 = mp.mpf(-2187)/6784; B6 = mp.mpf(11)/84
E1 = mp.mpf(71)/57600; E3 = mp.mpf(-71)/16695; E4 = mp.mpf(71)/1920; E5 = mp.mpf(-17253)/339200; E6 = mp.mpf(22)/525; E7 = mp.mpf(-1)/40

class H20:
    def __init__(self, lam, mu, x, y, dps=120):
        mp.mp.dps = dps
        self.lam = mp.mpf(lam); self.mu = mp.mpf(mu); self.x = mp.mpf(x); self.y = mp.mpf(y)
        self.r_i = self.lam/(1-self.x); self.r_d = self.mu/(1-self.y)
        self.r_min = min(self.r_i, self.r_d)
        self.evals = 0

    def deriv(self, t, s):
        self.evals += 1
        lam,mu,x,y = self.lam,self.mu,self.x,self.y
        a,b,c = s[0], s[1], s[4]
        if t > 0:
            ri_t = self.r_i*t; rd_t = self.r_d*t; rm_t = self.r_min*t
            inv_ei = mp.exp(-ri_t); inv_ed = mp.exp(-rd_t); inv_emin = mp.exp(-rm_t)
            denom_i = -mp.expm1(-ri_t); denom_d = -mp.expm1(-rd_t)
            f = s[2]*inv_ei/denom_i
            g = s[6]/denom_i
            h = s[7]*mp.exp((self.r_min-self.r_i)*t)/denom_i
            p = s[3]*inv_ed/denom_d
            q = s[5]*mp.exp((self.r_min-self.r_d)*t)/denom_d
            r = s[8]/denom_d
        else:
            f,g,h,p,q,r = 1-x, x, mp.mpf(0), 1-y, y, mp.mpf(0)
        # exact normalized weights avoiding tiny denominator (same math as current Rust)
        if t > 0:
            log_tid = (mp.log(s[7]) + self.r_min*t) if s[7] > 0 else mp.ninf
            log_tim = mp.log(s[2]) if s[2] > 0 else mp.ninf
            alpha,beta = normw(log_tid, log_tim)
            log_tdm = mp.log(s[3]) if s[3] > 0 else mp.ninf
            log_tdi = (mp.log(s[5]) + self.r_min*t) if s[5] > 0 else mp.ninf
            gamma,delta = normw(log_tdm, log_tdi)
        else:
            # not used at exactly t=0? d0.. need alpha etc; limits: h=0,f=1-x -> alpha=0,beta=1; p=1-y,q=y -> gamma=1-y, delta=y
            alpha,beta = mp.mpf(0), mp.mpf(1)
            gamma,delta = 1-y, y
        denom = 1 - g*y
        hp_den = alpha*gamma + beta
        d0 = -a*(lam+mu) + b*f*mu*(1-y)/denom
        d1 = lam*(a+c) - b*(f+h)*mu/denom
        d2 = a*lam - f*mu*(c*delta+b)/(hp_den*denom)
        d3 = mu*(c*g*delta + b*(1-h*delta))/(hp_den*denom)
        dtdm = a*mu - b*f*mu*(1-y)/denom + f*mu*(c*delta+b)/(hp_den*denom)
        dtmd = a*mu - lam*c + b*mu*(f*y+h)/denom
        dy0 = d0; dy1 = d1; dy2 = d2; dy3 = dtdm; dy4 = dtmd
        if t > 0:
            dy5 = d3*inv_emin - self.r_min*s[5]
            dy6 = self.r_i - (d1+d3)*inv_ei - self.r_i*s[6]
            dy7 = (d1+d3-d2)*inv_emin - self.r_min*s[7]
            dy8 = self.r_d - (dtdm+d3)*inv_ed - self.r_d*s[8]
        else:
            dy5 = d3
            dy6 = self.r_i - (d1+d3)
            dy7 = d1+d3-d2
            dy8 = self.r_d - (dtdm+d3)
        return [dy0,dy1,dy2,dy3,dy4,dy5,dy6,dy7,dy8]

    def integrate(self, t_end, rtol=mp.mpf('1e-14'), atol=mp.mpf('1e-500'), max_steps=1000000, current_t=0.0, current_s=None):
        t = mp.mpf(current_t)
        s = [mp.mpf(1),mp.mpf(0),mp.mpf(0),mp.mpf(0),mp.mpf(0),mp.mpf(0),mp.mpf(0),mp.mpf(0),mp.mpf(0)] if current_s is None else list(current_s)
        t_end = mp.mpf(t_end)
        if t == 0:
            k1 = self.deriv(t, s)
        else:
            k1 = self.deriv(t, s)
        h = min(mp.mpf('0.01'), t_end/100 if t_end>0 else mp.mpf('0.01')) if t_end>0 else mp.mpf(0)
        if t_end == 0: return t,s,0,0
        # initial h based on explicit rates; keep conservative
        scale_rate = max(self.r_i, self.r_d, mp.mpf(1))
        h = min(t_end, mp.mpf('0.01')/scale_rate)
        steps=0; acc=0; rej=0
        while t < t_end:
            if t + h > t_end:
                h = t_end - t
            k2 = self.deriv(t+C2*h, [s[i]+h*A21*k1[i] for i in range(9)])
            k3 = self.deriv(t+C3*h, [s[i]+h*(A31*k1[i]+A32*k2[i]) for i in range(9)])
            k4 = self.deriv(t+C4*h, [s[i]+h*(A41*k1[i]+A42*k2[i]+A43*k3[i]) for i in range(9)])
            k5 = self.deriv(t+C5*h, [s[i]+h*(A51*k1[i]+A52*k2[i]+A53*k3[i]+A54*k4[i]) for i in range(9)])
            k6 = self.deriv(t+h, [s[i]+h*(A61*k1[i]+A62*k2[i]+A63*k3[i]+A64*k4[i]+A65*k5[i]) for i in range(9)])
            s_new = [s[i]+h*(B1*k1[i]+B3*k3[i]+B4*k4[i]+B5*k5[i]+B6*k6[i]) for i in range(9)]
            k7 = self.deriv(t+h, s_new)
            errs = [abs(h*(E1*k1[i]+E3*k3[i]+E4*k4[i]+E5*k5[i]+E6*k6[i]+E7*k7[i])) for i in range(9)]
            # componentwise relative error; atol tiny
            ratios = []
            for i in range(9):
                w = rtol*abs(s_new[i]) + atol
                ratios.append(errs[i]/w if w != 0 else (mp.inf if errs[i]>0 else 0))
            err = max(ratios)
            if err <= 1:
                t = t + h
                s = s_new
                k1 = k7
                acc += 1
                steps += 1
                if steps > max_steps:
                    raise RuntimeError('max_steps')
                # PI-ish step size update, order 5(4): exponent 1/5
                fac = mp.mpf('0.9') * (mp.mpf(1)/err if err>0 else mp.mpf(10))**(mp.mpf(1)/5)
                fac = min(mp.mpf(5), max(mp.mpf('0.2'), fac))
                h = h*fac
            else:
                rej += 1
                fac = mp.mpf('0.9') * err**(-mp.mpf(1)/5)
                fac = min(mp.mpf('0.5'), max(mp.mpf('0.1'), fac))
                h = h*fac
                if abs(h) < mp.mpf('1e-30'):
                    raise RuntimeError(f'step too small at t={t}')
        return t,s,acc,rej

    def probabilities(self, t, s):
        a,b,c = s[0],s[1],s[4]
        if t > 0:
            ri_t = self.r_i*t; rd_t = self.r_d*t
            inv_ei = mp.exp(-ri_t); inv_ed = mp.exp(-rd_t)
            denom_i = -mp.expm1(-ri_t); denom_d = -mp.expm1(-rd_t)
            f = s[2]*inv_ei/denom_i
            g = s[6]/denom_i
            h = s[7]*mp.exp((self.r_min-self.r_i)*t)/denom_i
            p = s[3]*inv_ed/denom_d
            q = s[5]*mp.exp((self.r_min-self.r_d)*t)/denom_d
            r = s[8]/denom_d
        else:
            f,g,h,p,q,r = 1-self.x,self.x,mp.mpf(0),1-self.y,self.y,mp.mpf(0)
        return [a,b,c,f,g,h,p,q,r]

def normw(lf, ls):
    if lf == mp.ninf and ls == mp.ninf: return mp.mpf(1), mp.mpf(0)
    if lf >= ls:
        ratio = mp.exp(ls-lf)
        return 1/(1+ratio), ratio/(1+ratio)
    ratio = mp.exp(lf-ls)
    return ratio/(1+ratio), 1/(1+ratio)

if __name__ == '__main__':
    lam, mu, x, y = map(float, sys.argv[1:5])
    times = [float(v) for v in sys.argv[5:]]
    import os
    dps = int(os.environ.get('H20_DPS','60'))
    rtol = mp.mpf(os.environ.get('H20_RTOL','1e-10'))
    atol = mp.mpf(os.environ.get('H20_ATOL','1e-500'))
    h = H20(lam,mu,x,y,dps=dps)
    tcur = mp.mpf(0); scur=None
    for targ in times:
        t0=time.time()
        tcur,scur,acc,rej = h.integrate(targ, rtol=rtol, atol=atol, current_t=tcur, current_s=scur)
        dt=time.time()-t0
        probs = h.probabilities(tcur, scur)
        print(f't={targ:.17g} steps={acc} rej={rej} evals={h.evals} time={dt:.2f}s')
        names='a b c f g h p q r'.split()
        for n,v in zip(names,probs):
            print(f'  {n} = {mp.nstr(v, 20)}  ln={mp.nstr(mp.log(v),16) if v>0 else "-inf"}')
