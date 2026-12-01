#!/usr/bin/env python3
# Vibration trend classification and onset estimation (stdlib only).
# Reads {"timestamps", "values"} per .in file in MAKEFUN_INPUT_DIR
# (default /input); writes {"label", "onset_time"} to MAKEFUN_OUTPUT_DIR.
import json, math, os, sys
from bisect import bisect_left


def med(x):
    return qtl(x, 0.5)


def qtl(x, q):
    s = sorted(x); n = len(s)
    if not n:
        return 0.0
    p = q * (n - 1); lo = int(p)
    return s[lo] + (s[min(lo + 1, n - 1)] - s[lo]) * (p - lo)


def roll(v, w=5):
    n = len(v); h = w // 2
    return [med(v[max(0, i - h):min(n, i + h + 1)]) for i in range(n)]


def act(ts, vs):
    """(t, v) pairs with low inactive floor readings removed: split
    at the largest log-gap when the low cluster is tight and well
    below the active median. A leading low block is kept."""
    n = len(vs); sv = sorted(vs); zp = list(zip(ts, vs))
    bk = None; bg = 0.35
    for k in range(1, int(0.9 * n) + 1):
        lo, hi = sv[k - 1], sv[k]
        if lo <= 0:
            continue
        g = math.log(hi / lo)
        if g <= bg or sv[0] <= 0 or math.log(sv[k - 1] / sv[0]) > 1.5:
            continue
        if lo < 0.5 * med(sv[k:]):
            bg, bk = g, k
    if bk is None or n - bk < 0.35 * n:
        return zp
    thr = sv[bk - 1]
    fh = next((i for i, v in enumerate(vs) if v > thr), n)
    if all(v > thr for v in vs[fh:]):
        return zp
    return [(t, v) for t, v in zp if v > thr]


def thin(at, av):
    n = len(at)
    if n <= 260:
        return at, av
    st = (n - 1) / 259
    idx = sorted({min(n - 1, int(round(i * st))) for i in range(260)})
    return [at[i] for i in idx], [av[i] for i in idx]


def sol3(a):
    (a1, b1, c1, d1), (a2, b2, c2, d2), (a3, b3, c3, d3) = a

    def det(x1, y1, z1, x2, y2, z2, x3, y3, z3):
        return x1 * (y2 * z3 - y3 * z2) - y1 * (x2 * z3 - x3 * z2) \
            + z1 * (x2 * y3 - x3 * y2)

    d = det(a1, b1, c1, a2, b2, c2, a3, b3, c3)
    if abs(d) < 1e-12:
        return None
    return [det(d1, b1, c1, d2, b2, c2, d3, b3, c3) / d,
            det(a1, d1, c1, a2, d2, c2, a3, d3, c3) / d,
            det(a1, b1, d1, a2, b2, d2, a3, b3, d3) / d]


def scan(tt, tv):
    """Best change split: qualifies via the whole-post median
    (step/rise) or a high quantile of the following window (a
    short spike); best maximises MAD separation. (score, j, pm)."""
    se = lambda v, c: 1.2533 * med([abs(x - c) for x in v]) / math.sqrt(len(v))
    m = len(tt); t0, t1 = tt[0], tt[-1]
    best = (-1, 0, 0)
    for j in range(6, m - 6):
        if tt[j - 1] - t0 < 10 or t1 - tt[j] < 14:
            continue
        pm = med(tv[:j])
        if pm <= 0:
            continue
        post = tv[j:]; pmed = med(post)
        win = tv[j:j + 10]; wq = qtl(win, 0.7)
        cp = pmed >= 1.20 * pm; cw = wq >= 1.32 * pm
        if not (cp or cw):
            continue
        sp = se(tv[:j], pm); score = -1
        if cp:
            score = max(score, (pmed - pm) / (sp + se(post, pmed) + 1e-12))
        if cw:
            score = max(score, (wq - pm) / (sp + se(win, med(win)) + 1e-12))
        if score > best[0]:
            best = (score, j, pm)
    return best if best[0] > -1 else None


def lroot(at, sm, jf, lv, bl, tg):
    """Baseline crossing of a curve fitted to the rising limb
    (departure to 90% of target). Fit points start just above the
    baseline, or above a pre-onset operating level when one sits
    well above the baseline's lower quartile. Early-weighted
    quadratic, line fallback for a convex limb. None for a
    short/sparse limb, a step-like jump, or a poor fit."""
    n = len(at)
    lo = jf
    while lo > 0 and med(sm[max(0, lo - 4):lo]) > 1.05 * bl:
        lo -= 1
    hi = next((i for i in range(lo, n - 1) if med(sm[i:i + 3]) >= 0.9 * tg), n - 1)
    if at[hi] - at[lo] < 4:
        return None
    for i in range(max(lo, 1), hi + 1):
        pv = med(sm[max(lo, i - 3):i])
        if pv <= 1.35 * bl and sm[i] >= 1.35 * pv and med(sm[i:i + 3]) >= 0.75 * tg:
            return None
    thr = 1.05 * bl if lv <= 1.15 * bl else 1.10 * lv
    pts = [(at[i], sm[i]) for i in range(lo, hi + 1) if sm[i] >= thr]
    if len(pts) < 6:
        return None
    gp = sorted(pts[k + 1][0] - pts[k][0] for k in range(len(pts) - 1))
    if gp[len(gp) // 2] > 4.5:
        return None
    x0 = pts[0][0]; ue = pts[-1][0] - x0
    s = [0] * 5; ty = [0] * 3
    for t, y in pts:
        u = t - x0; p = 1; w = 1 / (1 + 2 * u / ue)
        for k in range(5):
            s[k] += w * p
            if k < 3:
                ty[k] += w * p * y
            p *= u
    cf = sol3([[s[0], s[1], s[2], ty[0]], [s[1], s[2], s[3], ty[1]],
               [s[2], s[3], s[4], ty[2]]])
    if cf is None:
        return None
    a, b, c = cf
    if abs(a + b * ue + c * ue * ue - pts[-1][1]) > 0.3 * pts[-1][1]:
        return None
    if abs(c) < 1e-12:
        rt = [(bl - a) / b] if b > 0 else []
    else:
        d = b * b - 4 * c * (a - bl)
        if d < 0:
            rt = []
        else:
            sq = math.sqrt(d)
            rt = [(-b - sq) / (2 * c), (-b + sq) / (2 * c)]
    cd = [r for r in rt if -2.5 * ue <= r <= 0.15 * ue and b + 2 * c * r > 0]
    if not cd:
        m = len(pts)
        su = sum(t - x0 for t, _ in pts); sy = sum(y for _, y in pts)
        suu = sum((t - x0) ** 2 for t, _ in pts); suy = sum((t - x0) * y for t, y in pts)
        den = m * suu - su * su
        if den <= 0:
            return None
        b = (m * suy - su * sy) / den; a = (sy - b * su) / m
        if b <= 0 or abs(a + b * ue - pts[-1][1]) > 0.3 * pts[-1][1]:
            return None
        cd = [(bl - a) / b]
        if not (-2.5 * ue <= cd[0] <= 0.15 * ue):
            return None
    return x0 + max(cd)


def conf(at, ot):
    k = bisect_left(at, ot); n = len(at)
    return k >= 6 and at[k - 1] - at[0] >= 10 and n - k >= 7 and at[-1] - at[k] >= 14


def brk(at, av, pm, tg, i0):
    """Onset bracket: midpoint between the last near-baseline raw
    reading and the first clearly departed one whose successors
    stay departed. Thresholds scale with departure size."""
    ht = max(1.15 * pm, pm + 0.22 * (tg - pm)); lt = pm + 0.06 * (tg - pm)
    n = len(at)
    fa = next((i for i in range(i0, n) if av[i] >= ht
               and (n - i < 2 or med(av[i:i + 5]) >= 0.97 * ht)), None)
    if fa is None:
        return at[i0]
    lb = next((k for k in range(fa - 1, -1, -1) if av[k] <= lt), None)
    return at[fa] if lb is None else 0.5 * (at[lb] + at[fa])


def wbk(sm, k, lv):
    j = k
    while j > 0:
        w = sm[max(0, j - 6):j]
        if not w or med(w) < 1.15 * lv:
            break
        j -= 1
    return max(j, 0)


def trun(at, av, base):
    """Elevated run at the series end: (count, start, end) or
    None. Elevated: above 1.35x base. The run must reach the
    final readings (one trailing + one interior dip allowed);
    a decaying run is a restart transient."""
    n = len(at); e = n - 1
    if av[e] <= 1.35 * base:
        e -= 1
    if e < 0 or av[e] <= 1.35 * base or at[-1] - at[e] > 2:
        return None
    cnt = dips = 0; s = i = e
    while i >= 0:
        if av[i] > 1.35 * base:
            cnt += 1; s = i
        else:
            dips += 1
            if dips > 1:
                break
        i -= 1
    if cnt < 2:
        return None
    if (cnt >= 3 and av[e] < 1.25 * base
            and med(av[s + cnt // 2:e + 1]) < 0.85 * med(av[s:s + cnt // 2])):
        return None
    return cnt, s, e


def rc(at, av, sm, base, run):
    """Rule C: clear departure only at the very end — 2 to 5
    elevated readings, last active time within 7 days of the
    first elevated one, not a return to an earlier high regime."""
    cnt, s, e = run
    if not (2 <= cnt <= 5) or at[-1] - at[s] >= 7:
        return False
    rm = med(av[s:e + 1])
    if rm < 1.45 * base or (cnt == 2 and rm < 1.55 * base):
        return False
    if s >= 7:
        sust = max(roll(sm[:s], 7))
        if sust > 0 and rm <= 1.15 * sust:
            return False
    return True


def otail(at, sm, lv, ot, s, e):
    """True when no sustained elevation sits between onset and
    tail run: the change is nothing but the tail."""
    run = 0
    for i in range(len(at)):
        if at[i] < ot or s <= i <= e:
            continue
        if sm[i] >= 1.3 * lv:
            run += 1
            if run >= 3:
                return False
        else:
            run = 0
    return True


def rr(at, sm, ot):
    """Last-window vs early-post median ratio from onset: near 1
    for a plateau, well above 1 for a rise."""
    n = len(at); span = at[-1] - ot
    if span <= 0:
        return 1
    i0 = next((i for i, t in enumerate(at) if t >= ot), n - 1)
    mid = [sm[i] for i in range(i0, n) if 0.15 * span <= at[i] - ot < 0.35 * span]
    last = [sm[i] for i in range(i0, n) if at[i] - ot >= 0.75 * span]
    if not mid:
        mid = sm[i0:i0 + max(1, (n - i0) // 4)]
    if not last:
        last = sm[n - max(3, (n - i0) // 4):]
    mm = med(mid)
    return med(last) / mm if mm > 0 else 1


def classify(ts, vs):
    NC = ("no_change", None); ID = ("insufficient_data", None)
    ac = act(ts, vs); n = len(ac)
    if n < 15:  # rule A
        return ID
    at = [t for t, _ in ac]; av = [v for _, v in ac]
    if at[-1] - at[0] < 14:  # rule B
        return ID
    sm = roll(av); base = qtl(sm, 0.25)
    if base <= 0:
        return ID

    def clamp(ot):
        return min(max(ot, ts[0]), ts[-1])

    def lab(ot):
        return "sustained_rise" if rr(at, sm, ot) >= 1.18 else "step_stable"

    tt, tv = thin(at, sm)
    best = scan(tt, tv)
    if best is not None:
        _, j, _ = best
        jf = next((i for i, t in enumerate(at) if t >= tt[j]), n - 1)
        pm = med(sm[:jf])
        lv = qtl(sm[:jf], 0.6) or pm
        bl = qtl(sm[:jf], 0.3) or pm
        if pm > 0:
            post = sm[jf:]
            en = max(3, len(post) // 4)
            em = med(post[-en:]); el = qtl(post[-en:], 0.25)
            peak = max(post); pk = jf + post.index(peak)
            run = trun(at, av, lv)
            tc = run is not None and rc(at, av, sm, lv, run)
            # spike: clear peak recovering toward baseline; a
            # lower peak needs fuller recovery + high run median
            if peak >= 1.35 * em and pk < n - en:
                lo = pk
                while lo > 0 and sm[lo - 1] > 1.15 * pm:
                    lo -= 1
                hi = pk
                while hi + 1 < n and sm[hi + 1] > 1.15 * pm:
                    hi += 1
                rm = med(sm[lo:hi + 1])
                sp = (peak >= 1.55 * pm and el <= 1.35 * pm and rm >= 1.30 * pm) or \
                    (peak >= 1.45 * pm and el <= 1.15 * pm and rm >= 1.38 * pm)
                if sp and hi - lo >= 3 and at[hi] - at[lo] >= 0.4:
                    ot = brk(at, av, pm, peak, lo)
                    if tc and otail(at, sm, lv, ot, run[1], run[2]):
                        return ID
                    if conf(at, ot):
                        return "spike_recovery", clamp(ot)
                    return ID if tc else NC
            # still elevated at the end: rise or step; bracket
            # onset, pulled earlier by the limb fit if climbing
            if em >= 1.18 * pm:
                ot = brk(at, av, pm, em, wbk(sm, jf, lv))
                if rr(at, sm, ot) >= 1.10:
                    lr = lroot(at, sm, jf, lv, bl, em)
                    if lr is not None and lr < ot and ot - lr <= 45:
                        ot = max(lr, at[0])
                if tc and otail(at, sm, lv, ot, run[1], run[2]):
                    return ID
                if not conf(at, ot):
                    return ID if tc else NC
                return lab(ot), clamp(ot)
            return NC

    # no split: departure runs (a spike the scan could not confirm)
    thr = 1.15 * base
    i = 0
    while i < n:
        if i + 2 < n and sm[i] > thr and sm[i + 1] > thr and sm[i + 2] > thr:
            j = i
            while j < n and sm[j] > thr:
                j += 1
            peak = max(sm[i:j])
            em = med(sm[n - max(3, (n - j) // 2):]) if j < n else peak
            if (peak >= 1.5 * base and em <= 1.3 * base and peak >= 1.35 * em
                    and at[j - 1] - at[i] >= 1.5 and j - i >= 4):
                ot = brk(at, av, base, peak, i)
                if conf(at, ot):
                    return "spike_recovery", clamp(ot)
                i = j
                continue
            if j >= n - 3 and peak >= 1.45 * base:
                tail = av[i:j]
                if len(tail) >= 2 and med(tail[-2:]) < 0.85 * peak:
                    i = j  # decaying tail: a restart transient
                    continue
                if n - i < 7 or at[-1] - at[i] < 14:
                    return ID
                ot = brk(at, av, base, peak, i)
                if not conf(at, ot):
                    return ID
                return lab(ot), clamp(ot)
            i = j
        else:
            i += 1

    run = trun(at, av, base)
    if run is not None and rc(at, av, sm, base, run):
        return ID
    return NC


def main():
    in_dir = os.getenv("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.getenv("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    if not os.path.isdir(in_dir):
        return 0
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name)) as f:
            data = json.load(f)
        try:
            label, onset = classify(data["timestamps"], data["values"])
        except Exception:
            label, onset = "insufficient_data", None
        with open(os.path.join(out_dir, name[:-3] + ".out"), "w") as f:
            f.write(json.dumps({"label": label, "onset_time": onset}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
