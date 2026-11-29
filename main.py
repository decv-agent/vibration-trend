#!/usr/bin/env python3
"""Vibration Trend Classification and Onset Estimation.

Reads one JSON line {"timestamps": [...], "values": [...]} from each .in file
in MAKEFUN_INPUT_DIR (default /input) and writes {"label": ..., "onset_time": ...}
to the matching .out file in MAKEFUN_OUTPUT_DIR (default /output).

Method (pure standard library, deterministic):
  1. Split off low "floor" readings (inactive periods) by the largest
     log-gap in the sorted values, guarded so genuine operating levels
     are not mistaken for floor.
  2. Rules A/B for insufficient_data (active count / active span).
  3. Split scan: for every split with >=6 pre readings spanning >=10d
     and >=7 post readings spanning >=14d, compare segment medians.
     A split is a change candidate when the post median is >=1.12x the
     pre median; the best split maximises the separation z-score.
  4. Post-shape decides spike (peak then return near baseline) vs a
     change still elevated at the end (rise vs step by mid/late medians).
  5. Onset is refined by walking back from the best split to where the
     trailing median first drops to the pre-change level, then bracketed
     by raw readings (midpoint of last <=1.10x / first >=1.15x level).
  6. Unconfirmed departures (too few readings / too short spans) are
     insufficient_data (rule C / ambiguous zone). Brief departures that
     decay are transients/glitches and are skipped.
"""

import json
import math
import os
import sys


# --- tunables -------------------------------------------------------------
FLOOR_GAP = 0.35        # min log-gap that can separate floor from active
FLOOR_MED_RATIO = 0.5   # floor max must be < this x median of active side
FLOOR_TIGHT = 1.5       # floor cluster log-spread must be at/below this
SPLIT_RATIO = 1.12      # post/pre median ratio for a change candidate
SMOOTH_WIN = 5          # rolling-median window (readings)
SPIKE_PEAK = 1.55       # spike peak must reach this x pre-change level
SPIKE_END = 1.35        # spike end level must be at/below this x level
SPIKE_PEAK_END = 1.35   # spike peak must exceed end level by this factor
SPIKE_SPAN_D = 2.5      # spike elevation must span at least this many days
SPIKE_MIN_N = 4         # ... and at least this many readings
RISE_RATIO = 1.20       # last-quarter vs mid-quarter median ratio for rise
END_ELEV = 1.15         # end still elevated above this x level -> not spike
ONSET_LOW = 1.10        # onset bracket: last raw reading <= this x level
ONSET_HIGH = 1.15       # onset bracket: first raw reading >= this x level


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def quantile(xs, q):
    s = sorted(xs)
    if not s:
        return 0.0
    pos = q * (len(s) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    frac = pos - lo
    return s[lo] * (1 - frac) + s[hi] * frac


def mad(xs, med=None):
    if med is None:
        med = median(xs)
    return median([abs(x - med) for x in xs])


def active_readings(ts, vs):
    """Return [(t, v)] with low floor readings removed."""
    n = len(vs)
    order = sorted(range(n), key=lambda i: vs[i])
    sval = [vs[i] for i in order]
    best_k = None
    best_gap = 0.0
    for k in range(1, n):
        if k > int(0.9 * n):
            break
        lo, hi = sval[k - 1], sval[k]
        if lo <= 0 or hi <= 0:
            continue
        gap = math.log(hi / lo)
        if gap < FLOOR_GAP or gap <= best_gap:
            continue
        upper_med = median(sval[k:])
        # The floor cluster must be tight (near-constant low level) and
        # well below the active level: a genuine low tail of a rise, or a
        # lower operating level, fails one of these.
        if math.log(sval[k - 1] / sval[0]) > FLOOR_TIGHT:
            continue
        if lo < FLOOR_MED_RATIO * upper_med:
            best_gap = gap
            best_k = k
    if best_k is None:
        return list(zip(ts, vs))
    # Guard 1: the upper side must hold a substantial share of readings.
    # Otherwise the "floor" is really the baseline and the upper side is
    # a minority of high outliers/glitches, which must not eat the
    # baseline. The line is 40%: the dev set's genuine floors leave the
    # upper side at 54-98%, while isolated-glitch clusters sit far below.
    if n - best_k < 0.4 * n:
        return list(zip(ts, vs))
    thr = sval[best_k - 1]
    # Guard 2: if every low reading precedes every high reading, the low
    # side is a single leading block -- the baseline of an abrupt step,
    # not a recurring floor (genuine floors recur interleaved with active
    # readings). Removing it would delete the pre-change baseline and
    # hide the step. A trailing low block (inactive period at the end)
    # is still removed.
    lows_first = True
    seen_high = False
    for v in vs:
        if v > thr:
            seen_high = True
        elif seen_high:
            lows_first = False
            break
    if lows_first:
        return list(zip(ts, vs))
    return [(t, v) for t, v in zip(ts, vs) if v > thr]


def rolling_median(vals, win=SMOOTH_WIN):
    n = len(vals)
    half = win // 2
    out = []
    for i in range(n):
        a = max(0, i - half)
        b = min(n, i + half + 1)
        out.append(median(vals[a:b]))
    return out


def confirmed(at, onset_t):
    """Confirmation requirements for a change at onset_t.

    Returns (ok, pre_count, pre_span, post_count, post_span)."""
    pre = [t for t in at if t < onset_t]
    post = [t for t in at if t >= onset_t]
    pre_count = len(pre)
    pre_span = (pre[-1] - pre[0]) if pre_count else 0.0
    post_count = len(post)
    post_span = (post[-1] - post[0]) if post_count else 0.0
    ok = (pre_count >= 6 and pre_span >= 10.0
          and post_count >= 7 and post_span >= 14.0)
    return ok, pre_count, pre_span, post_count, post_span


def bracket_onset(at, av, sm, level, start_idx):
    """Onset = midpoint between the last raw reading <= ONSET_LOW*level
    before the departure and the first raw reading >= ONSET_HIGH*level
    at/after start_idx. Falls back to the start reading's time."""
    first_above = None
    for k in range(start_idx, len(av)):
        if av[k] >= ONSET_HIGH * level:
            first_above = k
            break
    if first_above is None:
        return at[start_idx]
    last_below = None
    for k in range(first_above - 1, -1, -1):
        if av[k] <= ONSET_LOW * level:
            last_below = k
            break
    if last_below is None:
        return at[first_above]
    return 0.5 * (at[last_below] + at[first_above])


def walk_back_onset(at, av, sm, k_star, level):
    """Walk back from split k_star while the trailing 6-reading median
    stays above ONSET_LOW*level; return the index where the departure
    begins."""
    j = k_star
    while j > 0:
        window = av[max(0, j - 6):j]
        if not window:
            break
        if median(window) < ONSET_LOW * level:
            break
        j -= 1
    return max(j, 0)


def _thin(at, av, cap=300):
    """Evenly thin a series to at most `cap` points (keeps first/last)."""
    n = len(at)
    if n <= cap:
        return at, av
    step = (n - 1) / (cap - 1)
    idx = sorted({min(n - 1, int(round(i * step))) for i in range(cap)})
    return [at[i] for i in idx], [av[i] for i in idx]


def classify(ts, vs):
    act = active_readings(ts, vs)
    n = len(act)
    if n == 0:
        return "insufficient_data", None
    at = [t for t, _ in act]
    av = [v for _, v in act]

    # Rule A: fewer than 15 active readings.
    if n < 15:
        return "insufficient_data", None
    # Rule B: active span under 14 days.
    if at[-1] - at[0] < 14.0:
        return "insufficient_data", None

    sm = rolling_median(av)

    # ---- split scan (on a thinned copy for speed) -----------------------
    tt, tv = _thin(at, av)
    m = len(tt)
    best = None  # (score, k, pre_med, post_med)
    for k in range(6, m - 6):
        pre = tv[:k]
        post = tv[k:]
        if tt[k - 1] - tt[0] < 10.0:
            continue
        if tt[-1] - tt[k] < 14.0:
            continue
        pre_med = median(pre)
        post_med = median(post)
        if pre_med <= 0 or post_med < SPLIT_RATIO * pre_med:
            continue
        se = (1.2533 * mad(pre, pre_med) / math.sqrt(k)
              + 1.2533 * mad(post, post_med) / math.sqrt(m - k))
        score = (post_med - pre_med) / (se + 1e-12)
        if best is None or score > best[0]:
            best = (score, k, pre_med, post_med)

    if best is not None:
        _, k_star, pre_med, _ = best
        level = quantile(tv[:k_star], 0.60)
        if level <= 0:
            level = pre_med
        # Map the thinned split time back to the full series.
        t_star = tt[k_star]
        k_full = next((i for i, t in enumerate(at) if t >= t_star), n - 1)
        start = walk_back_onset(at, av, sm, k_full, level)
        onset_t = bracket_onset(at, av, sm, level, start)

        # Post-onset shape from the smoothed series.
        post_sm = sm[k_full:]
        end_n = max(3, len(post_sm) // 4)
        end_med = median(post_sm[-end_n:]) if post_sm else 0.0
        peak_med = max(post_sm) if post_sm else 0.0
        peak_idx = (post_sm.index(peak_med) + k_full) if post_sm else 0
        k_star = k_full
        # Spike: peaks well above the level, then returns near it.
        if (peak_med >= SPIKE_PEAK * level
                and end_med <= SPIKE_END * level
                and peak_med >= SPIKE_PEAK_END * end_med
                and peak_idx < n - end_n):
            # Spike extent: readings above ONSET_HIGH*level around the peak.
            lo = peak_idx
            while lo > 0 and sm[lo - 1] > ONSET_HIGH * level:
                lo -= 1
            hi = peak_idx
            while hi + 1 < n and sm[hi + 1] > ONSET_HIGH * level:
                hi += 1
            if (hi - lo + 1 >= SPIKE_MIN_N
                    and at[hi] - at[lo] >= SPIKE_SPAN_D):
                ok, _, _, _, _ = confirmed(at, onset_t)
                if not ok:
                    return "insufficient_data", None
                return "spike_recovery", onset_t
        # Still elevated at the end: rise or step.
        if end_med >= END_ELEV * level:
            ok, _, _, _, _ = confirmed(at, onset_t)
            if not ok:
                return "insufficient_data", None
            post_t0 = at[k_star]
            span = at[-1] - post_t0
            if span > 0:
                mid_vals = [sm[i] for i in range(k_star, n)
                            if 0.25 * span <= at[i] - post_t0 < 0.50 * span]
                last_vals = [sm[i] for i in range(k_star, n)
                             if at[i] - post_t0 >= 0.75 * span]
            else:
                mid_vals, last_vals = [], []
            if not mid_vals:
                mid_vals = sm[k_star:k_star + max(1, (n - k_star) // 4)]
            if not last_vals:
                last_vals = sm[n - end_n:]
            m_mid = median(mid_vals)
            ratio = median(last_vals) / m_mid if m_mid > 0 else 1.0
            label = "sustained_rise" if ratio >= RISE_RATIO \
                else "step_stable"
            return label, onset_t
        # Split found but the series returns to baseline without spike
        # shape: a recurring level, not a confirmed change.
        return "no_change", None

    # ---- no split: look for a spike via departure runs -------------------
    base = median(sm[:8])
    if base <= 0:
        return "insufficient_data", None
    thr = ONSET_HIGH * base
    i = 0
    while i < n:
        if sm[i] > thr and i + 3 <= n and all(
                sm[j] > thr for j in range(i, i + 3)):
            j = i
            while j < n and sm[j] > thr:
                j += 1
            peak = max(sm[i:j])
            end_med = median(sm[n - max(3, (n - j) // 2):]) \
                if j < n else peak
            if (peak >= SPIKE_PEAK * base
                    and end_med <= SPIKE_END * base
                    and peak >= SPIKE_PEAK_END * end_med
                    and at[j - 1] - at[i] >= SPIKE_SPAN_D
                    and j - i >= SPIKE_MIN_N):
                onset_t = bracket_onset(at, av, sm, base, i)
                ok, _, _, _, _ = confirmed(at, onset_t)
                if not ok:
                    return "insufficient_data", None
                return "spike_recovery", onset_t
            # End departure (rule C): elevated run reaching the end.
            if j >= n - 3 and peak >= 1.25 * base:
                run_tail = av[i:j]
                # A decaying tail is a restart transient, not a departure.
                if len(run_tail) >= 2 and median(run_tail[-2:]) \
                        < 0.85 * peak:
                    i = j
                    continue
                post_count = n - i
                post_span = at[-1] - at[i]
                if post_count < 7 or post_span < 14.0:
                    return "insufficient_data", None
                if peak >= 1.30 * base:
                    onset_t = bracket_onset(at, av, sm, base, i)
                    ok, _, _, _, _ = confirmed(at, onset_t)
                    if not ok:
                        return "insufficient_data", None
                    post_t0 = at[i]
                    span = at[-1] - post_t0
                    mid_vals = [sm[k] for k in range(i, n)
                                if 0.25 * span <= at[k] - post_t0
                                < 0.50 * span]
                    last_vals = [sm[k] for k in range(i, n)
                                 if at[k] - post_t0 >= 0.75 * span]
                    m_mid = median(mid_vals) if mid_vals else 0.0
                    ratio = median(last_vals) / m_mid if m_mid > 0 else 1.0
                    label = "sustained_rise" if ratio >= RISE_RATIO \
                        else "step_stable"
                    return label, onset_t
                return "insufficient_data", None
            i = j
        else:
            i += 1

    # ---- raw tail check (rule C): a short, sharp departure at the very
    # end that smoothing dilutes. 2-5 elevated readings, tail < 7 days.
    tail_thr = 1.5 * base
    tail = [k for k in range(max(0, n - 8), n) if av[k] > tail_thr]
    if tail and tail[-1] == n - 1 and 2 <= len(tail) <= 5:
        first_elev = tail[0]
        pre_idx = [k for k in range(first_elev) if av[k] <= tail_thr]
        if pre_idx:
            mid = 0.5 * (at[pre_idx[-1]] + at[first_elev])
            if at[-1] - mid < 7.0:
                return "insufficient_data", None
    if tail and tail[-1] == n - 1 and len(tail) >= 6:
        if at[-1] - at[tail[0]] < 14.0:
            return "insufficient_data", None

    return "no_change", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    stems = []
    if os.path.isdir(in_dir):
        stems = sorted(f[:-3] for f in os.listdir(in_dir)
                       if f.endswith(".in"))
    if not stems:
        return 0
    for stem in stems:
        with open(os.path.join(in_dir, stem + ".in"),
                  encoding="utf-8") as f:
            data = json.loads(f.read())
        label, onset = classify(data["timestamps"], data["values"])
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as f:
            f.write(json.dumps(out) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
