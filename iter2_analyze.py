"""Iteration 2 analysis of iter2_embed.py statistics (CPU only, no model needed).

For one or more stats files (same split) it reports:
  A. fixed budgets: cost, mAP, rank-1, top-1 consistency with the full-cost query (C = P[top1_b == top1_full])
  B. CALM-style oracles: per query, the cheapest budget that is consistent (top-1 equal) or risk-free (AP >= AP_full)
  C. confidence measures at each exit: AUROC for predicting consistency
  D. early-exit policies (exit at the first exit whose confidence passes a threshold) vs the fixed-budget frontier
  E. the margin certificate: cheap top-1 is provably unchanged if margin > 2 * drift; drift bounded by a quantile
  F. CALM calibration (LTT + fixed-sequence testing, Hoeffding-Bentkus p-values) of a threshold for
     top-1 inconsistency <= delta with probability >= 1 - eps, over random calibration / evaluation splits

Cost of a depth policy = backbone cost up to the exit + one gallery search per exit checked
(search = n_gallery x 384 multiply-accumulates, counted at the gallery size of the split).

  python iter2_analyze.py runs2/dex_s0/val_stats.npz [...] --out runs2/analysis_val.md
"""
import argparse
import math
import os
import re

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("stats", nargs="+")
p.add_argument("--out", required=True)
p.add_argument("--res", default="256x128", help="resolution path used for depth policies")
p.add_argument("--trials", type=int, default=200)
p.add_argument("--eps", type=float, default=0.05)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--cons", default="top1",
               help="what counts as consistent with the full-cost query: top1 (same top-1 gallery image, label-free), "
                    "id (same top-1 gallery identity; uses gallery labels), ovlK (top-K sets overlap, value in [0, 1], "
                    "label-free; consistent = full overlap)")
a = p.parse_args()
if os.path.exists(a.out):
    raise SystemExit(f"refusing to overwrite {a.out}")
rng = np.random.default_rng(a.seed)
L = []


def say(s=""):
    L.append(s)
    print(s)


def auroc(score, y):
    """P(score of a consistent query > score of an inconsistent one); ties count 1/2."""
    y = y.astype(bool)
    if y.all() or (~y).all():
        return float("nan")
    r = np.argsort(np.argsort(score, kind="mergesort"), kind="mergesort").astype(float)
    # average ranks for ties
    s = np.sort(score)
    _, inv, cnt = np.unique(score, return_inverse=True, return_counts=True)
    start = np.cumsum(cnt) - cnt
    r = start[inv] + (cnt[inv] - 1) / 2
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 - 1) / 2) / (n1 * n0))


def hb_pvalue(rhat, n, delta):
    """Hoeffding-Bentkus p-value for H0: risk > delta, from empirical risk rhat over n samples (LTT, Bates et al.)."""
    def h1(x, y):
        x = min(max(x, 1e-12), 1 - 1e-12)
        return x * math.log(x / y) + (1 - x) * math.log((1 - x) / (1 - y))
    p_h = math.exp(-n * h1(min(rhat, delta), delta)) if rhat < delta else 1.0
    k = math.ceil(n * rhat)
    cdf = sum(math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
                       + i * math.log(delta) + (n - i) * math.log(1 - delta)) for i in range(0, k + 1))
    return min(p_h, math.e * cdf)


def logistic_fit(X, y, iters=500, l2=1e-3):
    X = np.c_[X, np.ones(len(X))]
    w = np.zeros(X.shape[1])
    for _ in range(iters):  # Newton steps
        z = np.clip(X @ w, -30, 30)
        pr = 1 / (1 + np.exp(-z))
        g = X.T @ (pr - y) / len(y) + l2 * w
        H = (X * (pr * (1 - pr))[:, None]).T @ X / len(y) + l2 * np.eye(len(w))
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w


def logistic_pred(w, X):
    return 1 / (1 + np.exp(-np.clip(np.c_[X, np.ones(len(X))] @ w, -30, 30)))


for path in a.stats:
    z = np.load(path)
    tag = os.path.basename(os.path.dirname(path))
    names = [str(n) for n in z["budgets"]]
    ng = int(z["n_gallery"])
    search = ng * 384 / 1e9
    valid = ~np.isnan(z["256x128_d12/ap"])
    full = "256x128_d12"
    top_full = z[full + "/top10_idx"]
    gp_arr = z["gp"]

    def consistency(idx):
        if a.cons == "top1":
            return (idx[:, 0] == top_full[:, 0]).astype(float)
        if a.cons == "id":
            return (gp_arr[idx[:, 0]] == gp_arr[top_full[:, 0]]).astype(float)
        k = int(a.cons[3:])
        return np.array([len(set(x[:k]) & set(y[:k])) / k for x, y in zip(idx, top_full)])

    S = {}
    for n in names:
        S[n] = dict(g=float(z[n + "/gflops"]), ap=z[n + "/ap"], r1=z[n + "/r1"], sim=z[n + "/top10_sim"],
                    soft=consistency(z[n + "/top10_idx"]), drift=z[n + "/drift"], sat=z[n + "/sat"],
                    clf=z[n + "/clf_margin"])
        S[n]["cons"] = S[n]["soft"] >= 1 - 1e-9
    say(f"# {tag} ({path}); consistency = {a.cons}")
    say(f"{valid.sum()} valid queries of {len(valid)}; gallery {ng}; one search = {search:.4f} G")
    say()
    say("## A. Fixed budgets")
    say("| budget | GFLOPs | mAP | R1 | top-1 consistent | mean drift |")
    say("| --- | --- | --- | --- | --- | --- |")
    fixed = []
    for n in sorted(names, key=lambda n: -S[n]["g"]):
        s = S[n]
        m = np.nanmean(s["ap"][valid]) * 100
        fixed.append((s["g"], m, n))
        say(f"| {n} | {s['g']:.3f} | {m:.2f} | {s['r1'][valid].mean() * 100:.2f} | "
            f"{s['cons'][valid].mean() * 100:.1f} | {s['drift'][valid].mean():.3f} |")
    fx = sorted(fixed)
    # Pareto frontier of fixed budgets (cost increasing, mAP increasing)
    front, best = [], -1
    for g, m, n in fx:
        if m > best:
            front.append((g, m, n))
            best = m
    fg, fm = np.array([f[0] for f in front]), np.array([f[1] for f in front])
    frontier = lambda g: float(np.interp(g, fg, fm))  # linear between frontier points (time-sharing)
    say()
    say("Fixed-budget frontier: " + ", ".join(f"{n} ({g:.2f} G, {m:.2f})" for g, m, n in front))

    say()
    say("## A2. Is the cheap budgets' AP loss concentrated (few hard queries) or diffuse? (labels; descriptive)")
    say("| budget | mean AP loss vs full (points) | share of queries with any loss | share of the total loss from the worst 10 % | from the worst 30 % | mAP if the worst 10 % were escalated to full |")
    say("| --- | --- | --- | --- | --- | --- |")
    for n in sorted(names, key=lambda n: -S[n]["g"]):
        if n == full:
            continue
        loss = (S[full]["ap"] - S[n]["ap"])[valid]
        pos = np.sort(np.clip(loss, 0, None))[::-1]
        tot = pos.sum()
        k10, k30 = int(round(0.1 * len(pos))), int(round(0.3 * len(pos)))
        worst = np.argsort(-loss)[:k10]
        apx = S[n]["ap"][valid].copy()
        apx[worst] = S[full]["ap"][valid][worst]
        say(f"| {n} | {loss.mean() * 100:.2f} | {(loss > 1e-9).mean() * 100:.1f} % | "
            f"{pos[:k10].sum() / max(tot, 1e-12) * 100:.1f} % | {pos[:k30].sum() / max(tot, 1e-12) * 100:.1f} % | "
            f"{apx.mean() * 100:.2f} |")

    say()
    say("## H. Two-stage cascade without reuse: cheap budget c, escalate a fraction p to full (cost g_c + p * g_full)")
    say("Signals use only the cheap pass. 'learned' = logistic model on the cheap similarity profile predicting "
        "an AP loss > 1 point, cross-fitted over two halves of the queries (labels of held-out identities).")
    say("| cheap | signal | p | mean GFLOPs | mAP | fixed frontier | gain |")
    say("| --- | --- | --- | --- | --- | --- | --- |")
    halfH = np.zeros(len(valid), bool)
    halfH[rng.permutation(len(valid))[: len(valid) // 2]] = True
    for c in [n for n in ("128x64_d12", "160x80_d12") if n in S]:
        s, fullap = S[c], S[full]["ap"]
        sims = s["sim"]
        X = np.c_[sims, sims[:, :1] - sims[:, 1:], sims.mean(1), sims.std(1), s["clf"]]
        y = (np.nan_to_num(fullap - s["ap"]) > 0.01).astype(float)
        risk = np.zeros(len(valid))
        for side in (True, False):
            tr = valid & (halfH == side)
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
            w = logistic_fit((X[tr] - mu) / sd, y[tr])
            risk[halfH != side] = logistic_pred(w, (X - mu) / sd)[halfH != side]
        sig = {"top-1 sim (E17)": -sims[:, 0], "margin s1-s2": -(sims[:, 0] - sims[:, 1]),
               "learned AP-loss risk": risk, "oracle AP loss": np.nan_to_num(fullap - s["ap"]),
               "random": rng.random(len(valid))}
        for k, r in sig.items():
            order = np.argsort(-r[valid])
            for pp in (0.05, 0.1, 0.2, 0.3):
                kk = int(round(pp * valid.sum()))
                apx = s["ap"][valid].copy()
                apx[order[:kk]] = fullap[valid][order[:kk]]
                g = s["g"] + pp * S[full]["g"]
                m = np.nanmean(apx) * 100
                say(f"| {c} | {k} | {pp} | {g:.3f} | {m:.2f} | {frontier(g):.2f} | {m - frontier(g):+.2f} |")

    depth = sorted([n for n in names if n.startswith(a.res + "_d")], key=lambda n: int(n.split("_d")[1]))
    ds = [int(n.split("_d")[1]) for n in depth]
    has_exits = len(depth) > 1

    say()
    say("## B. Oracles (cost includes the backbone only; mAP over valid queries)")
    say("| oracle | mean GFLOPs | mAP | fixed frontier at that cost |")
    say("| --- | --- | --- | --- |")
    cand = sorted(names, key=lambda n: S[n]["g"])
    for kind in ("consistent", "no AP loss"):
        ok = np.stack([S[n]["cons"] if kind == "consistent" else S[n]["ap"] >= S[full]["ap"] - 1e-9 for n in cand], 1)
        first = np.where(ok.any(1), ok.argmax(1), cand.index(full))
        cost = np.array([S[cand[i]]["g"] for i in first])
        ap = np.array([S[cand[i]]["ap"][q] for q, i in enumerate(first)])
        g, m = cost[valid].mean(), np.nanmean(ap[valid]) * 100
        say(f"| any budget, {kind} (selector: knows the budget in advance) | {g:.3f} | {m:.2f} | {frontier(g):.2f} |")
        if has_exits:
            okd = np.stack([S[n]["cons"] if kind == "consistent" else S[n]["ap"] >= S[full]["ap"] - 1e-9
                            for n in depth], 1)
            fd = np.where(okd.any(1), okd.argmax(1), len(depth) - 1)
            cost = np.array([S[depth[i]]["g"] + (i + 1) * search for i in fd])
            ap = np.array([S[depth[i]]["ap"][q] for q, i in enumerate(fd)])
            g, m = cost[valid].mean(), np.nanmean(ap[valid]) * 100
            say(f"| depth exits at {a.res}, {kind} (CALM local oracle, with reuse) | {g:.3f} | {m:.2f} | {frontier(g):.2f} |")

    if has_exits:
        say()
        say(f"## C. Confidence measures at each exit ({a.res}): AUROC for predicting top-1 consistency")
        meas = {"margin s1-s2": lambda s: s["sim"][:, 0] - s["sim"][:, 1],
                "top-1 sim": lambda s: s["sim"][:, 0],
                "saturation cos": lambda s: s["sat"],
                "classifier softmax margin": lambda s: s["clf"]}
        say("| exit | consistent | " + " | ".join(meas) + " |")
        say("| --- | --- | " + " | ".join("---" for _ in meas) + " |")
        for n in depth[:-1]:
            s = S[n]
            y = s["cons"][valid]
            say(f"| {n} | {y.mean() * 100:.1f} | " + " | ".join(
                f"{auroc(np.nan_to_num(f(s)[valid], nan=-1), y):.3f}" for f in meas.values()) + " |")

        # D. policies
        say()
        say(f"## D. Early-exit policies at {a.res} (exit at the first exit whose confidence >= threshold)")
        feats = lambda s: np.c_[s["sim"][:, 0], s["sim"][:, 0] - s["sim"][:, 1], s["sim"][:, 0] - s["sim"][:, 4],
                                np.nan_to_num(s["sat"], nan=0), s["clf"]]
        conf = {k: np.stack([np.nan_to_num(f(S[n]), nan=-1) for n in depth[:-1]], 1) for k, f in meas.items()}
        # learned exit classifier (CALM): trained on half of the queries, applied to the other half
        perm = rng.permutation(len(valid))
        half = np.zeros(len(valid), bool)
        half[perm[: len(perm) // 2]] = True
        learned = np.zeros((len(valid), len(depth) - 1))
        for side in (True, False):
            tr = valid & (half == side)
            Xtr = np.concatenate([np.c_[feats(S[n])[tr], np.full(tr.sum(), d)] for n, d in zip(depth[:-1], ds)])
            ytr = np.concatenate([S[n]["cons"][tr] for n in depth[:-1]]).astype(float)
            w = logistic_fit(Xtr, ytr)
            for j, (n, d) in enumerate(zip(depth[:-1], ds)):
                learned[~(half == side), j] = logistic_pred(w, np.c_[feats(S[n]), np.full(len(valid), d)])[~(half == side)]
        conf["learned (cross-fitted)"] = learned
        aps = np.stack([S[n]["ap"] for n in depth], 1)
        cons = np.stack([S[n]["cons"] for n in depth], 1)
        soft = np.stack([S[n]["soft"] for n in depth], 1)
        gs = np.array([S[n]["g"] for n in depth]) + (np.arange(len(depth)) + 1) * search

        def policy(c, lam):
            ok = c >= lam
            first = np.where(ok.any(1), ok.argmax(1), len(depth) - 1)
            return first

        say("| measure | target consistency | threshold | mean GFLOPs | mAP | consistency | frontier mAP at that cost | gain |")
        say("| --- | --- | --- | --- | --- | --- | --- | --- |")
        curves = {}
        for k, c in conf.items():
            lams = np.unique(np.quantile(c[valid], np.linspace(0, 1, 201)))
            pts = []
            for lam in lams:
                f = policy(c, lam)
                pts.append((gs[f][valid].mean(), np.nanmean(aps[np.arange(len(f)), f][valid]) * 100,
                            cons[np.arange(len(f)), f][valid].mean() * 100, lam))
            curves[k] = pts
            for target in (99, 97, 95, 90):
                okp = [q for q in pts if q[2] >= target]
                if okp:
                    g, m, cr, lam = min(okp, key=lambda q: q[0])
                    say(f"| {k} | {target} % | {lam:.4f} | {g:.3f} | {m:.2f} | {cr:.1f} | {frontier(g):.2f} | {m - frontier(g):+.2f} |")

        # E. margin certificate: top1 unchanged whenever margin > 2 * drift (|cos change| <= ||e_b - e_full||)
        say()
        say("## E. Margin certificate (consistency is guaranteed whenever s1 - s2 > 2 * drift)")
        viol = sum(int(((S[n]["sim"][:, 0] - S[n]["sim"][:, 1] > 2 * S[n]["drift"] + 1e-3) & ~S[n]["cons"]).sum())
                   for n in depth[:-1])
        cert = np.mean([((S[n]["sim"][:, 0] - S[n]["sim"][:, 1]) > 2 * S[n]["drift"])[valid].mean() for n in depth[:-1]])
        if a.cons == "top1":
            say(f"Deterministic check: {viol} queries violate the bound over all exits (must be 0, up to fp16).")
        say(f"Fraction of (query, exit) pairs certified with the TRUE drift: {cert * 100:.1f} %")
        say("| exit | certified with true drift | consistent | certified with conformal drift bound (alpha 0.05, calib half) |")
        say("| --- | --- | --- | --- |")
        for n in depth[:-1]:
            s = S[n]
            mg = s["sim"][:, 0] - s["sim"][:, 1]
            qd = np.quantile(s["drift"][valid & half], 0.95)
            ev = valid & ~half
            say(f"| {n} | {(mg > 2 * s['drift'])[valid].mean() * 100:.1f} | {s['cons'][valid].mean() * 100:.1f} | "
                f"{(mg > 2 * qd)[ev].mean() * 100:.1f} (bound {qd:.3f}) |")

        # F. CALM calibration on random splits
        say()
        say(f"## F. CALM calibration (LTT, fixed-sequence testing, Hoeffding-Bentkus, eps {a.eps}); "
            f"{a.trials} random 50/50 calibration / evaluation splits")
        say("| measure | delta | mean GFLOPs (eval) | mAP (eval) | inconsistency (eval), mean / 95th pct | fraction of trials violating delta |")
        say("| --- | --- | --- | --- | --- | --- |")
        idx = np.flatnonzero(valid)
        for k in ("margin s1-s2", "learned (cross-fitted)"):
            c = conf[k]
            lams = np.quantile(c[valid], np.linspace(1, 0, 41))  # descending thresholds, coarse grid
            for delta in (0.01, 0.02, 0.05, 0.10):
                res = []
                for _ in range(a.trials):
                    sh = rng.permutation(idx)
                    cal, ev = sh[: len(sh) // 2], sh[len(sh) // 2:]
                    chosen = np.inf
                    for lam in lams:
                        f = policy(c[cal], lam)
                        risk = 1 - soft[cal][np.arange(len(cal)), f].mean()
                        if hb_pvalue(risk, len(cal), delta) > a.eps:
                            break
                        chosen = lam
                    f = policy(c[ev], chosen)
                    res.append((gs[f].mean(), np.nanmean(aps[ev][np.arange(len(ev)), f]) * 100,
                                1 - soft[ev][np.arange(len(ev)), f].mean()))
                r = np.array(res)
                say(f"| {k} | {delta} | {r[:, 0].mean():.3f} | {r[:, 1].mean():.2f} | "
                    f"{r[:, 2].mean() * 100:.2f} / {np.quantile(r[:, 2], 0.95) * 100:.2f} % | "
                    f"{(r[:, 2] > delta).mean() * 100:.1f} % |")
    say()
open(a.out, "w", encoding="utf-8").write("\n".join(L) + "\n")
print("saved", a.out)
