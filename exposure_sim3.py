"""
exposure_sim3.py -- version 3 of the migration-window exposure model (ECC to SAP S/4HANA in RISE with SAP).

Run:  python exposure_sim3.py --out results        (about 25 minutes; set --quick for a fast check)
Requires: Python 3.10+, numpy, scikit-learn.

Changes from version 2:
  * Inputs calibrated to public sources (see CALIBRATION below): foothold weights from Verizon DBIR 2025,
    schedule slips from the Horvath 2025 study of 200 SAP companies, attacker dwell time from Mandiant M-Trends 2025.
  * Intrusion-before-detection measure: an intrusion starts on a random day during the project and is detected after
    a dwell time drawn from a log-normal with the M-Trends median; we measure the chance it reaches a production
    database first.
  * Project draws and process randomness use separate random streams, so policies are compared on the same projects
    (paired comparisons with bootstrap confidence intervals).
  * Forecast tested in-distribution and on a shifted regime (weaker feature effects, noisier projects).
  * Global sensitivity analysis: Latin hypercube over edge probabilities and process inputs, with partial rank
    correlation coefficients (PRCC) and ranking stability.
All inputs remain assumptions; results compare policies and are not breach probabilities.
"""
from __future__ import annotations
import argparse, hashlib, json, os
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor

CFG = dict(
    projects=1000, seed=2026, horizon_days=450, perc_samples=3000,
    # DBIR 2025 initial access: phishing 16% -> laptop; exploitation 20% -> internet-facing gateway;
    # credential abuse 22% split by third-party share 30% -> vendor 6.6, employee 15.4. Normalized over 58.
    entries={"user_lan": 0.55, "vendor_vpn": 0.11, "dmz": 0.34},
    crown=["ecc_db", "rise_db"],
    p={"app": 0.03, "app_creds": 0.12, "admin": 0.10, "broad": 0.30, "shared_cred": 0.35,
       "jit": 0.04, "share_rw": 0.15, "push_only": 0.05, "phish_idp": 0.02, "idp_admin": 0.10},
    plan={"connectivity_build": 0, "mock1": 60, "mock2": 110, "dress": 150, "cutover": 180, "hypercare_end": 240},
    mock_len=14, cutover_len=4,
    # calibrated: mean total delay at cutover ~30% of the 180-day plan, <10% of projects on schedule (Horvath 2025)
    slip_base_days=10.7, slip_p=0.85, slip_sigma=0.6, project_effect_sd=0.45,
    coef=dict(dq=1.2, cc=0.9, itf=0.7, exp=0.8),
    # attacker dwell time before detection: log-normal, median 11 days (M-Trends 2025 global median)
    dwell_median=11.0, dwell_sigma=0.9, campaigns=300,
    window_buffer_days=3, ml_margin_days=1, approval_lead_days=(1.5, 0.6),
    removal_delay_days=(75.0, 0.9), never_removed=0.15, hypercare_validation_days=30,
    train_projects=3000, train_seed=777, gsa_samples=160, gsa_projects=60, gsa_perc=1500,
)
MILESTONES = ["mock1", "mock2", "dress", "cutover"]
CONTROLS = {"P0": set(), "P1": {"least_priv"}, "P2": {"least_priv", "time_box"},
            "P3": {"least_priv", "time_box", "personal_jit", "transfer_zone"}}
ONPREM = ["ecc_app", "ecc_db", "sum_host", "staging", "jump_host", "pi_po"]
RISE = ["rise_app", "rise_db"]
MULT = {}          # optional per-edge multipliers for the topology-robustness runs


def baseline_edges(day, golive):
    p = CFG["p"]
    e = [("user_lan", "ecc_app", p["app"]), ("user_lan", "idp", p["phish_idp"]), ("idp", "jump_host", p["idp_admin"]),
         ("jump_host", "ecc_app", p["admin"]), ("jump_host", "ecc_db", p["admin"]), ("ecc_app", "ecc_db", p["app_creds"]),
         ("dmz", "pi_po", p["app"]), ("pi_po", "ecc_app", p["app"]), ("vendor_vpn", "jump_host", p["admin"] * 0.6)]
    if day >= golive:
        e += [("user_lan", "rise_app", p["app"]), ("pi_po", "rise_app", p["app"]), ("rise_app", "rise_db", p["app_creds"])]
    return e


def temp_edges(controls):
    p = CFG["p"]; E = []
    lp, jit, tz = "least_priv" in controls, "personal_jit" in controls, "transfer_zone" in controls
    admin = p["jit"] if jit else p["admin"]
    if lp:
        E += [("sum_host", "ecc_db", p["admin"], "migration"), ("sum_host", "rise_db", p["admin"], "migration")]
        if tz:
            E += [("sum_host", "staging", p["push_only"], "migration"), ("staging", "rise_db", p["push_only"], "migration"),
                  ("jump_host", "sum_host", admin, "migration")]
        else:
            E += [("sum_host", "staging", p["share_rw"], "migration"), ("staging", "rise_db", p["share_rw"], "migration"),
                  ("ecc_app", "staging", p["share_rw"], "migration"), ("user_lan", "sum_host", admin, "migration")]
        E += [("vendor_vpn", "sum_host", admin, "migration"), ("jump_host", "rise_db", admin, "validation")]
    else:
        E += [(a, b, p["broad"], "migration") for a in ONPREM for b in RISE]
        E += [(b, a, p["broad"], "migration") for a in ONPREM for b in RISE]
        E += [("user_lan", "sum_host", p["admin"], "migration"), ("vendor_vpn", "sum_host", p["admin"], "migration"),
              ("jump_host", "rise_db", p["admin"], "validation")]
    if not jit:
        E += [("ecc_db", "rise_db", p["shared_cred"], "migration"), ("sum_host", "rise_db", p["shared_cred"], "migration"),
              ("sum_host", "ecc_db", p["shared_cred"], "migration")]
    return E


def scaled(edges):
    if not MULT: return edges
    return [(a, b, min(0.95, q * MULT.get((a, b), 1.0))) + tuple(rest) for a, b, q, *rest in edges]


_cache = {}
def reach_prob(edges, crown):
    key = (tuple(sorted((a, b, round(q, 4)) for a, b, q in edges)), tuple(crown))
    if key in _cache: return _cache[key]
    E = key[0]
    nodes = sorted({x for a, b, _ in E for x in (a, b)} | set(CFG["entries"]))
    idx = {n: i for i, n in enumerate(nodes)}
    rng = np.random.default_rng(int(hashlib.sha256(repr(key).encode()).hexdigest()[:12], 16)); S = CFG["perc_samples"]
    src = np.array([idx[a] for a, _, _ in E]); dst = np.array([idx[b] for _, b, _ in E]); pr = np.array([q for _, _, q in E])
    open_ = rng.random((S, len(E))) < pr
    cr = [idx[c] for c in crown if c in idx]
    total = 0.0
    if cr:
        for ent, w in CFG["entries"].items():
            reached = np.zeros((S, len(nodes)), bool); reached[:, idx[ent]] = True
            for _ in range(len(nodes)):
                new = reached[:, src] & open_; upd = reached.copy()
                for j in range(len(E)): upd[:, dst[j]] |= new[:, j]
                if (upd == reached).all(): break
                reached = upd
            total += w * reached[:, cr].any(axis=1).mean()
    _cache[key] = float(total)
    return _cache[key]


# ---------------------------------------------------------------- schedule with project features
def new_project(rng, regime=None):
    cf = (regime or {}).get("coef", CFG["coef"]); usd = (regime or {}).get("project_effect_sd", CFG["project_effect_sd"])
    f = dict(data_quality=rng.random(), custom_code=rng.random(), interfaces=rng.random(), team_experience=rng.random())
    u = rng.normal(0, usd)                                                        # not observed by any forecast
    med = CFG["slip_base_days"] * np.exp(cf["dq"] * (0.5 - f["data_quality"]) + cf["cc"] * (f["custom_code"] - 0.5)
                                         + cf["itf"] * (f["interfaces"] - 0.5) - cf["exp"] * (f["team_experience"] - 0.5) + u)
    inc = [(rng.lognormal(np.log(med), CFG["slip_sigma"]) if rng.random() < CFG["slip_p"] else 0.0) for _ in MILESTONES]
    plan = CFG["plan"]; actual = {}; cum = 0.0
    for m, x in zip(MILESTONES, inc):
        cum += x; actual[m] = plan[m] + int(round(cum))
    actual["hypercare_end"] = actual["cutover"] + (plan["hypercare_end"] - plan["cutover"])
    return f, inc, actual


def feat_row(f, k, prev):
    """Features known when the window for milestone k is approved (at the end of milestone k-1)."""
    return [f["data_quality"], f["custom_code"], f["interfaces"], f["team_experience"], k,
            float(np.mean(prev)) if prev else -1.0, float(sum(x > 0 for x in prev)), float(len(prev))]


class Forecaster:
    def fit(self, n, seed):
        rng = np.random.default_rng(seed); X, y = [], []
        for _ in range(n):
            f, inc, _ = new_project(rng)
            for k in range(len(MILESTONES)):
                X.append(feat_row(f, k, inc[:k])); y.append(inc[k])
        X, y = np.array(X), np.array(y)
        kw = dict(n_estimators=300, max_depth=3, learning_rate=0.05, random_state=1)
        self.lo = GradientBoostingRegressor(loss="quantile", alpha=0.10, **kw).fit(X, y)
        self.hi = GradientBoostingRegressor(loss="quantile", alpha=0.90, **kw).fit(X, y)
        self.mid = GradientBoostingRegressor(loss="quantile", alpha=0.50, **kw).fit(X, y)
        self.global_median = float(np.median(y))
        return self

    def interval(self, f, k, prev):
        x = np.array([feat_row(f, k, prev)])
        return float(self.lo.predict(x)[0]), float(self.mid.predict(x)[0]), float(self.hi.predict(x)[0])


def windows(f, inc, actual, controls, rng, mode, buffer_days, fc):
    plan = CFG["plan"]
    if "time_box" not in controls:
        rem = CFG["horizon_days"] + 1 if rng.random() < CFG["never_removed"] else \
            actual["hypercare_end"] + rng.lognormal(np.log(CFG["removal_delay_days"][0]), CFG["removal_delay_days"][1])
        span = [(plan["connectivity_build"], int(rem))]
        return {"migration": span, "validation": span}, 0.0, 0
    blocked = 0.0; misses = 0; mig = []; val = []
    for k, m in enumerate(MILESTONES):
        L = CFG["mock_len"] if m != "cutover" else CFG["cutover_len"]
        cum_prev = sum(inc[:k])
        if mode == "fixed":
            ps, pe = plan[m] - buffer_days, plan[m] + L + buffer_days
        elif mode == "shift":
            c = plan[m] + cum_prev; ps, pe = c - buffer_days, c + L + buffer_days
        else:  # ml
            lo, _, hi = fc.interval(f, k, inc[:k]); c = plan[m] + cum_prev
            ps, pe = c + min(0.0, lo) - CFG["ml_margin_days"], c + max(hi, 0.0) + L + CFG["ml_margin_days"]
        as_, ae = actual[m], actual[m] + L
        if as_ < ps or ae > pe:
            misses += 1
            blocked += rng.lognormal(np.log(CFG["approval_lead_days"][0]), CFG["approval_lead_days"][1])
            ps, pe = min(ps, as_), max(pe, ae)
        mig.append((int(np.floor(ps)), int(np.ceil(pe)))); val.append(mig[-1])
    val.append((actual["cutover"], actual["cutover"] + CFG["hypercare_validation_days"]))
    return {"migration": mig, "validation": val}, blocked, misses


def run_project(controls, rng_proj, rng_proc, mode="fixed", buffer_days=None, fc=None):
    buffer_days = CFG["window_buffer_days"] if buffer_days is None else buffer_days
    f, inc, actual = new_project(rng_proj)
    win, blocked, misses = windows(f, inc, actual, controls, rng_proc, mode, buffer_days, fc)
    T = scaled(temp_edges(controls)); golive = actual["cutover"] + CFG["cutover_len"]
    H = CFG["horizon_days"]; pw = np.zeros(H); pb = np.zeros(H); n_rules = np.zeros(H)
    def active(day, need): return any(s <= day < e for s, e in win[need])
    for d in range(H):
        base = scaled(baseline_edges(d, golive))
        tmp = [(a, b, q) for a, b, q, need in T if active(d, need)]
        n_rules[d] = len(tmp); pb[d] = reach_prob(base, CFG["crown"])
        pw[d] = max(pb[d], reach_prob(base + tmp, CFG["crown"])) if tmp else pb[d]   # more edges never reduce reach
    return dict(pw=pw, pb=pb, excess=np.maximum(0, pw - pb), rules=n_rules, blocked=blocked, misses=misses,
                open_days=int((n_rules > 0).sum()), end=actual["hypercare_end"],
                debt90=float(n_rules[min(H - 1, actual["hypercare_end"] + 90)]))


def intrusion(out, dwell_median, seed=5, baseline=False):
    """Mean extra chance that an intrusion starting on a random project day reaches a production database before it
    is detected (dwell ~ log-normal). Same campaign draws for every policy (paired)."""
    rng = np.random.default_rng(seed); K = CFG["campaigns"]; res = []
    for o in out:
        lw = np.concatenate([[0], np.cumsum(np.log1p(-np.clip(o["pw"], 0, 0.999999)))])
        lb = np.concatenate([[0], np.cumsum(np.log1p(-np.clip(o["pb"], 0, 0.999999)))])
        s = rng.integers(0, min(o["end"], len(o["pw"]) - 1), K); dwell = np.ceil(rng.lognormal(np.log(dwell_median), CFG["dwell_sigma"], K)).astype(int)
        e = np.minimum(s + np.maximum(dwell, 1), len(o["pw"]))
        pbase = 1 - np.exp(lb[e] - lb[s])
        res.append(float(np.mean(pbase)) if baseline else float(np.mean((1 - np.exp(lw[e] - lw[s])) - pbase)))
    return np.array(res)


def run_policy(controls, n, seed, mode="fixed", buffer_days=None, fc=None, keep=False):
    rp = np.random.default_rng(seed); rq = np.random.default_rng(seed + 100000)
    out = [run_project(controls, rp, rq, mode, buffer_days, fc) for _ in range(n)]
    r = dict(excess_days=np.array([o["excess"].sum() for o in out]), blocked=np.array([o["blocked"] for o in out]),
             misses=np.array([o["misses"] for o in out]), open_days=np.array([o["open_days"] for o in out]),
             intrusion=intrusion(out, CFG["dwell_median"]), intrusion_base=intrusion(out, CFG["dwell_median"], baseline=True), debt90=np.array([o["debt90"] for o in out]),
             curve=np.mean([o["excess"][:400] for o in out], axis=0))
    if keep: r["out"] = out
    return r


def boot(x, seed=7):
    x = np.asarray(x, float); rng = np.random.default_rng(seed); bs = rng.choice(x, (2000, len(x))).mean(1)
    return [float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def summary(r):
    return dict(excess_days=boot(r["excess_days"]), blocked_days=boot(r["blocked"]), misses=float(r["misses"].mean()),
                open_days=float(r["open_days"].mean()), intrusion=boot(r["intrusion"]), intrusion_base=float(r["intrusion_base"].mean()),
                peak_daily=float(np.max(r["curve"])), share_rules_left_90d=float(np.mean(r["debt90"] > 0)))


def paired(a, b):
    """Mean of a - b over the same projects, with a bootstrap 95% CI."""
    return boot(np.asarray(a) - np.asarray(b))


def forecast_eval(fc, n, seed, regime=None):
    rng = np.random.default_rng(seed); err = {"plan": [], "shift": [], "shift_typical": [], "ml": []}; cover = []
    for _ in range(n):
        f, inc, _ = new_project(rng, regime)
        for k in range(4):
            truth = sum(inc[:k + 1]); lo, mid, hi = fc.interval(f, k, inc[:k]); prev = sum(inc[:k])
            for key, v in {"plan": 0.0, "shift": prev, "shift_typical": prev + fc.global_median, "ml": prev + mid}.items():
                err[key].append(abs(truth - v))
            cover.append(prev + lo <= truth <= prev + hi)
    e = {k: np.array(v) for k, v in err.items()}
    return dict(mae={k: float(v.mean()) for k, v in e.items()}, coverage_80=float(np.mean(cover)),
                ml_minus_shift_typical=boot(e["ml"] - e["shift_typical"]))


def lhs(n, k, rng):
    u = (rng.permuted(np.tile(np.arange(n), (k, 1)), axis=1).T + rng.random((n, k))) / n
    return u


def prcc(X, y):
    """Partial rank correlation of each column of X with y."""
    from scipy.stats import rankdata
    R = np.column_stack([rankdata(c) for c in X.T]); ry = rankdata(y); out = []
    for j in range(R.shape[1]):
        Z = np.column_stack([np.ones(len(ry)), np.delete(R, j, axis=1)])
        rx = R[:, j] - Z @ np.linalg.lstsq(Z, R[:, j], rcond=None)[0]; rr = ry - Z @ np.linalg.lstsq(Z, ry, rcond=None)[0]
        out.append(float(np.corrcoef(rx, rr)[0, 1]))
    return out


def gsa(seed):
    """Latin hypercube over every edge-class probability (x1/3 to x3 of the base value) and three process inputs."""
    base_p = dict(CFG["p"]); base = {k: CFG[k] for k in ("never_removed", "removal_delay_days", "approval_lead_days")}
    names = ["p_" + k for k in base_p] + ["never_removed", "removal_median", "vendor_share"]
    rng = np.random.default_rng(seed); U = lhs(CFG["gsa_samples"], len(names), rng); rows = []
    old_entries = dict(CFG["entries"]); old_perc = CFG["perc_samples"]; CFG["perc_samples"] = CFG["gsa_perc"]
    for i in range(CFG["gsa_samples"]):
        x = {}
        for j, k in enumerate(base_p):
            x["p_" + k] = float(np.exp(np.log(base_p[k] / 3) + U[i, j] * np.log(9)))
        x["never_removed"] = 0.05 + 0.45 * U[i, len(base_p)]
        x["removal_median"] = 15 + 165 * U[i, len(base_p) + 1]
        x["vendor_share"] = 0.05 + 0.35 * U[i, len(base_p) + 2]
        CFG["p"] = {k: min(0.9, x["p_" + k]) for k in base_p}; CFG["never_removed"] = x["never_removed"]
        CFG["removal_delay_days"] = (x["removal_median"], 0.9)
        rest = 1 - x["vendor_share"]; CFG["entries"] = {"user_lan": rest * 0.55 / 0.89, "vendor_vpn": x["vendor_share"], "dmz": rest * 0.34 / 0.89}
        _cache.clear()
        y = {k: float(run_policy(CONTROLS[k], CFG["gsa_projects"], seed + i)["excess_days"].mean()) for k in CONTROLS}
        rows.append(dict(x=[x[n] for n in names], y=y))
    CFG["p"] = base_p; CFG["entries"] = old_entries; CFG["perc_samples"] = old_perc
    for k, v in base.items(): CFG[k] = v
    _cache.clear()
    X = np.array([r["x"] for r in rows])
    ys = {k: np.log(np.array([r["y"][k] for r in rows]) + 1e-6) for k in CONTROLS}
    return dict(names=names, rows=rows, prcc={k: prcc(X, ys[k]) for k in ("P0", "P2", "P3")},
                rank_held=float(np.mean([r["y"]["P0"] > r["y"]["P1"] > r["y"]["P2"] > r["y"]["P3"] for r in rows])),
                p3_vs_p0_reduction=[float(1 - r["y"]["P3"] / r["y"]["P0"]) for r in rows])


def main(out, quick=False):
    if quick: CFG.update(projects=150, train_projects=800, gsa_samples=12, gsa_projects=20)
    os.makedirs(out, exist_ok=True); N = CFG["projects"]; S = CFG["seed"]; res = {"config": CFG, "plan": CFG["plan"]}
    fc = Forecaster().fit(CFG["train_projects"], CFG["train_seed"])
    shifted = dict(coef=dict(dq=0.6, cc=0.45, itf=0.35, exp=0.4), project_effect_sd=0.9)
    res["forecast"] = forecast_eval(fc, 1000, S + 50); res["forecast_shifted"] = forecast_eval(fc, 1000, S + 51, shifted)
    res["feature_importance"] = dict(zip(["data_quality", "custom_code", "interfaces", "team_experience", "milestone", "mean_prev_slip", "n_prev_slips", "n_prev"],
                                         fc.mid.feature_importances_.round(3).tolist()))
    print("forecast", res["forecast"], res["forecast_shifted"])
    # calibration check of the schedule model
    rng = np.random.default_rng(S + 60); tot = np.array([sum(new_project(rng)[1]) for _ in range(4000)])
    res["schedule_check"] = dict(mean_delay_days=float(tot.mean()), share_of_plan=float(tot.mean() / 180), on_schedule=float(np.mean(tot <= 7)))
    R = {}
    for k in ["P0", "P1", "P2", "P3"]:
        R[k] = run_policy(CONTROLS[k], N, S, keep=True); res.setdefault("policies", {})[k] = summary(R[k]); print(k, res["policies"][k])
    res["curves"] = {k: R[k]["curve"].round(5).tolist() for k in R}
    res["paired_vs_P0"] = {k: paired(R[k]["excess_days"], R["P0"]["excess_days"]) for k in ("P1", "P2", "P3")}
    # dwell-time sensitivity: faster or slower detection, same projects
    res["dwell"] = {str(m): dict(base=float(intrusion(R["P0"]["out"], m, baseline=True).mean()), **{k: boot(intrusion(R[k]["out"], m))[0] for k in R}) for m in (3, 5, 11, 26, 60)}
    # windowing with paired comparisons (same projects for every mode)
    res["windowing"] = {}; WR = {}
    for pol in ("P2", "P3"):
        for lab, mode, b in [("fixed_3", "fixed", 3), ("fixed_14", "fixed", 14), ("shift_3", "shift", 3), ("ml", "ml", None)]:
            WR[(pol, lab)] = run_policy(CONTROLS[pol], N, S + 10, mode=mode, buffer_days=b, fc=fc)
            res["windowing"][f"{pol}_{lab}"] = summary(WR[(pol, lab)])
        res["windowing"][f"{pol}_ml_vs_fixed3"] = dict(blocked=paired(WR[(pol, "ml")]["blocked"], WR[(pol, "fixed_3")]["blocked"]),
                                                       exposure=paired(WR[(pol, "ml")]["excess_days"], WR[(pol, "fixed_3")]["excess_days"]))
        res["windowing"][f"{pol}_ml_vs_shift3"] = dict(blocked=paired(WR[(pol, "ml")]["blocked"], WR[(pol, "shift_3")]["blocked"]),
                                                       exposure=paired(WR[(pol, "ml")]["excess_days"], WR[(pol, "shift_3")]["excess_days"]))
        print(pol, {k: v for k, v in res["windowing"].items() if k.startswith(pol)})
    # ablation
    ab = {}; allc = CONTROLS["P3"]
    for c in sorted(allc):
        ab["remove_" + c] = summary(run_policy(allc - {c}, N // 2, S + 1))
        ab["add_" + c] = summary(run_policy({c} | ({"least_priv"} if c == "transfer_zone" else set()), N // 2, S + 1))
    ab["P0_half"] = summary(run_policy(CONTROLS["P0"], N // 2, S + 1)); ab["P3_half"] = summary(run_policy(allc, N // 2, S + 1))
    res["ablation"] = ab
    json.dump(res, open(f"{out}/results.json", "w"), indent=1, default=float)
    res["gsa"] = gsa(S + 500)
    print("gsa rank held", res["gsa"]["rank_held"], "prcc", {k: [round(x, 2) for x in v] for k, v in res["gsa"]["prcc"].items()})
    json.dump(res, open(f"{out}/results.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="results"); ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(); main(a.out, a.quick)
