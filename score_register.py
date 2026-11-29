"""
score_register.py -- score a temporary-access register from an SAP migration with the exposure model.

Usage:
    python score_register.py example_register.csv --start 2026-01-05 --golive 2026-07-06 --out register_report

Register columns (one row per temporary rule or account):
    rule_id      free text
    source       one of: user_lan, vendor_vpn, dmz, ecc_app, ecc_db, sum_host, staging, jump_host, pi_po, idp
    destination  one of: ecc_db, sum_host, staging, jump_host, rise_app, rise_db, ecc_app
    kind         one of: app, admin, broad, shared_cred, jit, share_rw, push_only
    opened       YYYY-MM-DD
    closed       YYYY-MM-DD, or empty if still open

Output: exposure-days for the register, a daily curve, and each rule's contribution (exposure lost when that one
rule is removed). Edge probabilities come from CFG["p"] in exposure_sim3.py; they are assumptions, so use the
output to compare rules and options, not as a breach probability.
"""
import argparse, csv, datetime as dt, json, os
import numpy as np
import exposure_sim3 as M

KIND = {"app": "app", "admin": "admin", "broad": "broad", "shared_cred": "shared_cred", "jit": "jit",
        "share_rw": "share_rw", "push_only": "push_only"}


def load(path, start):
    rows = []
    for r in csv.DictReader(open(path)):
        o = (dt.date.fromisoformat(r["opened"]) - start).days
        c = (dt.date.fromisoformat(r["closed"]) - start).days if r["closed"].strip() else None
        rows.append(dict(id=r["rule_id"], src=r["source"], dst=r["destination"], p=M.CFG["p"][KIND[r["kind"]]], o=o, c=c))
    return rows


def exposure(rows, golive, horizon):
    curve = np.zeros(horizon)
    for d in range(horizon):
        base = M.baseline_edges(d, golive)
        tmp = [(r["src"], r["dst"], r["p"]) for r in rows if r["o"] <= d < (r["c"] if r["c"] is not None else horizon)]
        if tmp:
            pb = M.reach_prob(base, M.CFG["crown"]); curve[d] = max(0.0, M.reach_prob(base + tmp, M.CFG["crown"]) - pb)
    return curve


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("register"); ap.add_argument("--start", required=True)
    ap.add_argument("--golive", required=True); ap.add_argument("--horizon", type=int, default=450); ap.add_argument("--out", default="register_report")
    a = ap.parse_args(); start = dt.date.fromisoformat(a.start); golive = (dt.date.fromisoformat(a.golive) - start).days
    rows = load(a.register, start); os.makedirs(a.out, exist_ok=True)
    curve = exposure(rows, golive, a.horizon); total = float(curve.sum())
    contrib = []
    for i, r in enumerate(rows):
        rest = rows[:i] + rows[i + 1:]
        contrib.append(dict(rule_id=r["id"], contribution=total - float(exposure(rest, golive, a.horizon).sum()),
                            days_open=(r["c"] if r["c"] is not None else a.horizon) - r["o"]))
    contrib.sort(key=lambda x: -x["contribution"])
    rep = dict(exposure_days=total, peak_daily=float(curve.max()), open_rules_today=sum(r["c"] is None for r in rows),
               contributions=contrib, curve=curve.round(5).tolist())
    json.dump(rep, open(f"{a.out}/report.json", "w"), indent=1)
    with open(f"{a.out}/contributions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["rule_id", "contribution", "days_open"]); w.writeheader(); w.writerows(contrib)
    print(f"exposure-days {total:.2f}; top rules:", [(c["rule_id"], round(c["contribution"], 2)) for c in contrib[:5]])


if __name__ == "__main__":
    main()
