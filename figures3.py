"""figures3.py -- figures for version 3 (reads results/results.json and register_report/report.json)."""
import json, os, shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

OI = dict(black="#000000", orange="#E69F00", sky="#56B4E9", green="#009E73", blue="#0072B2",
          vermillion="#D55E00", purple="#CC79A7", grey="#8C8C8C")
NAVY = "#16324F"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25})
R = json.load(open("results/results.json")); C = R["config"]; plan = R["plan"]; Pz = R["policies"]
REG = json.load(open("register_report/report.json"))
P = ["P0", "P1", "P2", "P3"]
LAB = {"P0": "Open for the project", "P1": "Least privilege", "P2": "Least privilege\n+ time-boxed", "P3": "All four controls"}
LAB1 = {k: v.replace("\n", " ") for k, v in LAB.items()}
COL = {"P0": OI["vermillion"], "P1": OI["orange"], "P2": OI["sky"], "P3": OI["blue"]}
os.makedirs("figures", exist_ok=True)
# f01, f02 and f08 are diagrams included in figures/
save = lambda fig, n: (fig.tight_layout(), fig.savefig(f"figures/{n}", dpi=200, bbox_inches="tight"), plt.close(fig))


def calibration():
    import exposure_sim3 as M
    rng = np.random.default_rng(1); tot = np.array([sum(M.new_project(rng)[1]) for _ in range(4000)])
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.0), gridspec_kw=dict(width_ratios=[1.3, 1]))
    ax[0].hist(100 * tot / 180, bins=40, color=OI["sky"], edgecolor="white")
    ax[0].axvline(100 * tot.mean() / 180, color=NAVY, lw=2); ax[0].text(100 * tot.mean() / 180 + 2, ax[0].get_ylim()[1] * 0.9, f"model mean {100 * tot.mean() / 180:.0f}%", fontsize=9)
    ax[0].axvline(30, color=OI["vermillion"], ls="--", lw=1.8); ax[0].text(31, ax[0].get_ylim()[1] * 0.75, "Horváth 2025: about 30%", color=OI["vermillion"], fontsize=9)
    ax[0].set_xlabel("Delay at cutover, % of the 180-day plan"); ax[0].set_ylabel("Simulated projects")
    src = ["Phishing\n16%", "Credential abuse,\nemployees 15.4%", "Credential abuse,\nthird parties 6.6%", "Exploitation\n20%"]
    ax[1].barh([3, 2, 1, 0], [16, 15.4, 6.6, 20], color=[OI["sky"], OI["sky"], OI["orange"], OI["purple"]])
    ax[1].set_yticks([3, 2, 1, 0]); ax[1].set_yticklabels(src, fontsize=9)
    ax[1].set_xlabel("Share of breaches (Verizon DBIR 2025)")
    for y, t in [(2.5, "employee laptop 55%"), (1, "vendor VPN 11%"), (0, "DMZ gateway 34%")]:
        ax[1].text(21, y, t, va="center", fontsize=8.5, color="#5B6573")
    ax[1].set_xlim(0, 34)
    save(fig, "f03_calibration.png")


def policies():
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.2)); y = np.arange(4)[::-1]
    for i, k in enumerate(P):
        m, lo, hi = Pz[k]["excess_days"]
        ax[0].barh(y[i], m, color=COL[k], height=0.6); ax[0].errorbar(m, y[i], xerr=[[m - lo], [hi - m]], color="#1F2933", capsize=3)
        ax[0].text(m + 0.4, y[i], f"{m:.1f}" if m >= 0.1 else "<0.1", va="center", fontsize=9.5)
        v = 100 * Pz[k]["intrusion"][0]; ax[1].barh(y[i], v, color=COL[k], height=0.6); ax[1].text(v + 0.8, y[i], f"+{v:.0f} pts" if v >= 1 else "<1 pt", va="center", fontsize=9.5)
    for a in ax: a.set_yticks(y); a.set_yticklabels([LAB[k] for k in P])
    ax[1].set_yticklabels([]); ax[0].set_xlim(0, max(Pz["P0"]["excess_days"][0] * 1.2, 5)); ax[1].set_xlim(0, 100 * Pz["P0"]["intrusion"][0] * 1.25)
    ax[0].set_xlabel("Extra exposure-days per project (mean, 95% CI)")
    ax[1].set_xlabel(f"Extra chance an intrusion reaches a production\ndatabase before detection (percentage points;\nbaseline {100 * Pz['P0']['intrusion_base']:.0f}%)")
    save(fig, "f04_policies.png")


def curves():
    fig, ax = plt.subplots(figsize=(11, 4.2)); d = np.arange(len(R["curves"]["P0"]))
    for k in P: ax.plot(d, 100 * np.array(R["curves"][k]), color=COL[k], lw=2, label=LAB1[k])
    top = max(100 * max(R["curves"]["P0"]) * 1.15, 1)
    for n, x in [("mock 1", plan["mock1"]), ("mock 2", plan["mock2"]), ("dress", plan["dress"]), ("cutover", plan["cutover"]), ("hypercare end", plan["hypercare_end"])]:
        ax.axvline(x, color="#9FB3C8", lw=1, ls=":"); ax.text(x + 1.5, top * 0.98, f"{n} (plan)", fontsize=8, color="#5B6573", rotation=90, va="top")
    ax.set_ylim(0, top); ax.set_xlabel("Project day"); ax.set_ylabel("Extra daily chance an attacker\nreaches a production database (%)")
    ax.legend(frameon=False, fontsize=9, loc="upper right", bbox_to_anchor=(1.0, 0.8))
    save(fig, "f05_exposure_over_time.png")


def ablation():
    A = R["ablation"]; names = {"least_priv": "Least privilege", "time_box": "Time-boxed rules", "personal_jit": "Personal JIT accounts\n(no shared account)",
                                "transfer_zone": "Transfer zone\n(with least privilege)"}
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3)); keys = ["least_priv", "time_box", "personal_jit", "transfer_zone"]; y = np.arange(4)[::-1]
    b0 = A["P0_half"]["excess_days"][0]; b3 = A["P3_half"]["excess_days"][0]
    rmax = max(A["remove_" + k]["excess_days"][0] for k in keys)
    for i, k in enumerate(keys):
        v = A["add_" + k]["excess_days"][0]; ax[0].barh(y[i], v, color=OI["sky"], height=0.6); ax[0].text(v + 0.3, y[i], f"{v:.1f}", va="center", fontsize=9.5)
        w = A["remove_" + k]["excess_days"][0]; ax[1].barh(y[i], w, color=OI["orange"], height=0.6); ax[1].text(w + rmax * 0.02, y[i], f"{w:.2f}", va="center", fontsize=9.5)
    ax[0].axvline(b0, color=OI["vermillion"], ls="--"); ax[0].text(b0 - 0.3, 3.45, f"no controls: {b0:.1f}", ha="right", fontsize=8.5, color=OI["vermillion"])
    ax[1].axvline(b3, color=OI["blue"], ls="--"); ax[1].text(b3 + rmax * 0.02, 3.45, f"all four: {b3:.3f}", fontsize=8.5, color=OI["blue"])
    for a in ax: a.set_yticks(y); a.set_yticklabels([names[k] for k in keys], fontsize=9.5)
    ax[1].set_yticklabels([]); ax[0].set_xlim(0, b0 * 1.18); ax[1].set_xlim(0, rmax * 1.25)
    ax[0].set_title("Adding ONE control to an open project", fontsize=10.5, loc="left"); ax[1].set_title("Removing ONE control from the full set", fontsize=10.5, loc="left")
    ax[0].set_xlabel("Extra exposure-days per project"); ax[1].set_xlabel("Extra exposure-days per project")
    save(fig, "f06_ablation.png")


def dwell():
    D = R["dwell"]; ms = sorted(D, key=float); x = [float(m) for m in ms]
    fig, ax = plt.subplots(figsize=(9.5, 4.3))
    for k in P: ax.plot(x, [100 * (D[m]["base"] + D[m][k]) for m in ms], "o-", color=COL[k], lw=2.4 if k == "P3" else 2, label=LAB1[k])
    ax.plot(x, [100 * D[m]["base"] for m in ms], "--", color="#1F2933", lw=1.6, zorder=5, label="Without the migration (overlaps all four controls)")
    ax.axvline(C["dwell_median"], color="#9FB3C8", ls=":"); ax.text(C["dwell_median"] * 1.05, 36, "M-Trends 2025\nmedian: 11 days", fontsize=8.5, color="#5B6573")
    ax.set_xscale("log"); ax.set_xticks(x); ax.set_xticklabels([str(int(v)) for v in x]); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax.set_ylim(0, 100)
    ax.set_xlabel("Median days until an intrusion is detected"); ax.set_ylabel("Chance an intrusion reaches a\nproduction database before detection (%)")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    save(fig, "f07_dwell.png")


def forecast():
    a, b = R["forecast"]["mae"], R["forecast_shifted"]["mae"]
    keys = ["plan", "shift", "shift_typical", "ml"]; labs = ["Planned date", "Plan + delay\nso far", "Plan + delay so far\n+ typical slip", "ML forecast"]
    fig, ax = plt.subplots(figsize=(10, 4.2)); x = np.arange(4); w = 0.38
    ax.bar(x - w / 2, [a[k] for k in keys], width=w, color=OI["blue"], label="Projects like the training data")
    ax.bar(x + w / 2, [b[k] for k in keys], width=w, color=OI["orange"], label="Shifted projects (weaker signals, more noise)")
    for i, k in enumerate(keys):
        ax.text(i - w / 2, a[k] + 0.6, f"{a[k]:.1f}", ha="center", fontsize=9); ax.text(i + w / 2, b[k] + 0.6, f"{b[k]:.1f}", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=9.5); ax.set_ylabel("Average error predicting the start\nof the next rehearsal (days)")
    ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    save(fig, "f09_forecast.png")


def windowing():
    W = R["windowing"]; fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3))
    items = [("fixed_3", "Planned dates, 3-day buffer", "o", OI["grey"]), ("fixed_14", "Planned dates, 14-day buffer", "s", OI["purple"]),
             ("shift_3", "Shifted by delay so far", "^", OI["orange"]), ("ml", "ML forecast window", "D", OI["blue"])]
    for a, pol, title in [(ax[0], "P2", "Least privilege + time-boxed"), (ax[1], "P3", "All four controls")]:
        for key, lab, mk, col in items:
            s = W[f"{pol}_{key}"]; xb, yb = s["blocked_days"], s["excess_days"]
            a.errorbar(xb[0], yb[0], xerr=[[xb[0] - xb[1]], [xb[2] - xb[0]]], yerr=[[yb[0] - yb[1]], [yb[2] - yb[0]]], fmt=mk, color=col, ms=9, capsize=3, label=lab)
        a.set_title(title, fontsize=10.5, loc="left"); a.set_xlabel("Days of work blocked waiting for access"); a.set_xlim(-0.3, max(W[f'{pol}_fixed_3']['blocked_days'][2] * 1.15, 1))
    ax[0].set_ylabel("Extra exposure-days per project"); ax[0].set_ylim(bottom=0); ax[1].set_ylim(bottom=0)
    ax[0].legend(frameon=False, fontsize=8.8, loc="lower left")
    save(fig, "f10_windowing.png")


def gsa():
    G = R["gsa"]; nm = {"p_app": "Narrow app access", "p_app_creds": "App server DB credentials", "p_admin": "Admin protocol",
                        "p_broad": "Broad any/any rule", "p_shared_cred": "Shared migration account", "p_jit": "Personal JIT account",
                        "p_share_rw": "Writable staging share", "p_push_only": "One-way push", "p_phish_idp": "Phishing to identity",
                        "p_idp_admin": "Identity to admin", "never_removed": "Rules never removed", "removal_median": "Days to remove rules",
                        "vendor_share": "Vendor foothold share"}
    fig, ax = plt.subplots(1, 2, figsize=(12, 5.2), sharey=True)
    order = np.argsort(np.abs(np.array(G["prcc"]["P2"])))
    names = [nm[G["names"][i]] for i in order]
    for a, k, col, t in [(ax[0], "P2", OI["sky"], "Least privilege + time-boxed"), (ax[1], "P3", OI["blue"], "All four controls")]:
        v = np.array(G["prcc"][k])[order]; a.barh(range(len(v)), v, color=[col if x >= 0 else OI["vermillion"] for x in v], height=0.65)
        a.axvline(0, color="#1F2933", lw=1); a.set_xlim(-1, 1); a.set_title(t, fontsize=10.5, loc="left"); a.set_xlabel("Partial rank correlation with exposure")
    ax[0].set_yticks(range(len(names))); ax[0].set_yticklabels(names, fontsize=9)
    save(fig, "f11_gsa.png")


def register():
    c = REG["contributions"][:8]; fig, ax = plt.subplots(1, 2, figsize=(12, 4.3), gridspec_kw=dict(width_ratios=[1.3, 1]))
    y = np.arange(len(c))[::-1]
    ax[0].barh(y, [x["contribution"] for x in c], color=OI["blue"], height=0.6)
    ax[0].set_yticks(y); ax[0].set_yticklabels([x["rule_id"].replace(" (", "\n(") for x in c], fontsize=8.5)
    ax[0].set_xlabel("Exposure-days removed if this one rule is closed")
    cur = np.array(REG["curve"]); ax[1].plot(np.arange(len(cur)), 100 * cur, color=OI["vermillion"], lw=2)
    ax[1].set_xlabel("Days since connectivity build"); ax[1].set_ylabel("Extra daily chance (%)")
    ax[1].set_title(f"Register total: {REG['exposure_days']:.1f} exposure-days", fontsize=10.5, loc="left")
    save(fig, "f12_register.png")


for fn in (calibration, policies, curves, ablation, dwell, forecast, windowing, gsa, register):
    fn()
print("ok")
