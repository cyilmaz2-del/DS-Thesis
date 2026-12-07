"""Write every LaTeX table of the thesis directly from the result files (no number is typed by hand).

Output: latex/tables/*.tex
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from run_cv import GRIDS, ML_MODELS
from run_test import best_set, label, main_keys, selected

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "tables"
OUT = ROOT / "latex" / "tables"
OUT.mkdir(parents=True, exist_ok=True)

NAME = {"Naive": "Naive (last 22 days)", "HAR": "HAR", "GARCH": "GJR-GARCH", "HARL": "HAR-L",
        "Lasso": "Lasso", "RF": "Random forest", "LightGBM": "LightGBM"}
BASE = ["Naive", "HAR", "GARCH", "HARL"]  # the four benchmarks
RANK = {m: i for i, m in enumerate(BASE + ML_MODELS)}
REGS = ["Europe", "Japan", "Asia Pacific ex Japan", "Developed ex US", "North America"]
SHORT = {"US": "US", "Europe": "Europe", "Japan": "Japan", "Asia Pacific ex Japan": "APxJ",
         "Developed ex US": "Dev.\\ ex US", "North America": "N.\\ America"}
cvb = pd.read_csv(ROOT / "results" / "cv_best.csv")


# ----------------------------------------------------------------------------- helpers
def write(name, body):
    (OUT / f"{name}.tex").write_text(body + "\n")


def f(x, d=3):
    """Number with d decimals, '--' for missing."""
    return "--" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}f}"


def pfmt(p):
    """p-value: three decimals, '<0.001' below that."""
    return "--" if not np.isfinite(p) else ("$<$0.001" if p < 0.001 else f"{p:.3f}")


def star(p):
    """Significance stars: * p < 0.05, ** p < 0.01."""
    return "" if not np.isfinite(p) else ("$^{**}$" if p < 0.01 else ("$^{*}$" if p < 0.05 else ""))


def cv(m, s):
    """Validation row of the selected configuration of model m on feature set s."""
    r = cvb[(cvb.model == m) & (cvb.set == s)]
    return r.iloc[0] if len(r) else None


def table(cols, header, rows, extra_header=None):
    lines = [r"\begin{tabular}{" + cols + "}", r"\toprule"] + ([extra_header] if extra_header else []) + [header, r"\midrule"]
    return "\n".join(lines + rows + [r"\bottomrule", r"\end{tabular}"])


# ----------------------------------------------------------------------------- Table: descriptives
d = pd.read_csv(TAB / "eda_descriptives.csv", index_col=0)
rows = [f"{k} & {r['Mean (% p.a.)']:.2f} & {r['Vol (% p.a.)']:.2f} & {r['Skew (daily)']:.2f} & {r['Kurtosis (daily)']:.2f} & "
        f"{r['Skew RV22']:.2f} & {r['Skew log RV22']:.2f} & {r['AC(1 month) log RV22']:.2f} \\\\" for k, r in d.iterrows()]
write("tab_descriptives", table("lrrrrrrr", r"Factor & (\% p.a.) & (\% p.a.) & (daily) & (daily) & RV & log RV & log RV \\", rows,
      r" & Mean & Vol. & Skew & Exc.\ kurt. & \multicolumn{2}{c}{Skew of target} & AC(1m) \\ \cmidrule(lr){6-7}"))

# ----------------------------------------------------------------------------- Table: validation
best_q = min(cv(m, s).qlike for m in ML_MODELS for s in "ABC")
rows = []
for m in BASE:
    r = cv(m, "C")
    rows.append(f"{NAME[m]} & \\multicolumn{{3}}{{c}}{{{f(r.qlike)} ({f(r.qlike_sd_blocks)})}} & \\multicolumn{{3}}{{c}}{{{r['qlike_gain_vs_HAR_%']:.1f}}} & "
                f"\\multicolumn{{2}}{{c}}{{{f(r.qlike_9809)}}} \\\\")
rows.append(r"\midrule")
for m in ML_MODELS:
    q, g = [], []
    for s in "ABC":
        r = cv(m, s)
        cell = f"{f(r.qlike)} ({f(r.qlike_sd_blocks)})"
        q.append(f"\\textbf{{{cell}}}" if np.isclose(r.qlike, best_q) else cell)
        g.append(f"{r['qlike_gain_vs_HAR_%']:.1f}")
    rows.append(f"{NAME[m]} & " + " & ".join(q + g) + f" & {f(cv(m, 'C').qlike_9809)} & {f(cv(m, 'D').qlike_9809)} \\\\")
rows += [r"\midrule", f"Lasso, HAR inputs only (H) & \\multicolumn{{3}}{{c}}{{{f(cv('Lasso', 'H').qlike)} ({f(cv('Lasso', 'H').qlike_sd_blocks)})}} & "
         f"\\multicolumn{{3}}{{c}}{{{cv('Lasso', 'H')['qlike_gain_vs_HAR_%']:.1f}}} & \\multicolumn{{2}}{{c}}{{{f(cv('Lasso', 'H').qlike_9809)}}} \\\\"]
write("tab_validation", table("lrrrrrrrr", r"Model & A & B & C & A & B & C & C & D \\", rows,
      r" & \multicolumn{3}{c}{QLIKE 1990--2009: mean (SD over blocks)} & \multicolumn{3}{c}{Gain vs.\ HAR (\%)} & \multicolumn{2}{c}{QLIKE 1998--2009} \\ "
      r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-9}"))

# ----------------------------------------------------------------------------- Table: validation per block
rows = []
for m in BASE + ML_MODELS:
    s = "C" if m in BASE else best_set(m)
    r = cv(m, s)
    dd = pd.read_parquet(ROOT / "results" / "cv" / f"{m}_{s}_{r.cfg_id}.parquet")
    v = dd.groupby("block").qlike.mean()
    lab = NAME[m] if m in BASE else f"{NAME[m]} ({s})"
    rows.append(f"{lab} & " + " & ".join(f(x) for x in v.values) + f" & {f(dd.qlike.mean())} & {f(dd[dd.block != '1998'].qlike.mean())} \\\\")
write("tab_val_blocks", table("lrrrrrrr", r"Model & 1990--93 & 1994--97 & 1998--01 & 2002--05 & 2006--09 & Mean & excl.\ 1998--01 \\", rows))

# ----------------------------------------------------------------------------- Table: training vs validation vs test
tvt = pd.read_csv(TAB / "train_val_test.csv")
rows = [f"{label(r.model)} & {f(r['train QLIKE'])} & {f(r['val QLIKE'])} & {f(r['test QLIKE'])} & "
        f"{f(r['train MSE'])} & {f(r['val MSE'])} & {f(r['test MSE'])} \\\\" for _, r in tvt.iterrows()]
write("tab_train_test", table("lrrrrrr", r"Model & Training & Validation & Test & Training & Validation & Test \\", rows,
      r" & \multicolumn{3}{c}{QLIKE} & \multicolumn{3}{c}{MSE (log)} \\ \cmidrule(lr){2-4}\cmidrule(lr){5-7}"))

# ----------------------------------------------------------------------------- Table: test comparison
t = pd.read_csv(TAB / "test_comparison.csv", index_col=0)
main_k = main_keys()  # main comparison first, then the Lasso ablations (other feature sets) below a rule
abl = sorted([f"{m}_{s}" for m, s in selected() if f"{m}_{s}" not in main_k], key=lambda k: "HABCD".index(k[-1]))
keys = main_k + abl
rows = []
for k in keys:
    if k == abl[0]:
        rows.append(r"\midrule")
    r = t.loc[k]
    mq, mm = f(r["MCS p (QLIKE)"]), f(r["MCS p (MSE)"])  # '--' for models outside the main comparison
    mq = f"\\textbf{{{mq}}}" if r["MCS p (QLIKE)"] >= 0.10 else mq
    mm = f"\\textbf{{{mm}}}" if r["MCS p (MSE)"] >= 0.10 else mm
    lab = label(k) + (" +VIX" if k.endswith("_D") else "") + (" (HAR inputs)" if k.endswith("_H") else "")
    rows.append(f"{lab} & {f(r.QLIKE)} & {r['QLIKE gain vs HAR (%)']:.1f} & {pfmt(r['p QLIKE'])} & {mq} & "
                f"{r['R2_OOS vs HAR (log, %)']:.1f} & {pfmt(r['p MSE'])} & {mm} & {r['MSE var rel HAR']:.2f} & {pfmt(r['p MSE var'])} \\\\")
write("tab_test", table("lrrrrrrrrr", r"Model & QLIKE & gain (\%) & DM $p$ & MCS $p$ & $R^2_{OOS}$ (\%) & DM $p$ & MCS $p$ & rel.\ HAR & DM $p$ \\", rows,
      r" & \multicolumn{4}{c}{QLIKE} & \multicolumn{3}{c}{MSE of log forecast} & \multicolumn{2}{c}{MSE of variance} \\ "
      r"\cmidrule(lr){2-5}\cmidrule(lr){6-8}\cmidrule(lr){9-10}"))

# ----------------------------------------------------------------------------- Table: GW tests (appendix)
rows = [f"{label(k)}{' +VIX' if k.endswith('_D') else ''}{' (HAR inputs)' if k.endswith('_H') else ''} & {pfmt(t.loc[k, 'GW p QLIKE'])} & {pfmt(t.loc[k, 'GW p MSE'])} & "
        f"{pfmt(t.loc[k, 'GW p MSE var'])} \\\\" for k in keys if k != "HAR_C"]
write("tab_gw", table("lrrr", r"Model & QLIKE & MSE (log) & MSE (variance) \\", rows,
      r" & \multicolumn{3}{c}{Giacomini--White $p$-value against HAR} \\ \cmidrule(lr){2-4}"))

# ----------------------------------------------------------------------------- Table: pairwise ML tests (appendix)
pw = pd.read_csv(TAB / "ml_pairwise.csv")


def pwcell(r, name):
    """Loss difference in % of the second model's loss, 95% block-bootstrap CI, DM p-value."""
    return f"{r[f'diff {name} (%)']:.1f} [{r[f'CI lo {name}']:.1f}, {r[f'CI hi {name}']:.1f}] ({pfmt(r[f'p {name}'])})"


rows = [f"{label(r['model a'])} vs.\\ {label(r['model b'])} & " + " & ".join(pwcell(r, n) for n in ("QLIKE", "MSE", "MSE var")) + r" \\"
        for _, r in pw.iterrows()]
write("tab_ml_pairwise", table("lrrr", r"Comparison & QLIKE & MSE (log) & MSE (variance) \\", rows,
      r" & \multicolumn{3}{c}{Difference in \% of the second model's loss [95\% CI] (DM $p$); negative = first model better} \\ \cmidrule(lr){2-4}"))

# robustness: gains without 2020 (appendix)
ex = pd.read_csv(TAB / "test_excl2020.csv", index_col=0)
rows = [f"{label(k)} & {t.loc[k, 'QLIKE gain vs HAR (%)']:.1f}{star(t.loc[k, 'p QLIKE'])} & {ex.loc[k, 'QLIKE gain vs HAR excl. 2020 (%)']:.1f}{star(ex.loc[k, 'DM p QLIKE excl. 2020'])} & "
        f"{t.loc[k, 'R2_OOS vs HAR (log, %)']:.1f}{star(t.loc[k, 'p MSE'])} & {ex.loc[k, 'MSE gain vs HAR excl. 2020 (%)']:.1f}{star(ex.loc[k, 'DM p MSE excl. 2020'])} \\\\" for k in ex.index if k != "HAR_C"]
write("tab_excl2020", table("lrrrr", r"Model & all years & excl.\ 2020 & all years & excl.\ 2020 \\", rows,
      r" & \multicolumn{2}{c}{QLIKE gain vs.\ HAR (\%)} & \multicolumn{2}{c}{MSE (log) gain vs.\ HAR (\%)} \\ \cmidrule(lr){2-3}\cmidrule(lr){4-5}"))

# ----------------------------------------------------------------------------- Tables: error analysis
reg = pd.read_csv(TAB / "error_by_regime.csv")
sh = pd.read_csv(TAB / "error_by_shock.csv")
models = [m for m in reg.model.unique() if m != "HAR"]
GROUPS = [("regime", "Calm"), ("regime", "Normal"), ("regime", "Turbulent"), ("shock", "No shock"), ("shock", "Shock")]


def cells(m, col):
    """Values of one column for model m in the five groups."""
    return [(reg if g == "regime" else sh).query("model == @m").set_index(g)[col][v] for g, v in GROUPS]


def starred(m, col, pcol):
    """Values of one column for model m in the five groups, with DM significance stars against HAR."""
    return [f"{v:.2f}{star(p)}" for v, p in zip(cells(m, col), cells(m, pcol))]


EXTRA = r" & \multicolumn{3}{c}{Market regime at forecast date} & \multicolumn{2}{c}{Volatility shock} \\ \cmidrule(lr){2-4}\cmidrule(lr){5-6}"
har_r, har_s = reg[reg.model == "HAR"].set_index("regime"), sh[sh.model == "HAR"].set_index("shock")
footer = [r"\midrule",
          "HAR QLIKE (level) & " + " & ".join(f(v) for v in cells("HAR", "QLIKE")) + r" \\",
          r"Share of rows (\%) & " + " & ".join(f"{100 * v:.0f}" for v in [*(har_r.n[["Calm", "Normal", "Turbulent"]] / har_r.n.sum()),
                                                                           *(har_s.n[["No shock", "Shock"]] / har_s.n.sum())]) + r" \\"]
# main table: QLIKE relative to HAR and the variance-forecast ratio
rows = [r"\multicolumn{6}{l}{\emph{QLIKE relative to HAR}} \\"]
rows += [f"\\quad {m} & " + " & ".join(starred(m, "QLIKE rel. HAR", "DM p QLIKE")) + r" \\" for m in models]
rows.append(r"\multicolumn{6}{l}{\emph{Variance forecast / realized variance (geometric mean)}} \\")
rows += [f"\\quad {m} & " + " & ".join(f"{v:.2f}" for v in cells(m, "Var ratio")) + r" \\" for m in ["HAR"] + models]
write("tab_errors", table("lrrrrr", r" & Calm & Normal & Turbulent & No & Yes \\", rows + footer, EXTRA))
# appendix table: log MSE relative to HAR and the bias of the log forecast
rows = [r"\multicolumn{6}{l}{\emph{MSE (log) relative to HAR}} \\"]
rows += [f"\\quad {m} & " + " & ".join(starred(m, "MSE rel. HAR", "DM p MSE")) + r" \\" for m in models]
rows.append(r"\multicolumn{6}{l}{\emph{Bias of the log forecast (before smearing)}} \\")
rows += [f"\\quad {m} & " + " & ".join(f"{v:.2f}" for v in cells(m, "Bias")) + r" \\" for m in ["HAR"] + models]
write("tab_errors_mse", table("lrrrrr", r" & Calm & Normal & Turbulent & No & Yes \\", rows, EXTRA))

# shock decomposition (appendix)
dec = pd.read_csv(TAB / "error_shock_decomposition.csv")
rows = [f"{r.model} & {r['qlike gain from Shock (%)']:.1f} & {r['qlike gain from No shock (%)']:.1f} & {r['qlike total gain (%)']:.1f} & "
        f"{r['mse gain from Shock (%)']:.1f} & {r['mse gain from No shock (%)']:.1f} & {r['mse total gain (%)']:.1f} \\\\" for _, r in dec.iterrows()]
write("tab_shock_dec", table("lrrrrrr", r"Model & Shock & No shock & Total & Shock & No shock & Total \\", rows,
      r" & \multicolumn{3}{c}{QLIKE gain vs.\ HAR (\%)} & \multicolumn{3}{c}{MSE (log) gain vs.\ HAR (\%)} \\ \cmidrule(lr){2-4}\cmidrule(lr){5-7}"))

fac = pd.read_csv(TAB / "error_by_factor.csv")
order = ["MKT", "SMB", "HML", "RMW", "CMA"]
rows = []
for col, pcol, title in (("QLIKE rel. HAR", "DM p QLIKE", "QLIKE relative to HAR"),
                         ("QLIKE rel. HAR excl. 2020", "DM p QLIKE excl. 2020", "QLIKE relative to HAR, excluding 2020"),
                         ("MSE rel. HAR", "DM p MSE", "MSE (log) relative to HAR")):
    rows.append(f"\\multicolumn{{6}}{{l}}{{\\emph{{{title}}}}} \\\\")
    for m in models:
        v = fac[fac.model == m].set_index("factor")
        rows.append(f"\\quad {m} & " + " & ".join(f"{v.loc[o, col]:.2f}{star(v.loc[o, pcol])}" for o in order) + r" \\")
v = fac[fac.model == "HAR"].set_index("factor")
rows += [r"\midrule", "HAR QLIKE (level) & " + " & ".join(f(v.QLIKE[o]) for o in order) + r" \\",
         "HAR bias (log) & " + " & ".join(f"{v.Bias[o]:.2f}" for o in order) + r" \\"]
write("tab_factor", table("lrrrrr", "Model & " + " & ".join(order) + r" \\", rows))

# ----------------------------------------------------------------------------- Table: hyperparameters (appendix)
rows = []
for m in ML_MODELS:
    grid = GRIDS[m][1]
    g = "; ".join(f"\\texttt{{{k.replace('_', chr(92) + '_')}}} $\\in$ \\{{{', '.join(str(v) for v in vals)}\\}}" for k, vals in grid.items())
    sets = "HABCD" if m == "Lasso" else "ABCD"
    sel = [", ".join(str(v) for v in json.loads(cv(m, s).cfg).values()) for s in sets]
    rows.append(f"{NAME[m]} & {g} & " + " / ".join(sel) + (" (H / A / B / C / D)" if m == "Lasso" else "") + r" \\")
write("tab_hyper", table("p{2.1cm}p{5.8cm}p{5.0cm}", r"Model & Grid & Selected (A / B / C / D) \\", rows))

# ----------------------------------------------------------------------------- Table: grouped permutation importance
gp = pd.read_csv(TAB / "group_permutation_importance.csv")
rows = []
for m, g in gp.groupby("model", sort=False):
    v = g.set_index("block")
    rows.append(f"{m} & " + " & ".join(f"{v.loc[k, 'MSE increase (%)']:.1f} ({v.loc[k, 'sd']:.1f})" if k in v.index else "--"
                                       for k in ["Own history", "Cross-factor", "Market variance", "Market state"]) + r" \\")
write("tab_group_importance", table("lrrrr", r"Model & Own history & Cross-factor & Market variance & Market state \\", rows))

# ----------------------------------------------------------------------------- Table: external test
ex = pd.read_csv(TAB / "external_comparison.csv")
mods = [m for m in ex.model.unique() if m != "HAR (local)"]
lab_ex = lambda m: m.replace("RF (", "Random forest (").replace("HAR (US)", "HAR (US coefficients)")  # noqa: E731
rows = []
for loss, col, pcol in (("QLIKE", "QLIKE gain vs local HAR (%)", "DM p QLIKE"), ("MSE (log)", "MSE gain vs local HAR (%)", "DM p MSE")):
    rows.append(f"\\multicolumn{{6}}{{l}}{{\\emph{{{loss} gain vs.\\ local HAR (\\%)}}}} \\\\")
    for m in mods:
        cells = []
        for r in REGS:
            x = ex[(ex.region == r) & (ex.model == m)].iloc[0]
            cells.append(f"{x[col]:.1f}{star(x[pcol])}")
        rows.append(f"\\quad {lab_ex(m)} & " + " & ".join(cells) + r" \\")
rows += [r"\midrule", "Local HAR QLIKE & " + " & ".join(f(ex[(ex.region == r) & (ex.model == 'HAR (local)')].QLIKE.iloc[0]) for r in REGS) + r" \\"]
write("tab_external", table("lrrrrr", "Model & " + " & ".join(SHORT[r] for r in REGS) + r" \\", rows))

# ----------------------------------------------------------------------------- Table: holdout 2025-2026
HO = ROOT / "results" / "holdout"
hall = pd.concat([pd.read_csv(HO / "intl_summary.csv"), pd.read_csv(HO / "us_summary.csv")], ignore_index=True)
hall["model"] = hall.model.replace({"Naive_C": "Naive"})
boot = pd.read_csv(HO / "boot_pvalues.csv").replace({"model": {"Naive_C": "Naive"}})
cols_h = ["US"] + REGS
order_h = ["Naive", "HAR (US)", "GARCH_C", "HARL_C", f"Lasso_{best_set('Lasso')}", "Lasso_D"] + [f"{m}_{best_set(m)}" for m in ("RF", "LightGBM")]
order_h = list(dict.fromkeys(order_h))
lab_h = lambda k: {"Naive": "Naive", "HAR (US)": "HAR (US coefficients)"}.get(k) or label(k) + (" +VIX" if k.endswith("_D") else "")  # noqa: E731
# holdout stars: moving-block bootstrap p-values (block length 44), see holdout.py
rows = []
for loss, title in (("qlike", "QLIKE"), ("mse", "MSE (log)")):
    rows.append(f"\\multicolumn{{7}}{{l}}{{\\emph{{{title} gain vs.\\ HAR (\\%)}}}} \\\\")
    for k in order_h:
        if not (hall.model == k).any():
            continue
        cells = []
        for g in cols_h:
            r = hall[(hall.group == g) & (hall.model == k)]
            bp = boot[(boot.group == g) & (boot.model == k) & (boot.loss == loss)]["boot p"]
            cells.append("--" if r.empty else f"{r.iloc[0][f'gain {loss} (%)']:.1f}{star(bp.iloc[0]) if len(bp) else ''}")
        rows.append(f"\\quad {lab_h(k)} & " + " & ".join(cells) + r" \\")
har = {g: hall[(hall.group == g) & (hall.model == "HAR_C")].iloc[0] for g in cols_h}
rows += [r"\midrule", "HAR QLIKE & " + " & ".join(f(har[g].QLIKE) for g in cols_h) + r" \\",
         "Forecast days & " + " & ".join(f"{int(har[g].n_days)}" for g in cols_h) + r" \\"]
write("tab_holdout", table("lrrrrrr", "Model & " + " & ".join(SHORT[g] for g in cols_h) + r" \\", rows))

# holdout, US: ML models against HAR-L (appendix)
vh = pd.read_csv(HO / "us_vs_harl.csv")
rows = []
for k, g in vh.groupby("model", sort=False):
    v = g.set_index("loss")
    rows.append(f"{label(k)} & " + " & ".join(f"{v.loc[x, 'diff vs HAR-L (%)']:.1f}{star(v.loc[x, 'boot p'])}" for x in ("qlike", "mse", "mse_var")) + r" \\")
write("tab_holdout_harl", table("lrrr", r"Model & QLIKE & MSE (log) & MSE (variance) \\", rows,
      r" & \multicolumn{3}{c}{Loss relative to HAR-L (\%); negative = model better} \\ \cmidrule(lr){2-4}"))

# ----------------------------------------------------------------------------- robustness tables (appendix)
main = [k for k in main_keys() if k not in ("Naive_C", "HAR_C")]
rs = pd.read_csv(TAB / "robustness_shocks.csv")
SPECS = [("22d", 1.5), ("22d", 2.0), ("22d", 3.0), ("252d", 2.0)]
rows = []
for k in main:
    v = rs[rs.model == k].set_index(["base", "threshold"])
    rows.append(f"{label(k)} & " + " & ".join(f"{v.loc[x, 'QLIKE rel HAR (shock)']:.2f}" for x in SPECS) + " & " +
                " & ".join(f"{v.loc[x, 'MSE rel HAR (shock)']:.2f}" for x in SPECS) + r" \\")
shares = rs[rs.model == "HAR_C"].set_index(["base", "threshold"]).share
rows += [r"\midrule", r"Share of shock rows (\%) & " + " & ".join(f"{100 * shares[x]:.0f}" for x in SPECS) + r" & & & & \\"]
hdr = r"Model & $1.5\times$ & $2\times$ & $3\times$ & $2\times$ 252d & $1.5\times$ & $2\times$ & $3\times$ & $2\times$ 252d \\"
write("tab_rob_shocks", table("lrrrrrrrr", hdr, rows,
      r" & \multicolumn{4}{c}{QLIKE on shock days} & \multicolumn{4}{c}{MSE on shock days} \\ \cmidrule(lr){2-5}\cmidrule(lr){6-9}"))

ro = pd.read_csv(TAB / "robustness_regimes_own.csv")
rows = []
for k in main:
    v = ro[ro.model == k].set_index("regime (own variance)")
    rows.append(f"{label(k)} & " + " & ".join(f"{v.loc[x, 'QLIKE rel HAR']:.2f}" for x in ("Calm", "Normal", "Turbulent")) + " & " +
                " & ".join(f"{v.loc[x, 'MSE rel HAR']:.2f}" for x in ("Calm", "Normal", "Turbulent")) + r" \\")
sh_own = ro[ro.model == "HAR_C"].set_index("regime (own variance)").share
rows += [r"\midrule", r"Share of rows (\%) & " + " & ".join(f"{100 * sh_own[x]:.0f}" for x in ("Calm", "Normal", "Turbulent")) + r" & & & \\"]
write("tab_rob_regimes", table("lrrrrrr", r"Model & Calm & Normal & Turb. & Calm & Normal & Turb. \\", rows,
      r" & \multicolumn{3}{c}{QLIKE rel.\ HAR} & \multicolumn{3}{c}{MSE rel.\ HAR} \\ \cmidrule(lr){2-4}\cmidrule(lr){5-7}"))

rv = pd.read_csv(TAB / "robustness_variants.csv")
vname = {"nothin": "trained on every day", "seed1": "random seed 1", "seed2": "random seed 2"}
rows = [f"{label(r.model)} & {vname[r.variant]} & {f(r['QLIKE base'])} & {f(r['QLIKE variant'])} & "
        f"{f(r['MSE base'])} & {f(r['MSE variant'])} & {r['QLIKE gain vs HAR variant (%)']:.1f} & {r['R2 vs HAR variant (%)']:.1f} \\\\"
        for _, r in rv.iterrows()]
write("tab_rob_variants", table("llrrrrrr", r"Model & Variant & main & variant & main & variant & QLIKE gain & $R^2_{OOS}$ \\", rows,
      r" & & \multicolumn{2}{c}{QLIKE} & \multicolumn{2}{c}{MSE (log)} & \multicolumn{2}{c}{variant vs.\ HAR (\%)} \\ "
      r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}"))

print("tables written:", sorted(p.name for p in OUT.glob("*.tex")))
