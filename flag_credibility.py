"""
Teammate 2: How credible is the reviewer flag (reviewer_classified_fake)?

Uses Amazon's own removals as an independent second signal: if the flag picks
out fake reviewers, their reviews should be removed by Amazon more often.

Usage:
    python flag_credibility.py public_reviews_dataset_cleaned.csv [output_dir]

Outputs (in output_dir, default ./results):
    table1_main_5star.csv         flagged vs not flagged, five-star reviews
    table1b_three_groups.csv      flagged / classified honest / never classified
    table2_by_rating.csv          removal rate for every star rating x group
    table3_within_product.csv     per-product comparison (controls for product)
    table4_label_agreement.csv    flag vs the authors' hand labels (reviewer level)
    table5_teammate1_window.csv   Table 1 restricted to teammate 1's window
    fig1_removal_by_rating.png
    fig2_monthly_removal.png
    summary.txt                   every number quoted in the report section
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.contingency_tables import StratifiedTable
from statsmodels.stats.proportion import proportion_confint

CUTOFF = pd.Timestamp("2020-06-15")          # removal status unreliable after this
T1_START = pd.Timestamp("2019-01-01")        # teammate 1's ranking window start
GROUPS = ["Flagged", "Classified honest", "Never classified"]
COLORS = {"Flagged": "#f47230", "Classified honest": "#257de0", "Never classified": "#00b894"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

csv_path = sys.argv[1]
out = sys.argv[2] if len(sys.argv) > 2 else "results"
os.makedirs(out, exist_ok=True)
lines = []


def say(s=""):
    print(s)
    lines.append(s)


# ---------------------------------------------------------------- load & prep
cols = ["asin", "reviewer_id", "review_rating", "review_date",
        "fake_review_product", "reviewer_classified_fake",
        "reviewer_classified_honest", "reviewer_labeled_fake",
        "reviewer_labeled_honest", "review_is_removed_by_amazon"]
df = pd.read_csv(csv_path, usecols=cols, low_memory=False)
df["review_date"] = pd.to_datetime(df["review_date"])
df["group"] = np.select(
    [df.reviewer_classified_fake, df.reviewer_classified_honest],
    ["Flagged", "Classified honest"], default="Never classified")

say(f"Rows in file: {len(df):,}")
say(f"Rows with removal status known: {df.review_is_removed_by_amazon.notna().sum():,}")
known = df[(df.review_date <= CUTOFF) & df.review_is_removed_by_amazon.notna()].copy()
known["removed"] = known.review_is_removed_by_amazon.astype(int)
say(f"Rows used (reviewed on or before {CUTOFF.date()}, status known): {len(known):,}")
say()


def rate_table(d, by):
    t = d.groupby(by).removed.agg(reviews="size", removed="sum").reset_index()
    t["removal_rate"] = t.removed / t.reviews
    lo, hi = proportion_confint(t.removed, t.reviews, method="wilson")
    t["ci95_low"], t["ci95_high"] = lo, hi
    return t


def two_by_two(d, label):
    """Flagged vs not flagged: chi-square, risk ratio, risk difference."""
    a = d[d.reviewer_classified_fake].removed
    b = d[~d.reviewer_classified_fake].removed
    table = [[a.sum(), len(a) - a.sum()], [b.sum(), len(b) - b.sum()]]
    chi2, p, _, _ = stats.chi2_contingency(table)
    p1, p2 = a.mean(), b.mean()
    rr = p1 / p2
    se = np.sqrt(1 / a.sum() - 1 / len(a) + 1 / b.sum() - 1 / len(b))
    rr_lo, rr_hi = np.exp(np.log(rr) + np.array([-1.96, 1.96]) * se)
    diff = p1 - p2
    se_d = np.sqrt(p1 * (1 - p1) / len(a) + p2 * (1 - p2) / len(b))
    say(f"[{label}]")
    say(f"  Flagged:     {a.sum():,} of {len(a):,} removed ({p1:.1%})")
    say(f"  Not flagged: {b.sum():,} of {len(b):,} removed ({p2:.1%})")
    say(f"  Difference: {diff:.1%} points (95% CI {diff-1.96*se_d:.1%} to {diff+1.96*se_d:.1%})")
    say(f"  Risk ratio: {rr:.2f} (95% CI {rr_lo:.2f} to {rr_hi:.2f})")
    say(f"  Chi-square = {chi2:,.0f}, p = {p:.1e}")
    say()
    return pd.DataFrame({
        "group": ["Flagged", "Not flagged"],
        "reviews": [len(a), len(b)],
        "removed": [a.sum(), b.sum()],
        "removal_rate": [p1, p2],
        "risk_ratio": [rr, np.nan], "rr_ci_low": [rr_lo, np.nan], "rr_ci_high": [rr_hi, np.nan],
        "chi2": [chi2, np.nan], "p_value": [p, np.nan]})


# ------------------------------------------------ 1. main five-star comparison
say("=== 1. Five-star reviews: flagged vs not flagged ===")
five = known[known.review_rating == 5]
two_by_two(five, "All dates up to cutoff").to_csv(f"{out}/table1_main_5star.csv", index=False)

say("=== 1b. Who the 'not flagged' five-star reviewers are ===")
n_never5 = int((df[df.review_rating == 5].group == "Never classified").sum())
say(f"  Five-star reviews from never-classified reviewers in the whole file: {n_never5:,}")
say("  So among five-star reviews, 'not flagged' = 'classified honest'.")
t1b = rate_table(five, "group")
for _, r in t1b.iterrows():
    say(f"  {r.group:18s} {int(r.removed):>6,} of {int(r.reviews):>6,} removed "
        f"({r.removal_rate:.1%}, 95% CI {r.ci95_low:.1%}-{r.ci95_high:.1%})")
say()
t1b.to_csv(f"{out}/table1b_three_groups.csv", index=False)

# --------------------------------------------------------- 2. by star rating
say("=== 2. Removal rate by star rating and group ===")
t2 = rate_table(known, ["review_rating", "group"])
t2.to_csv(f"{out}/table2_by_rating.csv", index=False)
piv = t2.pivot(index="review_rating", columns="group", values="removal_rate")[GROUPS]
say(piv.map(lambda x: "  n/a" if pd.isna(x) else f"{x:.1%}").to_string())
say("  (Never-classified reviewers have no five-star reviews in this file.)")
say()

# ---------------------------------------- 3. within-product (control product)
say("=== 3. Within the same product (five-star reviews) ===")
MIN_EACH = 5
g = five.groupby(["asin", "reviewer_classified_fake"]).removed.agg(["size", "sum"]).unstack()
g = g.dropna()
g = g[(g[("size", True)] >= MIN_EACH) & (g[("size", False)] >= MIN_EACH)]
per = pd.DataFrame({
    "asin": g.index,
    "flagged_reviews": g[("size", True)].values.astype(int),
    "flagged_removed": g[("sum", True)].values.astype(int),
    "unflagged_reviews": g[("size", False)].values.astype(int),
    "unflagged_removed": g[("sum", False)].values.astype(int)})
per["flagged_rate"] = per.flagged_removed / per.flagged_reviews
per["unflagged_rate"] = per.unflagged_removed / per.unflagged_reviews
per["difference"] = per.flagged_rate - per.unflagged_rate
per.to_csv(f"{out}/table3_within_product.csv", index=False)
higher, lower = (per.difference > 0).sum(), (per.difference < 0).sum()
sign_p = stats.binomtest(higher, higher + lower).pvalue
tables = [np.array([[r.flagged_removed, r.flagged_reviews - r.flagged_removed],
                    [r.unflagged_removed, r.unflagged_reviews - r.unflagged_removed]])
          for r in per.itertuples()]
st = StratifiedTable(tables)
cmh = st.test_null_odds(correction=True)
or_lo, or_hi = st.oddsratio_pooled_confint()
say(f"  Products with >= {MIN_EACH} five-star reviews in both groups: {len(per):,}")
say(f"  Flagged removed more often in {higher:,}, less often in {lower:,}, "
    f"tied in {len(per)-higher-lower:,} (sign test p = {sign_p:.1e})")
say(f"  Median within-product difference: {per.difference.median():.1%} points")
say(f"  Mantel-Haenszel pooled odds ratio: {st.oddsratio_pooled:.2f} "
    f"(95% CI {or_lo:.2f}-{or_hi:.2f}), CMH p = {cmh.pvalue:.1e}")
say()

# --------------------------------------------- 4. agreement with hand labels
say("=== 4. Flag vs the authors' hand labels (one row per reviewer) ===")
rv = df.groupby("reviewer_id").agg(
    flagged=("reviewer_classified_fake", "max"),
    lab_fake=("reviewer_labeled_fake", "max"),
    lab_honest=("reviewer_labeled_honest", "max"))
lab = rv[(rv.lab_fake == 1) | (rv.lab_honest == 1)]
tp = int(((lab.lab_fake == 1) & lab.flagged).sum())
fn = int(((lab.lab_fake == 1) & ~lab.flagged).sum())
fp = int(((lab.lab_honest == 1) & lab.flagged).sum())
tn = int(((lab.lab_honest == 1) & ~lab.flagged).sum())
prec, rec = tp / (tp + fp), tp / (tp + fn)
acc = (tp + tn) / len(lab)
f1 = 2 * prec * rec / (prec + rec)
say(f"  Hand-labeled reviewers: {len(lab):,} ({tp+fn:,} fake, {fp+tn:,} honest)")
say(f"  Confusion: TP={tp:,}  FN={fn:,}  FP={fp:,}  TN={tn:,}")
say(f"  Precision {prec:.3f}  Recall {rec:.3f}  F1 {f1:.3f}  Accuracy {acc:.3f}")
say("  Note: the flag may have been built from these same labels, so this is")
say("  an in-sample agreement check, not an independent test.")
say()
pd.DataFrame([{"labeled_reviewers": len(lab), "TP": tp, "FN": fn, "FP": fp, "TN": tn,
               "precision": prec, "recall": rec, "f1": f1, "accuracy": acc}]
             ).to_csv(f"{out}/table4_label_agreement.csv", index=False)

# --------------------------------- 5. same test in teammate 1's ranking window
say(f"=== 5. Same test, teammate 1's window ({T1_START.date()} to {CUTOFF.date()}) ===")
win = five[five.review_date >= T1_START]
two_by_two(win, "Teammate 1 window").to_csv(f"{out}/table5_teammate1_window.csv", index=False)

# ------------------------------------------------------------------ figures
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                     "axes.edgecolor": GRID, "axes.labelcolor": TEXT2,
                     "xtick.color": TEXT2, "ytick.color": TEXT2})

# Figure 1: grouped bars, removal rate by star rating
fig, ax = plt.subplots(figsize=(7.5, 4))
x = np.arange(1, 6)
w = 0.26
for i, grp in enumerate(GROUPS):
    sub = t2[t2.group == grp].set_index("review_rating").reindex(x)
    yerr = [sub.removal_rate - sub.ci95_low, sub.ci95_high - sub.removal_rate]
    ax.bar(x + (i - 1) * w, sub.removal_rate * 100, w - 0.03, color=COLORS[grp],
           label=grp, yerr=np.array(yerr) * 100, ecolor=TEXT2, capsize=2, linewidth=0)
f5 = t2[(t2.group == "Flagged") & (t2.review_rating == 5)].removal_rate.iloc[0]
ax.annotate(f"{f5:.1%}", (5 - w, f5 * 100), xytext=(0, 6), textcoords="offset points",
            ha="center", color=TEXT, fontsize=9)
ax.set_xticks(x, [f"{i}★" for i in x])
ax.set_ylabel("Reviews removed by Amazon (%)")
ax.set_title("Reviews from flagged reviewers are removed far more often, at every rating",
             loc="left", color=TEXT, fontsize=11)
ax.yaxis.grid(True, color=GRID)
ax.set_axisbelow(True)
for s in ["top", "right", "left"]:
    ax.spines[s].set_visible(False)
ax.legend(frameon=False, loc="upper left")
fig.text(0.01, 0.01, f"Reviews dated on or before {CUTOFF.date()} with known removal status. "
         "Error bars: 95% Wilson CI.\nNever-classified reviewers have no 5★ reviews in the data.",
         color=TEXT2, fontsize=7.5)
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig(f"{out}/fig1_removal_by_rating.png", dpi=200)
plt.close(fig)

# Figure 2: monthly removal rate of five-star reviews
m = five[five.review_date >= T1_START].copy()
m["month"] = m.review_date.dt.to_period("M").dt.to_timestamp()
mm = m.groupby(["month", "reviewer_classified_fake"]).removed.mean().unstack() * 100
fig, ax = plt.subplots(figsize=(7.5, 3.6))
for flag, name in [(True, "Flagged"), (False, "Not flagged\n(classified honest)")]:
    color = COLORS["Flagged"] if flag else COLORS["Classified honest"]
    ax.plot(mm.index, mm[flag], color=color, linewidth=2, marker="o", markersize=4, label=name)
    ax.annotate(name,(mm.index[-1], mm[flag].iloc[-1]), xytext=(6, 0),
                textcoords="offset points", va="center", color=TEXT, fontsize=9)
ax.set_ylabel("Five-star reviews removed (%)")
ax.set_title("Flagged five-star reviews are removed more often in every month after Jan 2019",
             loc="left", color=TEXT, fontsize=11)
ax.yaxis.grid(True, color=GRID)
ax.set_axisbelow(True)
for s in ["top", "right", "left"]:
    ax.spines[s].set_visible(False)
ax.set_xlim(right=mm.index[-1] + pd.Timedelta(days=55))
ax.xaxis.set_major_locator(matplotlib.dates.MonthLocator(bymonth=[1, 4, 7, 10]))
ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b %Y"))
fig.text(0.01, 0.01, "Early 2019 months have fewer than 100 reviews per group, so they are noisy.",
         color=TEXT2, fontsize=7.5)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(f"{out}/fig2_monthly_removal.png", dpi=200)
plt.close(fig)

with open(f"{out}/summary.txt", "w") as f:
    f.write("\n".join(lines) + "\n")
print(f"\nWrote tables, figures and summary.txt to {out}/")