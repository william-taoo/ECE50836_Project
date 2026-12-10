"""
Bonus: compare product-ranking methods for handling suspected paid reviews.

Uses the same review window and minimum review count as rank_products.py and
compares seven ways of scoring a product. A better ranking puts fewer products
with documented fake-review campaigns (fake_review_product) near the top.

Usage:
    python compare_rankers.py public_reviews_dataset_cleaned.csv [output_dir]

Outputs (in output_dir, default ./results/comparison):
    method_comparison.csv      every metric for every method
    shrinkage_sensitivity.csv  quarter weight + shrinkage at several strengths
    case_study.csv             one product followed through every method
    rankings_all_methods.csv   score and rank of every product under every method
    fig3_method_comparison.png
    comparison_summary.txt     every number quoted in the report
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Same eligibility rules as teammate 1's script, so results line up.
from rank_products import END_DATE, MINIMUM_REVIEWS, START_DATE

SHRINK_STRENGTH = 10          # m: pseudo-reviews at the overall mean
TOP_K = (10, 50)
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
ACCENT, GREY = "#257de0", "#b3b3b3"

# (key, label, weight for flagged reviews, shrink?, require >= MINIMUM_REVIEWS unflagged)
METHODS = [
    ("average", "Plain average", 1.0, False, False),
    ("half_weight", "Half weight", 0.5, False, False),
    ("quarter_weight", "Quarter weight", 0.25, False, False),
    ("shrunk_average", "Shrinkage only", 1.0, True, False),
    ("quarter_shrunk", "Quarter weight + shrinkage", 0.25, True, False),
    ("drop_shrunk", "Drop flagged + shrinkage", 0.0, True, False),
    ("drop_min10", f"Drop flagged, keep products with {MINIMUM_REVIEWS}+ left", 0.0, False, True),
]

csv_path = sys.argv[1]
out = sys.argv[2] if len(sys.argv) > 2 else os.path.join("results", "comparison")
os.makedirs(out, exist_ok=True)
lines = []


def say(s=""):
    print(s)
    lines.append(s)


# ---------------------------------------------------------------- load data
cols = ["asin", "review_id", "review_rating", "review_date", "reviewer_classified_fake",
        "fake_review_product", "review_is_removed_by_amazon"]
r = pd.read_csv(csv_path, usecols=cols, low_memory=False)
r["review_date"] = pd.to_datetime(r["review_date"])
r = r[r.review_date.between(START_DATE, END_DATE)]
r = r[r.groupby("asin").asin.transform("size") >= MINIMUM_REVIEWS].copy()
flag = r.reviewer_classified_fake.astype(bool)
global_mean = r.review_rating.mean()

prod = r.groupby("asin").agg(
    review_count=("review_id", "size"),
    unflagged_count=("reviewer_classified_fake", lambda s: int((~s.astype(bool)).sum())),
    flagged_share=("reviewer_classified_fake", "mean"),
    campaign=("fake_review_product", "max"),
    removal_rate=("review_is_removed_by_amazon", "mean"))
prod["campaign"] = prod.campaign.astype(bool)
prod["all_flagged"] = prod.flagged_share.eq(1)

say(f"Eligible: {len(r):,} reviews across {len(prod):,} products "
    f"({START_DATE} to {END_DATE}, >= {MINIMUM_REVIEWS} reviews)")
say(f"Campaign products: {prod.campaign.sum():,} ({prod.campaign.mean():.1%})")
say(f"Products whose reviews are all flagged: {prod.all_flagged.sum():,} "
    f"(all of them campaign products: {prod[prod.all_flagged].campaign.all()})")
say(f"Products with no flagged reviews: {(prod.flagged_share == 0).sum():,}")
say(f"Overall mean rating (shrinkage target): {global_mean:.3f}; shrinkage strength m = {SHRINK_STRENGTH}")
say()


# -------------------------------------------------------------- the methods
def score(weight, shrink, min_unflagged, m=SHRINK_STRENGTH):
    """Weighted average of stars; optionally shrunk toward the overall mean."""
    w = np.where(flag, weight, 1.0)
    g = pd.DataFrame({"w": w, "wr": w * r.review_rating, "asin": r.asin}).groupby("asin").sum()
    if shrink:
        s = (g.wr + m * global_mean) / (g.w + m)
    else:
        s = g.wr / g.w.replace(0, np.nan)
    if min_unflagged:
        s = s[prod.unflagged_count.reindex(s.index) >= MINIMUM_REVIEWS]
    return s.dropna()


def rank(s):
    """Same tie-break as rank_products.py: score, then review count, then ASIN."""
    d = pd.DataFrame({"score": s, "review_count": prod.review_count.reindex(s.index)})
    d = d.rename_axis("asin").reset_index()
    d = d.sort_values(["score", "review_count", "asin"], ascending=[False, False, True])
    d["rank"] = np.arange(1, len(d) + 1)
    return d.set_index("asin")


def auc_campaign(s):
    """Chance a random campaign product scores above a random non-campaign one.
    0.5 = no separation; lower = campaign products pushed down."""
    c = prod.campaign.reindex(s.index)
    rk = s.rank()
    n1, n0 = c.sum(), (~c).sum()
    return (rk[c].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


ranked = {key: rank(score(w, sh, mn)) for key, _, w, sh, mn in METHODS}
base_top = {k: set(ranked["average"].index[:k]) for k in TOP_K}

rows = []
for key, label, w, sh, mn in METHODS:
    d = ranked[key]
    row = {"method": key, "label": label, "flagged_weight": w, "shrinkage": sh,
           "products_ranked": len(d), "campaign_auc": auc_campaign(d.score)}
    for k in TOP_K:
        top = d.index[:k]
        row[f"top{k}_campaign_share"] = prod.campaign[top].mean()
        row[f"top{k}_removal_rate"] = prod.removal_rate[top].mean()
        row[f"top{k}_flagged_share"] = prod.flagged_share[top].mean()
        row[f"top{k}_all_flagged"] = int(prod.all_flagged[top].sum())
        row[f"top{k}_overlap_with_average"] = len(base_top[k] & set(top))
    rows.append(row)
comp = pd.DataFrame(rows)
comp.to_csv(f"{out}/method_comparison.csv", index=False)

say("=== Method comparison (lower campaign share / removal rate / AUC = better) ===")
say(f"{'Method':44s} {'Top10 camp':>10s} {'Top50 camp':>10s} {'Top10 rem':>9s} "
    f"{'Top50 rem':>9s} {'AUC':>5s} {'Ranked':>6s}")
for _, x in comp.iterrows():
    say(f"{x.label:44s} {x.top10_campaign_share:>10.0%} {x.top50_campaign_share:>10.0%} "
        f"{x.top10_removal_rate:>9.1%} {x.top50_removal_rate:>9.1%} "
        f"{x.campaign_auc:>5.2f} {x.products_ranked:>6,}")
say(f"(A random ranking would give about {prod.campaign.mean():.0%} campaign products in any top list.)")
say()

# ------------------------------------------------- shrinkage strength check
sens = []
for m in (0, 5, 10, 25, 50, 100):
    s = score(0.25, m > 0, False, m=m) if m > 0 else score(0.25, False, False)
    d = rank(s)
    sens.append({"m": m, "top10_campaign_share": prod.campaign[d.index[:10]].mean(),
                 "top50_campaign_share": prod.campaign[d.index[:50]].mean(),
                 "campaign_auc": auc_campaign(d.score)})
sens = pd.DataFrame(sens)
sens.to_csv(f"{out}/shrinkage_sensitivity.csv", index=False)
say("=== Quarter weight + shrinkage, varying strength m ===")
for _, x in sens.iterrows():
    say(f"  m = {int(x.m):>3d}: top 10 campaign {x.top10_campaign_share:.0%}, "
        f"top 50 campaign {x.top50_campaign_share:.0%}, AUC {x.campaign_auc:.2f}")
say()

# --------------------------------------------------------------- case study
case = ranked["average"].index[0]
cs = []
for key, label, *_ in METHODS:
    d = ranked[key]
    cs.append({"method": label,
               "score": round(d.score.get(case, np.nan), 3),
               "rank": int(d["rank"][case]) if case in d.index else None,
               "products_ranked": len(d)})
cs = pd.DataFrame(cs)
cs.to_csv(f"{out}/case_study.csv", index=False)
p = prod.loc[case]
say(f"=== Case study: {case} (rank 1 under the plain average) ===")
say(f"  {int(p.review_count)} reviews, {p.flagged_share:.0%} from flagged reviewers, "
    f"campaign product: {p.campaign}, Amazon removal rate {p.removal_rate:.0%}")
for _, x in cs.iterrows():
    where = "not ranked (too few unflagged reviews)" if pd.isna(x["rank"]) else \
        f"rank {int(x['rank']):,} of {x.products_ranked:,} (score {x.score:.2f})"
    say(f"  {x.method:44s} {where}")
new_top = ranked["drop_shrunk"].index[0]
say(f"  New #1 under 'Drop flagged + shrinkage': {new_top} "
    f"(plain-average rank {int(ranked['average']['rank'][new_top]):,}, "
    f"{int(prod.review_count[new_top])} reviews, {prod.flagged_share[new_top]:.0%} flagged, "
    f"campaign product: {bool(prod.campaign[new_top])})")
say()

# ------------------------------------------------- all rankings in one file
allr = prod[["review_count", "flagged_share", "campaign", "removal_rate"]].copy()
for key, *_ in METHODS:
    allr[f"{key}_score"] = ranked[key].score
    allr[f"{key}_rank"] = ranked[key]["rank"]
allr.sort_values("average_rank").to_csv(f"{out}/rankings_all_methods.csv")

# ------------------------------------------------------------------- figure
# Dot plot: campaign-product share in the top 10 and top 50, per method.
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                     "axes.edgecolor": GRID, "xtick.color": TEXT2, "ytick.color": TEXT})
fig, ax = plt.subplots(figsize=(7.5, 4.2))
y = np.arange(len(comp))[::-1]
for yi, (_, x) in zip(y, comp.iterrows()):
    a, b = x.top10_campaign_share * 100, x.top50_campaign_share * 100
    ax.plot([min(a, b), max(a, b)], [yi, yi], color=GRID, linewidth=3, zorder=1)
    ax.scatter(b, yi, s=55, color=GREY, zorder=2, edgecolor="white", linewidth=1.5)
    ax.scatter(a, yi, s=55, color=ACCENT, zorder=3, edgecolor="white", linewidth=1.5)
base = prod.campaign.mean() * 100
ax.axvline(base, color=TEXT2, linewidth=1, linestyle=(0, (3, 3)), zorder=0)
ax.text(base + 1, y[0] + 0.65, f"{base:.0f}% of all products are campaign products", color=TEXT2, fontsize=8, va="center")
ax.set_yticks(y, comp.label)
ax.set_xlim(0, 105)
ax.set_ylim(-1.0, len(comp) - 0.1)
ax.set_xlabel("Campaign products in the top list (%)", color=TEXT2)
ax.xaxis.grid(True, color=GRID)
ax.set_axisbelow(True)
for s in ["top", "right", "left"]:
    ax.spines[s].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.scatter([], [], s=55, color=ACCENT, label="Top 10")
ax.scatter([], [], s=55, color=GREY, label="Top 50")
ax.legend(frameon=False, loc="lower right", ncol=2, handletextpad=0.2, columnspacing=1)
fig.suptitle("Only methods that strip flagged reviews' weight clear campaign products from the top",
             x=0.01, ha="left", color=TEXT, fontsize=11)
fig.tight_layout()
fig.savefig(f"{out}/fig3_method_comparison.png", dpi=200)
plt.close(fig)

with open(f"{out}/comparison_summary.txt", "w") as f:
    f.write("\n".join(lines) + "\n")
print(f"\nWrote comparison tables, figure and summary to {out}/")
