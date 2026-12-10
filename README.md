# Ranking Amazon products with suspected paid reviews

**Research question.** How does downweighting suspected paid reviews change which Amazon products appear in a top-10 list?

**Data mining task.** Rank products for a shopper using review data. The input is a set of dated star ratings and reviewer-level suspicion flags. The output is a ranked list of products. This is a non-personalized recommendation task when the top-10 list is presented as a list of products to consider.

**Supporting question.** Is the reviewer flag credible? We check it against an independent signal: whether Amazon later removed the review.

## Setup

The dataset (`public_reviews_dataset_cleaned.csv`) is not included in this repo. Download it and place it in the project folder.

Dataset Download Link: https://github.com/bretthollenbeck/fake-reviews-data

Unzip the dataset and place it in the project folder.

From the project folder:

```
pip install -r requirements.txt
```

To run all:

On MacOS:
```sh
./run_all.sh
```

On Windows, run it from Git Bash or WSL.

You may need to update permissions to execute the script.

```bash
chmod +x run_all.sh
```

## Running the analysis

### Part 1: Product rankings

```
python rank_products.py public_reviews_dataset_cleaned.csv
```

Ranks products by average rating with suspected paid reviews counted at full, half and quarter weight, and reports how the top-10 and top-50 lists change. Writes `rankings.csv` (change with `--output`).

### Part 2: Flag credibility

```
python flag_credibility.py public_reviews_dataset_cleaned.csv results
```

Compares how often Amazon removed reviews from flagged and unflagged reviewers, using reviews dated on or before June 15, 2020 (removal status after that date is unreliable). Writes to `results/`:

| File | Contents |
| --- | --- |
| `table1_main_5star.csv` | Five-star removal rates, flagged vs. not flagged, with chi-square test and risk ratio |
| `table1b_three_groups.csv` | Five-star removal rates by reviewer group, with 95% confidence intervals |
| `table2_by_rating.csv` | Removal rate for every star rating and reviewer group |
| `table3_within_product.csv` | Per-product comparison (controls for which products were targeted) |
| `table4_label_agreement.csv` | Flag vs. the dataset authors' hand labels |
| `table5_teammate1_window.csv` | Main comparison restricted to Jan 1, 2019 – Jun 15, 2020 |
| `fig1_removal_by_rating.png` | Removal rate by star rating and group |
| `fig2_monthly_removal.png` | Monthly five-star removal rate |
| `summary.txt` | Every number quoted in the report |

### Part 3: Comparing ranking methods (bonus)

```
python compare_rankers.py public_reviews_dataset_cleaned.csv
```

Uses the same review window and minimum review count as `rank_products.py` (it imports them) and compares seven ways to score a product: plain average, half weight, quarter weight, shrinkage toward the overall mean, quarter weight with shrinkage, dropping flagged reviews with shrinkage, and dropping flagged reviews while keeping only products with 10+ reviews left. A better ranking puts fewer products with documented fake-review campaigns near the top. Writes to `results/comparison/`:

| File | Contents |
| --- | --- |
| `method_comparison.csv` | Campaign-product share, Amazon removal rate and flagged share in the top 10 and top 50, plus campaign AUC, for every method |
| `shrinkage_sensitivity.csv` | Quarter weight with shrinkage at strengths m = 0 to 100 |
| `case_study.csv` | The plain average's #1 product followed through every method |
| `rankings_all_methods.csv` | Score and rank of every product under every method |
| `fig3_method_comparison.png` | Campaign products in the top 10 and top 50, by method |
| `comparison_summary.txt` | Every number quoted in the report |