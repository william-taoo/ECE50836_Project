"""Compare Amazon product rankings with and without reviewer downweighting."""

import argparse
from pathlib import Path

import pandas as pd


REVIEW_COLUMNS = (
    "asin",
    "review_id",
    "review_rating",
    "review_date",
    "reviewer_classified_fake",
)
START_DATE = "2019-01-01"
END_DATE = "2020-06-15"
MINIMUM_REVIEWS = 10
REVIEW_WEIGHTS = {"baseline": 1.0, "half_weight": 0.5, "quarter_weight": 0.25}
TOP_LIST_SIZES = (10, 50)


def load_reviews(path: Path) -> pd.DataFrame:
    reviews = pd.read_csv(path, usecols=REVIEW_COLUMNS, dtype="string")
    if reviews[["asin", "review_id"]].isna().any().any():
        raise ValueError("Every review must have an ASIN and a review ID.")
    if reviews["review_id"].duplicated().any():
        raise ValueError("Duplicate review IDs would count some ratings more than once.")

    reviews["review_rating"] = pd.to_numeric(reviews["review_rating"], errors="coerce")
    if not reviews["review_rating"].isin([1, 2, 3, 4, 5]).all():
        raise ValueError("Every review must have a whole-number rating from 1 to 5.")

    reviews["review_date"] = pd.to_datetime(reviews["review_date"], format="%Y-%m-%d")
    if reviews["review_date"].isna().any():
        raise ValueError("Every review must have a date.")

    reviewer_flags = reviews["reviewer_classified_fake"]
    if not reviewer_flags.isin(["True", "False"]).all():
        raise ValueError("Expected True or False in reviewer_classified_fake.")
    reviews["reviewer_classified_fake"] = reviewer_flags.eq("True")
    return reviews


def select_eligible_reviews(reviews: pd.DataFrame) -> pd.DataFrame:
    in_window = reviews.loc[reviews["review_date"].between(START_DATE, END_DATE)]
    review_counts = in_window.groupby("asin")["review_id"].transform("size")
    return in_window.loc[review_counts.ge(MINIMUM_REVIEWS)]


def rank_products(reviews: pd.DataFrame) -> pd.DataFrame:
    by_product = reviews.groupby("asin")
    products = pd.DataFrame({
        "review_count": by_product.size(),
        "flagged_review_share": by_product["reviewer_classified_fake"].mean(),
    })

    for method, flagged_weight in REVIEW_WEIGHTS.items():
        weights = pd.Series(1.0, index=reviews.index)
        weights.loc[reviews["reviewer_classified_fake"]] = flagged_weight
        weighted_stars = reviews["review_rating"] * weights

        score_column = f"{method}_score"
        products[score_column] = (
            weighted_stars.groupby(reviews["asin"]).sum()
            / weights.groupby(reviews["asin"]).sum()
        )

        # For tied scores, prefer more reviews, then sort by ASIN.
        ordered = products.sort_values(
            [score_column, "review_count", "asin"], ascending=[False, False, True]
        )
        products[f"{method}_rank"] = pd.Series(range(1, len(ordered) + 1), index=ordered.index)

    return products.sort_values("baseline_rank").reset_index()


def summarize_rank_changes(products: pd.DataFrame) -> None:
    for method in ("half_weight", "quarter_weight"):
        rank_column = f"{method}_rank"
        rank_change = (products[rank_column] - products["baseline_rank"]).abs()
        print(f"\n{method.replace('_', ' ').title()}")
        print(f"  Median absolute rank change: {rank_change.median():g} places")

        for requested_size in TOP_LIST_SIZES:
            size = min(requested_size, len(products))
            baseline_top = products["baseline_rank"].le(size)
            weighted_top = products[rank_column].le(size)
            overlap = (baseline_top & weighted_top).sum()
            reordered = (baseline_top & weighted_top & rank_change.ne(0)).sum()
            print(f"  Top {size}: {overlap}/{size} retained, {reordered} of those changed position")

            left = products.loc[baseline_top & ~weighted_top, "asin"]
            entered = products.loc[weighted_top & ~baseline_top].sort_values(rank_column)["asin"]
            print(f"    Left: {', '.join(left) or 'none'}")
            print(f"    Entered: {', '.join(entered) or 'none'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input", nargs="?", type=Path, default=Path("public_reviews_dataset_cleaned.csv"),
        help="Amazon review CSV (default: public_reviews_dataset_cleaned.csv)",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("rankings.csv"),
        help="product rankings CSV (default: rankings.csv)",
    )
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("Choose an output path different from the source CSV.")

    reviews = load_reviews(args.input)
    eligible = select_eligible_reviews(reviews)
    if eligible.empty:
        parser.error("No products meet the date and minimum review count requirements.")

    print(f"Loaded {len(reviews):,} reviews across {reviews['asin'].nunique():,} products.")
    print(f"Eligible: {len(eligible):,} reviews across {eligible['asin'].nunique():,} products.")
    products = rank_products(eligible)
    summarize_rank_changes(products)
    products.to_csv(args.output, index=False)
    print(f"\nWrote {len(products):,} product rankings to {args.output}.")


if __name__ == "__main__":
    main()
