"""Command-line entry point."""
from pathlib import Path
import warnings
import pandas as pd

from config import DATA_PATH, OUTPUT_DIR, ID_COL, YEAR_COL, MONTH_COL, LATEST_COL, AMEND_COL, FINANCIAL_FEATURES, RANDOM_STATE, K_VALUES, MAX_ALTERNATIVE_SAMPLE
from pipeline import (
    load_stata, build_latest_panel, engineer_monthly_features,
    build_taxpayer_profiles, select_model_features, evaluate_kmeans,
    fit_alternative, profile_clusters, make_education_flags, export_outputs
)

def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    print("Loading authorised VAT panel...")
    df = load_stata(DATA_PATH)
    print("Source shape:", df.shape)

    monthly, no_latest, group_audit = build_latest_panel(
        df, ID_COL, YEAR_COL, MONTH_COL, LATEST_COL
    )
    print("Latest-return taxpayer-month rows:", len(monthly))
    print("Taxpayer-months without a latest return:", len(no_latest))

    monthly = engineer_monthly_features(monthly, ID_COL, AMEND_COL, FINANCIAL_FEATURES)
    profiles = build_taxpayer_profiles(monthly, ID_COL)
    features = select_model_features(profiles)
    if len(features) < 2:
        raise ValueError("Fewer than two usable model features. Review missingness and feature selection.")
    print("Taxpayer profiles:", profiles.shape)
    print("Model features:", features)

    evaluation, models, prep, Xs = evaluate_kmeans(
        profiles, features, K_VALUES, RANDOM_STATE
    )
    print("\nK-Means evaluation:\n", evaluation.to_string(index=False))
    best_k = int(evaluation.sort_values(["silhouette", "davies_bouldin"], ascending=[False, True]).iloc[0]["k"])
    model, labels = models[best_k]
    profiled, cluster_summary, cluster_sizes = profile_clusters(profiles, labels, features)
    profiled = make_education_flags(profiled)

    idx, alt_labels, alt_metrics = fit_alternative(Xs, MAX_ALTERNATIVE_SAMPLE, RANDOM_STATE)
    print("\nAgglomerative sample metrics:", alt_metrics)
    print("Selected K-Means k (diagnostic choice, not an absolute truth):", best_k)

    export_outputs(
        OUTPUT_DIR, monthly, profiles, evaluation, profiled,
        cluster_summary, cluster_sizes, no_latest
    )
    pd.DataFrame({
        "taxpayer_id": profiles[ID_COL].iloc[idx].values,
        "agglomerative_sample_cluster": alt_labels
    }).to_csv(OUTPUT_DIR / "agglomerative_sample_assignments.csv", index=False)
    print("\nWorkflow completed. Review all diagnostics and validate education rules with URA specialists.")
    print("Output directory:", OUTPUT_DIR.resolve())

if __name__ == "__main__":
    main()
