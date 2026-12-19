"""Reusable preprocessing, feature engineering, clustering and export functions."""
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score


def validate_columns(df, required):
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"Required columns missing: {missing}")


def load_stata(path):
    """Load the authorised Stata file. Keep this operation inside the Research Lab."""
    return pd.read_stata(path, convert_categoricals=False)


def make_period(df, year_col, month_col):
    """Create a sortable month period from year and month fields."""
    out = df.copy()
    year = pd.to_numeric(out[year_col], errors="coerce")
    month = pd.to_numeric(out[month_col], errors="coerce")
    # Handle month names if the source stores month as text.
    if month.isna().all():
        month = pd.to_datetime(out[month_col].astype(str), format="%B", errors="coerce").dt.month
    out["_period"] = pd.PeriodIndex(
        year=year.fillna(0).astype(int),
        month=month.fillna(1).astype(int).clip(1, 12),
        freq="M"
    )
    out.loc[year.isna() | month.isna(), "_period"] = pd.NaT
    return out


def build_latest_panel(df, id_col, year_col, month_col, latest_col):
    """Retain one final return per taxpayer-month; keep unresolved groups separate."""
    required = [id_col, year_col, month_col, latest_col]
    validate_columns(df, required)
    work = make_period(df, year_col, month_col)
    work[latest_col] = pd.to_numeric(work[latest_col], errors="coerce")
    key = [id_col, year_col, month_col]
    group = work.groupby(key, dropna=False)[latest_col].sum(min_count=1).rename("latest_count")
    no_latest_keys = group[group.eq(0)].reset_index()[key]
    latest = work.loc[work[latest_col].eq(1)].copy()
    duplicate_keys = int(latest.duplicated(key).sum())
    if duplicate_keys:
        raise ValueError(
            f"{duplicate_keys:,} duplicate taxpayer-month records remain after latest-return filtering. "
            "Investigate before modelling; do not arbitrarily drop them."
        )
    return latest, no_latest_keys, group.reset_index()


def safe_ratio(numerator, denominator):
    """Ratio only where denominator is nonzero; missing stays missing."""
    n = pd.to_numeric(numerator, errors="coerce")
    d = pd.to_numeric(denominator, errors="coerce").replace(0, np.nan)
    return n / d


def engineer_monthly_features(panel, id_col, amendment_col, financial_features):
    """Create descriptive month-level indicators without asserting non-compliance."""
    x = panel.copy()
    present = [c for c in financial_features if c in x.columns]
    for c in present:
        x[c] = pd.to_numeric(x[c], errors="coerce")
    if amendment_col in x:
        amended = x[amendment_col].astype("string").str.strip().str.upper()
        amended = amended.replace({"": "N", "NAN": "N", "NONE": "N"})
        x["amended_flag"] = amended.map({"Y": 1, "N": 0})
    else:
        x["amended_flag"] = np.nan

    # Ratios are descriptive indicators, not official VAT calculations.
    if {"secH_tot_input", "secH_tot_output"}.issubset(x.columns):
        x["input_to_output_ratio"] = safe_ratio(x["secH_tot_input"], x["secH_tot_output"])
    if {"secH_vat_paid", "secH_vat_payable"}.issubset(x.columns):
        x["paid_to_payable_ratio"] = safe_ratio(x["secH_vat_paid"], x["secH_vat_payable"])

    # Month-to-month change and sales volatility, ordered by taxpayer.
    if "_period" not in x:
        raise KeyError("_period missing; build_latest_panel must be used first.")
    x = x.sort_values([id_col, "_period"])
    for col in ["secH_tot_output", "secH_tot_input", "secH_vat_payable", "secH_vat_due"]:
        if col in x:
            # signed log compresses skew while preserving negative values
            z = pd.to_numeric(x[col], errors="coerce")
            x[f"{col}_signed_log"] = np.sign(z) * np.log1p(np.abs(z))
            x[f"{col}_pct_change"] = x.groupby(id_col)[col].pct_change()
    return x


def build_taxpayer_profiles(monthly, id_col, period_col="_period"):
    """Aggregate month-level history into taxpayer-level behavioural profiles."""
    x = monthly.copy()
    x = x.sort_values([id_col, period_col])
    numeric = [c for c in [
        "secH_tot_output", "secH_tot_input", "secH_vat_payable", "secH_vat_due",
        "secH_vat_paid", "secF_itc_allowd", "input_to_output_ratio",
        "paid_to_payable_ratio", "amended_flag"
    ] if c in x.columns]
    agg = {c: ["median", "mean", "std"] for c in numeric}
    profiles = x.groupby(id_col).agg(**{
        f"{c}_{stat}": (c, stat) for c in numeric for stat in ["median", "mean", "std"]
    })
    profiles["observed_months"] = x.groupby(id_col)[period_col].nunique()
    profiles["first_observed_period"] = x.groupby(id_col)[period_col].min().astype(str)
    profiles["last_observed_period"] = x.groupby(id_col)[period_col].max().astype(str)
    profiles["history_span_months"] = (
        x.groupby(id_col)[period_col].max().astype("int64") -
        x.groupby(id_col)[period_col].min().astype("int64") + 1
    )
    profiles["observed_month_share"] = (
        profiles["observed_months"] / profiles["history_span_months"].replace(0, np.nan)
    )
    profiles["amendment_share"] = x.groupby(id_col)["amended_flag"].mean()
    # Volatility: standard deviation of signed-log output over observed months.
    if "secH_tot_output_signed_log" in x:
        profiles["output_signed_log_volatility"] = x.groupby(id_col)["secH_tot_output_signed_log"].std()
    # Count of discontinuities between observed periods; this is not proof of non-filing.
    period_ord = x.groupby(id_col)[period_col].apply(lambda s: s.sort_values().astype("int64").to_numpy())
    profiles["observed_gap_count"] = period_ord.apply(lambda a: int((np.diff(a) > 1).sum()) if len(a) > 1 else 0)
    profiles["missing_months_between_observations"] = period_ord.apply(lambda a: int(np.maximum(np.diff(a) - 1, 0).sum()) if len(a) > 1 else 0)
    profiles.index.name = id_col
    return profiles.reset_index()


def select_model_features(profiles):
    """Select numeric profile features and remove unusable/redundant columns."""
    drop = {"observed_months", "history_span_months", "observed_gap_count"}
    cols = [c for c in profiles.select_dtypes(include="number").columns if c not in drop]
    # Remove all-missing, constant and highly redundant columns (threshold 0.95).
    data = profiles[cols].replace([np.inf, -np.inf], np.nan)
    cols = [c for c in cols if data[c].notna().any() and data[c].nunique(dropna=True) > 1]
    data = data[cols]
    if len(cols) > 1:
        corr = data.corr(method="spearman").abs()
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        redundant = [c for c in upper.columns if (upper[c] > 0.95).any()]
        cols = [c for c in cols if c not in redundant]
    return cols


def evaluate_kmeans(profiles, feature_cols, k_values=range(2, 7), random_state=42):
    """Fit K-Means and report internal validation metrics."""
    X = profiles[feature_cols].replace([np.inf, -np.inf], np.nan)
    prep = Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("scaler", RobustScaler())
    ])
    Xs = prep.fit_transform(X)
    rows, models = [], {}
    for k in k_values:
        model = KMeans(n_clusters=k, random_state=random_state, n_init=20)
        labels = model.fit_predict(Xs)
        print(
            f"K={k}, observations={len(labels)}, "
            f"distinct clusters = {np.unique(labels).size}, "
            f"cluster sizes = {np.bincount(labels)}"
        )
        
        unique_labels = np.unique(labels)
        if len(unique_labels) > 1:
            sample_indicies = [] # Empty List
            
            for cluster in unique_labels:
                cluster_indicies = np.where(labels == cluster)[0]
                
                sample_indicies.extend(np.random.RandomState(random_state + int(cluster)).choice(cluster_indicies,size=min(2000, len(cluster_indicies)),replace=False))
            else:
                silhouette = np.nan
                
        rows.append({
            "k": k, "inertia": model.inertia_,
            #"silhouette": silhouette_score(Xs, labels, sample_size=min(10000, len(Xs)), random_state=random_state),     
            "silhouette": (
                silhouette_score(Xs, labels)
                if 1 < len(np.unique(labels)) < len(labels)
                else np.nan
            ),
            "davies_bouldin": davies_bouldin_score(Xs, labels),
            "calinski_harabasz": calinski_harabasz_score(Xs, labels)
        })
        models[k] = (model, labels)
    return pd.DataFrame(rows), models, prep, Xs


def fit_alternative(Xs, max_sample=12000, random_state=42):
    """Fit agglomerative clustering on a reproducible sample due to O(n^2) cost."""
    n = min(max_sample, len(Xs))
    rng = np.random.default_rng(random_state)
    idx = np.sort(rng.choice(len(Xs), size=n, replace=False))
    alt = AgglomerativeClustering(n_clusters=3, linkage="ward")
    labels = alt.fit_predict(Xs[idx])
    metrics = {
        "sample_n": n,
        "silhouette": silhouette_score(Xs[idx], labels, sample_size=min(5000, n), random_state=random_state),
        "davies_bouldin": davies_bouldin_score(Xs[idx], labels),
        "calinski_harabasz": calinski_harabasz_score(Xs[idx], labels),
    }
    return idx, labels, metrics


def profile_clusters(profiles, labels, feature_cols):
    out = profiles.copy()
    out["cluster"] = labels
    numeric = [c for c in feature_cols if c in out]
    summary = out.groupby("cluster")[numeric].median().T
    sizes = out["cluster"].value_counts().sort_index().rename("taxpayer_count").to_frame()
    return out, summary, sizes


def make_education_flags(profiled):
    """Transparent candidate education topics; require URA content/expert validation."""
    x = profiled.copy()
    x["education_topic"] = "General VAT filing and record-keeping refresher"
    x["recommendation_reason"] = "Baseline support; validate with authorised VAT specialists."
    if "amendment_share" in x:
        m = x["amendment_share"].fillna(0) >= 0.20
        x.loc[m, "education_topic"] = "VAT return preparation, review and amendment procedures"
        x.loc[m, "recommendation_reason"] = "Relatively frequent amended returns in observed history."
    if "observed_gap_count" in x:
        m = x["observed_gap_count"] >= 3
        x.loc[m, "education_topic"] = "VAT filing calendar, obligations and filing support"
        x.loc[m, "recommendation_reason"] = "Several gaps between observed return periods; gaps do not prove non-filing."
    if "input_to_output_ratio_median" in x:
        m = x["input_to_output_ratio_median"].notna() & (x["input_to_output_ratio_median"] > 1.5)
        x.loc[m, "education_topic"] = "Input tax credit documentation and claim requirements"
        x.loc[m, "recommendation_reason"] = "High descriptive input-to-output ratio; requires case/context validation."
    return x


def export_outputs(outdir, monthly, profiles, evaluation, cluster_profiles, cluster_summary, cluster_sizes, no_latest):
    """Export approved outputs. Check disclosure rules before moving files outside the Lab."""
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    monthly.to_csv(out / "taxpayer_month_features.csv", index=False)
    profiles.to_csv(out / "taxpayer_profiles.csv", index=False)
    evaluation.to_csv(out / "cluster_evaluation.csv", index=False)
    cluster_profiles.to_csv(out / "taxpayer_cluster_assignments.csv", index=False)
    cluster_summary.to_csv(out / "cluster_median_profiles.csv")
    cluster_sizes.to_csv(out / "cluster_sizes.csv")
    no_latest.to_csv(out / "taxpayer_months_without_latest_return.csv", index=False)
