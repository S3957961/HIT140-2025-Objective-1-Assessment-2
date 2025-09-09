import os
import sys
import json
from pathlib import Path
from typing import Tuple, Dict, Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
import statsmodels.api as sm

# Seaborn:
    import seaborn as sns
    SEABORN_AVAILABLE = True
except Exception:
    SEABORN_AVAILABLE = False

# Configuration / paths
DATASET1_PATH = "/mnt/data/dataset1 (1).csv"
DATASET2_PATH = "/mnt/data/dataset2 (1).csv"
RESULTS_DIR = Path("./results")
RESULTS_DIR.mkdir(exist_ok=True)

# Column name canonical mapping / fallbacks
COLUMN_NAME_MAP = {
    # Dataset 1 (micro-level landings)
    "ds1": {
        "timestamp": ["timestamp", "time", "datetime", "landing_time", "landing_timestamp"],
        "bat_landing_to_food": ["bat_landing_to_food", "approach_delay", "landing_to_food", "approach_time"],
        "risk": ["risk", "risk_code", "is_risk"],
        "reward": ["reward", "is_reward"],
        "habit": ["habit", "behaviour", "behavior", "habit_type"],
        "hours_after_sunset": ["hours_after_sunset", "hours_post_sunset", "hours_after_sunset_float"],
        "month": ["month", "month_name"],
        "season": ["season"]
    },
    # Dataset 2 (30-minute windows)
    "ds2": {
        "window_start": ["window_start", "window_timestamp", "start_time", "datetime"],
        "bat_landings": ["bat_landings", "bat_landings_count", "bat_landing_count"],
        "food_remaining": ["food_remaining", "food_left", "food_amount"],
        "rat_minutes": ["rat_minutes", "total_rat_minutes", "rat_min"],
        "rat_arrivals": ["rat_arrivals", "num_rat_arrivals", "rat_arrival_count"],
        "window_length_minutes": ["window_length_minutes", "window_minutes", "window_duration"]
    }
}

# Utility functions
def find_column(df: pd.DataFrame, candidates: list) -> str:
    """
    Return first matching column name from candidates that exists in df.columns.
    If none matched, return None.
    """
    cols = set(map(str.lower, df.columns))
    for c in candidates:
        if c.lower() in cols:
            # return actual column name from df with matching lowercase
            for actual in df.columns:
                if actual.lower() == c.lower():
                    return actual
    return None

def map_columns(df: pd.DataFrame, mapping: Dict[str, list]) -> Dict[str, str]:
    """
    For a mapping of canonical_name -> list_of_candidates, find actual column names in df.
    Returns dict canonical_name -> actual_column_name or None.
    """
    out = {}
    for can, candidates in mapping.items():
        matched = find_column(df, candidates)
        out[can] = matched
    return out

# Load functions
def load_dataset(path: str, dataset_label: str) -> Tuple[pd.DataFrame, Dict[str,str]]:
    """
    Load CSV into DataFrame and map expected columns.
    Returns (df, column_map)
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset path not found: {path}")

    df = pd.read_csv(path)
    # Trim whitespace in column names
    df.rename(columns=lambda c: c.strip(), inplace=True)

    if dataset_label not in COLUMN_NAME_MAP:
        raise ValueError("Unknown dataset label for column mapping")

    col_map = map_columns(df, COLUMN_NAME_MAP[dataset_label])
    return df, col_map

# Preprocessing and feature engineering
def preprocess_ds1(df: pd.DataFrame, col_map: Dict[str,str]) -> pd.DataFrame:
    """
    Preprocess dataset 1: parse timestamps, ensure numeric types, clean categorical columns.
    Returns new dataframe with standardized columns.
    """
    df = df.copy()
    # Timestamp
    ts_col = col_map.get("timestamp")
    if ts_col:
        df['timestamp'] = pd.to_datetime(df[ts_col], errors='coerce', utc=None)
    else:
        # try to infer
        for c in df.columns:
            if 'time' in c.lower() or 'date' in c.lower():
                try:
                    df['timestamp'] = pd.to_datetime(df[c], errors='coerce')
                    break
                except Exception:
                    pass

    # Approach delay (bat_landing_to_food)
    delay_col = col_map.get("bat_landing_to_food")
    if delay_col and delay_col in df.columns:
        df['bat_landing_to_food'] = pd.to_numeric(df[delay_col], errors='coerce')
    else:
        # fallback if there is a "delay" like column
        found = None
        for c in df.columns:
            if 'approach' in c.lower() or 'delay' in c.lower():
                found = c
                break
        if found:
            df['bat_landing_to_food'] = pd.to_numeric(df[found], errors='coerce')
        else:
            df['bat_landing_to_food'] = np.nan

    # Risk, Reward as binary numeric 0/1
    for bin_name in ('risk', 'reward'):
        col = col_map.get(bin_name)
        if col and col in df.columns:
            df[bin_name] = pd.to_numeric(df[col], errors='coerce')
        else:
            # attempt to coerce textual coding
            found = None
            for c in df.columns:
                if bin_name in c.lower():
                    found = c
                    break
            if found:
                # try to map 'yes','no','1','0','true','false'
                df[bin_name] = df[found].map(lambda x: parse_binary_like(x))
            else:
                df[bin_name] = np.nan

    # Habit as categorical
    habit_col = col_map.get("habit")
    if habit_col and habit_col in df.columns:
        df['habit'] = df[habit_col].astype(str).str.strip().replace({'nan': None})
    else:
        # try to find likely habit column
        for c in df.columns:
            if c.lower() in ('habit', 'behaviour', 'behavior', 'action'):
                df['habit'] = df[c].astype(str).str.strip()
                break
        if 'habit' not in df:
            df['habit'] = None

    # hours after sunset
    hrs_col = col_map.get("hours_after_sunset")
    if hrs_col and hrs_col in df.columns:
        df['hours_after_sunset'] = pd.to_numeric(df[hrs_col], errors='coerce')
    else:
        df['hours_after_sunset'] = np.nan

    # month and season
    month_col = col_map.get("month")
    if month_col and month_col in df.columns:
        df['month'] = df[month_col]
    else:
        if 'timestamp' in df.columns and not df['timestamp'].isna().all():
            df['month'] = df['timestamp'].dt.month_name()
        else:
            df['month'] = None

    season_col = col_map.get("season")
    if season_col and season_col in df.columns:
        df['season'] = df[season_col]
    else:
        df['season'] = None

    # final cleanup: ensure consistent types
    df['risk'] = pd.to_numeric(df['risk'], errors='coerce').fillna(0).astype(int)
    # reward may be missing or vice versa
    try:
        df['reward'] = pd.to_numeric(df['reward'], errors='coerce')
    except Exception:
        df['reward'] = df['reward'].apply(lambda x: 1 if str(x).lower() in ('1','true','yes','y') else 0 if str(x).lower() in ('0','false','no','n') else np.nan)

    return df

def parse_binary_like(val):
    if pd.isna(val):
        return np.nan
    s = str(val).strip().lower()
    if s in ('1', 'true', 'yes', 'y', 't'):
        return 1
    if s in ('0', 'false', 'no', 'n', 'f'):
        return 0
    # try numerical
    try:
        iv = int(float(s))
        return 1 if iv != 0 else 0
    except Exception:
        return np.nan

def preprocess_ds2(df: pd.DataFrame, col_map: Dict[str,str]) -> pd.DataFrame:
    """
    Preprocess dataset 2 (30-minute windows).
    Build rats_present binary based on rat_minutes > 0.
    """
    df = df.copy()
    # parse window start timestamp
    ts_col = col_map.get("window_start")
    if ts_col and ts_col in df.columns:
        df['window_start'] = pd.to_datetime(df[ts_col], errors='coerce')
    else:
        # try find a datetime-like col
        for c in df.columns:
            if 'time' in c.lower() or 'date' in c.lower():
                try:
                    df['window_start'] = pd.to_datetime(df[c], errors='coerce')
                    break
                except Exception:
                    pass
        if 'window_start' not in df:
            df['window_start'] = pd.NaT

    # bat landings count
    bl_col = col_map.get("bat_landings")
    if bl_col and bl_col in df.columns:
        df['bat_landings'] = pd.to_numeric(df[bl_col], errors='coerce')
    else:
        # fallback search
        for c in df.columns:
            if 'bat' in c.lower() and 'land' in c.lower():
                df['bat_landings'] = pd.to_numeric(df[c], errors='coerce')
                break
        if 'bat_landings' not in df:
            df['bat_landings'] = np.nan

    # food_remaining
    fr_col = col_map.get("food_remaining")
    if fr_col and fr_col in df.columns:
        df['food_remaining'] = pd.to_numeric(df[fr_col], errors='coerce')
    else:
        df['food_remaining'] = np.nan

    # rat minutes
    rm_col = col_map.get("rat_minutes")
    if rm_col and rm_col in df.columns:
        df['rat_minutes'] = pd.to_numeric(df[rm_col], errors='coerce').fillna(0)
    else:
        # find any rat-like minute columns
        found = None
        for c in df.columns:
            if 'rat' in c.lower() and ('minute' in c.lower() or 'min' in c.lower()):
                found = c
                break
        if found:
            df['rat_minutes'] = pd.to_numeric(df[found], errors='coerce').fillna(0)
        else:
            # assume zero if not present (but warn)
            df['rat_minutes'] = 0

    # rat arrivals
    ra_col = col_map.get("rat_arrivals")
    if ra_col and ra_col in df.columns:
        df['rat_arrivals'] = pd.to_numeric(df[ra_col], errors='coerce').fillna(0)
    else:
        # attempt fallback
        found = None
        for c in df.columns:
            if 'rat' in c.lower() and ('arriv' in c.lower() or 'count' in c.lower()):
                found = c
                break
        if found:
            df['rat_arrivals'] = pd.to_numeric(df[found], errors='coerce').fillna(0)
        else:
            df['rat_arrivals'] = 0

    # window length
    wl_col = col_map.get("window_length_minutes")
    if wl_col and wl_col in df.columns:
        df['window_length_minutes'] = pd.to_numeric(df[wl_col], errors='coerce')
    else:
        # default assume 30 minutes windows (as per the project description)
        df['window_length_minutes'] = 30

    # key feature: rats_present binary
    df['rats_present'] = (df['rat_minutes'] > 0).astype(int)

    # additional time features
    if 'window_start' in df and not df['window_start'].isna().all():
        df['month'] = df['window_start'].dt.month_name()
        df['hour'] = df['window_start'].dt.hour
    else:
        df['month'] = None
        df['hour'] = None

    return df

# Analysis functions
def descriptive_stats_ds2(ds2: pd.DataFrame) -> pd.DataFrame:
    """
    Compute groupwise descriptive stats for bat_landings by rats_present
    Returns a summary DataFrame.
    """
    grp = ds2.groupby('rats_present')['bat_landings']
    summary = grp.agg(['count', 'mean', 'median', 'std', 'min', 'max']).reset_index()
    summary.rename(columns={'count': 'n_windows', 'mean': 'mean_landings', 'std': 'sd_landings'}, inplace=True)
    return summary

def welch_ttest_group(ds2: pd.DataFrame, group_col='rats_present', value_col='bat_landings') -> Dict[str, Any]:
    """
    Perform Welch t-test (unequal variances) between two groups (group_col==0 vs group_col==1)
    Returns dict with t-stat, p-value, means, ns, effect size (Cohen's d approx).
    """
    g0 = ds2.loc[ds2[group_col] == 0, value_col].dropna().astype(float)
    g1 = ds2.loc[ds2[group_col] == 1, value_col].dropna().astype(float)
    res = stats.ttest_ind(g0, g1, equal_var=False)

    # compute Cohen's d using pooled SD approximation for unequal N
    n0, n1 = len(g0), len(g1)
    mean0, mean1 = g0.mean(), g1.mean()
    var0, var1 = g0.var(ddof=1), g1.var(ddof=1)
    # pooled sd approx for effect size
    pooled_sd = np.sqrt(((n0 - 1) * var0 + (n1 - 1) * var1) / max(n0 + n1 - 2, 1))
    cohen_d = (mean0 - mean1) / pooled_sd if pooled_sd > 0 else np.nan

    return {
        't_stat': float(res.statistic) if res.statistic is not None else None,
        'p_value': float(res.pvalue) if res.pvalue is not None else None,
        'mean_group0': float(mean0),
        'mean_group1': float(mean1),
        'n_group0': int(n0),
        'n_group1': int(n1),
        'cohen_d': float(cohen_d)
    }

def correlation_rat_intensity(ds2: pd.DataFrame) -> Dict[str, Any]:
    """
    Test correlation between rat_minutes (intensity) and bat_landings (count).
    Returns Pearson and Spearman results and a simple linear regression.
    """
    x = ds2['rat_minutes'].fillna(0).astype(float)
    y = ds2['bat_landings'].astype(float)

    # If there are many zeros and skew, Spearman may be more robust.
    pearson = stats.pearsonr(x, y) if x.notna().sum() > 1 and y.notna().sum() > 1 else (np.nan, np.nan)
    spearman = stats.spearmanr(x, y) if x.notna().sum() > 1 and y.notna().sum() > 1 else (np.nan, np.nan)

    # Simple OLS regression (y ~ x)
    try:
        X = sm.add_constant(x)
        model = sm.OLS(y, X, missing='drop').fit()
        reg_summary = model.summary().as_text()
        reg_params = model.params.to_dict()
    except Exception as e:
        reg_summary = f"Regression failed: {e}"
        reg_params = {}

    return {
        'pearson_r': float(pearson[0]) if not np.isnan(pearson[0]) else None,
        'pearson_p': float(pearson[1]) if not np.isnan(pearson[1]) else None,
        'spearman_rho': float(spearman[0]) if not np.isnan(spearman[0]) else None,
        'spearman_p': float(spearman[1]) if not np.isnan(spearman[1]) else None,
        'regression_summary': reg_summary,
        'regression_params': reg_params
    }

# Plotting functions
def plot_distributions(ds2: pd.DataFrame):
    """
    Generate distribution plots: histograms and boxplots of bat_landings by rats_present.
    Save PNGs to results dir.
    """
    plt.figure(figsize=(8,5))
    if SEABORN_AVAILABLE:
        sns.histplot(ds2, x='bat_landings', hue='rats_present', element='step', stat='density', common_norm=False)
    else:
        # simple histograms
        g0 = ds2.loc[ds2['rats_present']==0, 'bat_landings'].dropna()
        g1 = ds2.loc[ds2['rats_present']==1, 'bat_landings'].dropna()
        plt.hist(g0, bins=30, alpha=0.6, label='No rats')
        plt.hist(g1, bins=30, alpha=0.6, label='Rats present')
        plt.legend()

    plt.title("Distribution of bat landings by rats_present")
    plt.xlabel("Bat landings per window")
    plt.ylabel("Density / Count")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "hist_bat_landings_by_rats_present.png", dpi=200)
    plt.close()

    # Boxplot
    plt.figure(figsize=(6,5))
    data_to_plot = [ds2.loc[ds2['rats_present']==g, 'bat_landings'].dropna() for g in [0,1]]
    plt.boxplot(data_to_plot, labels=['No rats', 'Rats present'], showmeans=True)
    plt.title("Bat landings by rats presence (boxplot)")
    plt.ylabel("Bat landings per window")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "boxplot_bat_landings_by_rats_present.png", dpi=200)
    plt.close()

def plot_rat_minutes_vs_landings(ds2: pd.DataFrame):
    plt.figure(figsize=(7,5))
    x = ds2['rat_minutes'].fillna(0).astype(float)
    y = ds2['bat_landings'].astype(float)
    plt.scatter(x, y, alpha=0.4, s=8)
    # fit a simple trend line
    try:
        coef = np.polyfit(x, y, 1)
        poly1d_fn = np.poly1d(coef)
        xs = np.linspace(x.min(), x.max(), 100)
        plt.plot(xs, poly1d_fn(xs), linestyle='--', linewidth=2)
    except Exception:
        pass
    plt.xlabel("Rat minutes (per window)")
    plt.ylabel("Bat landings")
    plt.title("Scatter: Bat landings vs Rat minutes")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "scatter_bat_landings_vs_rat_minutes.png", dpi=200)
    plt.close()

def plot_approach_delay_by_habit(ds1: pd.DataFrame):
    # Boxplot of bat_landing_to_food by habit categories (top N frequent)
    plt.figure(figsize=(10,6))
    if 'habit' not in ds1.columns:
        return
    # choose top 10 habits by count
    top_habits = ds1['habit'].value_counts().nlargest(10).index.tolist()
    ds_sub = ds1[ds1['habit'].isin(top_habits)].dropna(subset=['bat_landing_to_food'])
    order = top_habits
    data = [ds_sub.loc[ds_sub['habit']==h, 'bat_landing_to_food'].astype(float).dropna() for h in order]
    plt.boxplot(data, labels=order, showmeans=True)
    plt.ylabel("Approach delay (bat_landing_to_food)")
    plt.title("Approach delay by habit (top 10)")
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "boxplot_approach_delay_by_habit.png", dpi=200)
    plt.close()

# Main orchestration
def main():
    print("Loading datasets...")
    ds1, ds1_map = load_dataset(DATASET1_PATH, 'ds1')
    ds2, ds2_map = load_dataset(DATASET2_PATH, 'ds2')

    print("Column mapping dataset1:", json.dumps(ds1_map, default=str, indent=2))
    print("Column mapping dataset2:", json.dumps(ds2_map, default=str, indent=2))

    print("Preprocessing dataset1 (micro-level)...")
    ds1_clean = preprocess_ds1(ds1, ds1_map)
    print("Preprocessing dataset2 (windows)...")
    ds2_clean = preprocess_ds2(ds2, ds2_map)

    # Quick sanity counts
    print(f"Dataset1 rows: {len(ds1_clean)}")
    print(f"Dataset2 rows: {len(ds2_clean)}")

    # Descriptive stats for dataset2
    print("Computing descriptive statistics for dataset2 by rats_present ...")
    summary_ds2 = descriptive_stats_ds2(ds2_clean)
    summary_ds2.to_csv(RESULTS_DIR / "summary_ds2_by_rats_present.csv", index=False)
    print(summary_ds2)

    # Welch t-test: bat landings difference when rats present vs absent
    print("Performing Welch t-test (bat_landings: rats_present vs not)...")
    ttest_results = welch_ttest_group(ds2_clean, group_col='rats_present', value_col='bat_landings')
    with open(RESULTS_DIR / "welch_ttest_results.json", "w") as f:
        json.dump(ttest_results, f, indent=2)
    print("Welch t-test results:", ttest_results)

    # Correlation and regression between rat_minutes and bat_landings
    print("Computing correlations and regression...")
    corr_results = correlation_rat_intensity(ds2_clean)
    # Save regression summary text
    with open(RESULTS_DIR / "regression_summary.txt", "w") as f:
        f.write(corr_results.get('regression_summary', ''))
    # Save numeric parts
    pd.DataFrame([{
        'pearson_r': corr_results['pearson_r'],
        'pearson_p': corr_results['pearson_p'],
        'spearman_rho': corr_results['spearman_rho'],
        'spearman_p': corr_results['spearman_p']
    }]).to_csv(RESULTS_DIR / "correlation_results.csv", index=False)
    print("Correlation results:", {k: corr_results[k] for k in ['pearson_r','pearson_p','spearman_rho','spearman_p']})

    # Generate plots
    print("Generating plots...")
    plot_distributions(ds2_clean)
    plot_rat_minutes_vs_landings(ds2_clean)
    plot_approach_delay_by_habit(ds1_clean)
    print(f"Plots saved to {RESULTS_DIR.resolve()}")

    # Extra helpful tables: monthly summaries
    if 'month' in ds2_clean.columns:
        month_summary = ds2_clean.groupby('month').agg(
            n_windows=('bat_landings', 'count'),
            mean_landings=('bat_landings', 'mean'),
            median_landings=('bat_landings', 'median'),
            mean_rat_minutes=('rat_minutes','mean')
        ).reset_index()
        month_summary.to_csv(RESULTS_DIR / "monthly_summary_ds2.csv", index=False)
        print("Monthly summary saved.")

    # Micro-level analyses: risk proportions in ds1
    if 'risk' in ds1_clean.columns:
        risk_props = ds1_clean['risk'].value_counts(normalize=True).reset_index()
        risk_props.columns = ['risk_value', 'proportion']
        risk_props.to_csv(RESULTS_DIR / "risk_proportions_ds1.csv", index=False)
        print("Risk proportions saved (dataset1).")

    # Approach delay comparison: risk vs no-risk
    if 'bat_landing_to_food' in ds1_clean.columns and 'risk' in ds1_clean.columns:
        g0 = ds1_clean.loc[ds1_clean['risk']==0, 'bat_landing_to_food'].dropna().astype(float)
        g1 = ds1_clean.loc[ds1_clean['risk']==1, 'bat_landing_to_food'].dropna().astype(float)
        # Mann-Whitney U as approach delays often skewed
        if len(g0) > 0 and len(g1) > 0:
            try:
                mw_res = stats.mannwhitneyu(g0, g1, alternative='two-sided')
                approach_delay_res = {
                    'median_delay_risk0': float(np.median(g0)),
                    'median_delay_risk1': float(np.median(g1)),
                    'mannwhitney_u_stat': float(mw_res.statistic),
                    'mannwhitney_p': float(mw_res.pvalue)
                }
                with open(RESULTS_DIR / "approach_delay_risk_test.json", "w") as f:
                    json.dump(approach_delay_res, f, indent=2)
                print("Approach delay test results saved.")
            except Exception as e:
                print("Approach delay test failed:", e)

    # Save cleaned snapshots
    ds2_clean.to_csv(RESULTS_DIR / "dataset2_cleaned.csv", index=False)
    ds1_clean.to_csv(RESULTS_DIR / "dataset1_cleaned.csv", index=False)
    print("Cleaned datasets saved to results folder.")

    print("Analysis complete. See results folder for outputs.")
