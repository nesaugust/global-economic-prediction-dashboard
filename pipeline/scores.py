"""Descriptive scores, anomaly flags and clusters for the dashboard.

These summarise each year's data. They are not predictions.
"""

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

SEED = 42
MIN_INDICATORS = 4

# weight, True when a higher value is worse for the economy
RISK_WEIGHTS = {
    "Inflation": (0.20, True),
    "Unemployment": (0.20, True),
    "GDP_Growth": (0.20, False),
    "Exchange_Rate_Change": (0.15, True),
    "Stock_Growth": (0.15, False),
    "Trade_Balance": (0.10, False),
}
ANOMALY_FEATURES = [
    "GDP_Growth", "Inflation", "Unemployment", "Exchange_Rate_Change", "Stock_Growth",
]
CLUSTER_FEATURES = ["GDP_Growth", "Inflation", "Unemployment", "Stock_Growth"]


def add_risk_scores(panel: pd.DataFrame) -> pd.DataFrame:
    """Weighted percentile rank within each year (0 = lowest risk, 100 = highest).

    Weights are rescaled when an indicator is missing; a country needs at least
    four of the six indicators to be scored.
    """
    ranks, weights = pd.DataFrame(index=panel.index), {}
    for column, (weight, higher_is_worse) in RISK_WEIGHTS.items():
        rank = panel.groupby("Year")[column].rank(pct=True)
        ranks[column] = rank if higher_is_worse else 1 - rank
        weights[column] = weight
    weights = pd.Series(weights)
    available = ranks.notna().mul(weights).sum(axis=1)
    score = ranks.mul(weights).sum(axis=1) / available * 100
    score = score.where(ranks.notna().sum(axis=1) >= MIN_INDICATORS)

    scored = panel[["Country", "Year"]].copy()
    scored["Global_Risk_Score"] = score.round(2)
    scored["Economic_Health_Score"] = (100 - score).round(2)
    scored = scored.dropna(subset=["Global_Risk_Score"])
    scored["Risk_Level"] = pd.cut(
        scored["Global_Risk_Score"], [-0.01, 40, 60, 100],
        labels=["Low Risk", "Medium Risk", "High Risk"],
    ).astype(str)
    return scored


def flag_anomalies(panel: pd.DataFrame) -> pd.DataFrame:
    """Flag the 8% most unusual country-years among complete records."""
    complete = panel.dropna(subset=ANOMALY_FEATURES).copy()
    model = IsolationForest(contamination=0.08, random_state=SEED)
    labels = model.fit_predict(complete[ANOMALY_FEATURES])
    complete["Anomaly_Label"] = pd.Series(labels, index=complete.index).map(
        {1: "Normal", -1: "Anomaly"}
    )
    return complete[["Country", "Year", *ANOMALY_FEATURES, "Anomaly_Label"]]


def cluster_countries(panel: pd.DataFrame, clusters: int = 4) -> pd.DataFrame:
    """K-Means on standardised indicators, separately for each year."""
    frames = []
    for _, year in panel.dropna(subset=CLUSTER_FEATURES).groupby("Year"):
        if len(year) < 20:
            continue
        # Clip extremes so one hyperinflation country does not become a cluster.
        clipped = year[CLUSTER_FEATURES].clip(
            year[CLUSTER_FEATURES].quantile(0.02), year[CLUSTER_FEATURES].quantile(0.98), axis=1
        )
        scaled = StandardScaler().fit_transform(clipped)
        position = PCA(n_components=2, random_state=SEED).fit_transform(scaled)
        frame = year[["Country", "Year", *CLUSTER_FEATURES]].copy()
        frame["PCA1"], frame["PCA2"] = position[:, 0], position[:, 1]
        frame["Cluster"] = KMeans(clusters, random_state=SEED, n_init=10).fit_predict(scaled)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)
