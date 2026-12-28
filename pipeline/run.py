"""Run the whole project: clean -> validate -> score -> model -> report.

Run from the repository root:
    python -m pipeline.run

Both models predict NEXT year from information available this year, and are
always tested on years after the ones they were trained on.
"""

import json
import re

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, mean_absolute_error, roc_auc_score
from sklearn.pipeline import make_pipeline

from pipeline.clean import ROOT, build_panel, validate
from pipeline.scores import add_risk_scores, cluster_countries, flag_anomalies

SEED = 42
FIRST_TEST_YEAR = 2012
FEATURES = [
    "Inflation", "Inflation_Lag", "GDP_Growth", "GDP_Growth_Lag",
    "Unemployment", "Exchange_Rate_Change", "Stock_Growth",
]
INFLATION_RANGE = (-5, 30)  # hyperinflation episodes are out of scope

OUT = ROOT / "Prediction_Data"
PANEL_PATH = ROOT / "processed_global_economy_data.csv"
MODEL_PATH = ROOT / "models" / "inflation_model.pkl"
METRICS_PATH = ROOT / "reports" / "metrics.json"
README_PATH = ROOT / "README.md"


def inflation_model():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestRegressor(300, min_samples_leaf=5, random_state=SEED, n_jobs=-1),
    )


def contraction_model():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(
            300, min_samples_leaf=5, class_weight="balanced", random_state=SEED, n_jobs=-1
        ),
    )


def add_targets(panel: pd.DataFrame) -> pd.DataFrame:
    by_country = panel.groupby("Country")
    panel = panel.assign(
        Next_Inflation=by_country["Inflation"].shift(-1),
        Next_GDP_Growth=by_country["GDP_Growth"].shift(-1),
    )
    panel["Next_Contraction"] = (panel["Next_GDP_Growth"] < 0).where(
        panel["Next_GDP_Growth"].notna()
    )
    return panel


def rolling_predictions(data, target, model_factory, probability=False) -> pd.Series:
    """Predict each year using a model trained only on outcomes already known then.

    A row for year Y has its outcome in Y+1, so rows up to Y-1 are usable.
    """
    predictions = []
    for year in range(FIRST_TEST_YEAR, int(data["Year"].max()) + 1):
        test = data[data["Year"] == year]
        train = data[(data["Year"] < year) & data[target].notna()]
        if test.empty:
            continue
        model = model_factory().fit(train[FEATURES], train[target].astype(float))
        values = (
            model.predict_proba(test[FEATURES])[:, 1] if probability
            else model.predict(test[FEATURES])
        )
        predictions.append(pd.Series(values, index=test.index))
    return pd.concat(predictions)


def evaluate_inflation(panel: pd.DataFrame) -> dict:
    data = panel[
        panel["Inflation"].between(*INFLATION_RANGE)
        & panel["Next_Inflation"].between(*INFLATION_RANGE)
    ]
    test = data[data["Year"] >= FIRST_TEST_YEAR].copy()
    test["prediction"] = rolling_predictions(data, "Next_Inflation", inflation_model)
    by_year = test.groupby("Year").apply(
        lambda g: pd.Series({
            "model": mean_absolute_error(g["Next_Inflation"], g["prediction"]),
            "same_as_this_year": mean_absolute_error(g["Next_Inflation"], g["Inflation"]),
        }),
        include_groups=False,
    )
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(inflation_model().fit(data[FEATURES], data["Next_Inflation"]), MODEL_PATH, compress=3)
    return {
        "test_rows": len(test),
        "countries": int(data["Country"].nunique()),
        "model_mae": round(mean_absolute_error(test["Next_Inflation"], test["prediction"]), 2),
        "baseline_mae": round(mean_absolute_error(test["Next_Inflation"], test["Inflation"]), 2),
        "years_model_wins": int((by_year["model"] < by_year["same_as_this_year"]).sum()),
        "test_years": len(by_year),
    }


def evaluate_contraction(panel: pd.DataFrame) -> dict:
    """Report only: this model has no useful skill, so the dashboard does not use it."""
    probability = rolling_predictions(panel, "Next_Contraction", contraction_model, probability=True)
    scored = panel.loc[probability.index].assign(Contraction_Probability=probability)
    test = scored[scored["Next_Contraction"].notna()]
    truth = test["Next_Contraction"].astype(int)
    # Rows from 2019 have the 2020 COVID shock as their outcome.
    normal = test["Year"] != 2019
    return {
        "test_rows": len(test),
        "contraction_rate": round(float(truth.mean()), 3),
        "roc_auc": round(roc_auc_score(truth, test["Contraction_Probability"]), 3),
        "pr_auc": round(average_precision_score(truth, test["Contraction_Probability"]), 3),
        "roc_auc_excluding_2020": round(
            roc_auc_score(truth[normal], test.loc[normal, "Contraction_Probability"]), 3
        ),
        "baseline_roc_auc": round(roc_auc_score(truth, -test["GDP_Growth"]), 3),
    }


def results_markdown(report: dict) -> str:
    inf, con = report["inflation"], report["contraction"]
    return "\n".join([
        "| Task (predict next year) | Test records | Model | Simple baseline |",
        "|---|---:|---:|---:|",
        f"| Core inflation, mean absolute error | {inf['test_rows']:,} | "
        f"{inf['model_mae']:.2f} pp | {inf['baseline_mae']:.2f} pp (same as this year) |",
        f"| GDP contraction, ROC-AUC | {con['test_rows']:,} | {con['roc_auc']:.3f} | "
        f"{con['baseline_roc_auc']:.3f} (rank by this year's growth) |",
        "",
        f"The inflation model beats the baseline in {inf['years_model_wins']} of "
        f"{inf['test_years']} test years. GDP contracted in {con['contraction_rate']:.1%} of "
        f"test records; leaving out the 2020 COVID shock, ROC-AUC is "
        f"{con['roc_auc_excluding_2020']:.3f}.",
    ])


def update_readme(markdown: str) -> None:
    """Refresh the results block so the README cannot drift from the models."""
    text = README_PATH.read_text(encoding="utf-8")
    block = f"<!-- RESULTS:START -->\n{markdown}\n<!-- RESULTS:END -->"
    text = re.sub(
        r"<!-- RESULTS:START -->.*<!-- RESULTS:END -->", lambda _: block, text, flags=re.DOTALL
    )
    README_PATH.write_text(text, encoding="utf-8")


def main() -> None:
    panel = build_panel()
    checks = validate(panel)
    for name, ok in checks.items():
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    if not all(checks.values()):
        raise SystemExit("Data validation failed; nothing was written.")

    scores = add_risk_scores(panel)
    panel = panel.merge(
        scores[["Country", "Year", "Economic_Health_Score"]], on=["Country", "Year"], how="left"
    )
    OUT.mkdir(exist_ok=True)
    panel.to_csv(PANEL_PATH, index=False)
    scores.to_csv(OUT / "risk_score_data.csv", index=False)
    flag_anomalies(panel).to_csv(OUT / "anomaly_detection_data.csv", index=False)
    cluster_countries(panel).to_csv(OUT / "country_cluster_data.csv", index=False)

    modelling = add_targets(panel)
    report = {
        "rows": len(panel),
        "countries": int(panel["Country"].nunique()),
        "years": [int(panel["Year"].min()), int(panel["Year"].max())],
        "missing_share": {
            c: round(float(panel[c].isna().mean()), 3)
            for c in ("Inflation", "Unemployment", "Exports", "Imports", "Stock_Market", "Total_Reserves")
        },
        "validation": checks,
        "inflation": evaluate_inflation(modelling),
        "contraction": evaluate_contraction(modelling),
    }
    METRICS_PATH.parent.mkdir(exist_ok=True)
    METRICS_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    markdown = results_markdown(report)
    update_readme(markdown)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
