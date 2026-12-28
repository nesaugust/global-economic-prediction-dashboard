# Global Economic Prediction Dashboard

Compares 87 economies on growth, inflation, trade and risk, and estimates next year's core inflation.

[Live dashboard](https://global-economic-prediction-dashboard-qldrufuvmj3v8khn6mjged.streamlit.app/) · Python, pandas, scikit-learn, Plotly, Streamlit

![Dashboard](dashboard.png)

## 1. The problem

Economic indicators arrive in separate files with different countries, years and gaps. That makes it slow to compare countries, and easy to compare them wrongly.

**Questions**

- How do countries compare on growth, inflation, unemployment, trade and markets?
- Can next year's inflation, or a shrinking economy, be predicted from this year's data?

## 2. The data

`Raw Data/` holds 13 Excel workbooks, each with one indicator, years down the side and countries across the top. Eleven are used. "Terms of Trade" is empty, and the year-on-year CPI file covers regions but no countries.

The result is one table of 2,254 country-years: 87 countries from 1998 to 2025.

## 3. Data cleaning

1. Reshape each workbook to one row per country and year, then merge them.
2. Remove regional and income-group totals such as "Advanced Economies", which would double-count their members.
3. Keep only rows with GDP growth. This drops 2026, which has no GDP data yet.
4. Calculate growth rates within each country and never across a gap. Inflation is the yearly change in the core price index.
5. **Leave missing values missing.** About 39% of inflation and 57% of export values are not reported, and the dashboard shows them as gaps.

> **What changed from my first version.** I originally filled gaps with the all-country median. That set 86% of the inflation column to a single number, and gave every country 0% growth in 2026. The pipeline now has a check that fails if one value dominates the column.

## 4. Data validation

`pipeline/clean.py` runs eight checks before anything is written. They include one row per country and year, no regional totals, positive GDP, unemployment from 0 to 100%, consecutive years, and no single repeated inflation value.

## 5. Modelling

Both models use this year's data to predict **next** year. Each test year is predicted by a model trained only on earlier years.

<!-- RESULTS:START -->
| Task (predict next year) | Test records | Model | Simple baseline |
|---|---:|---:|---:|
| Core inflation, mean absolute error | 732 | 1.18 pp | 1.21 pp (same as this year) |
| GDP contraction, ROC-AUC | 1,130 | 0.532 | 0.606 (rank by this year's growth) |

The inflation model beats the baseline in 6 of 13 test years. GDP contracted in 14.2% of test records; leaving out the 2020 COVID shock, ROC-AUC is 0.670.
<!-- RESULTS:END -->

**What this means**

- **Inflation:** only slightly better than assuming nothing changes. It is on the dashboard as a rough guide, with its error shown beside it.
- **GDP contraction:** worse than a simple ranking, so it is **not** used on the dashboard. My first version reported 100% accuracy because its inputs included the growth figure that defined the answer.

The dashboard also uses three descriptive methods, which are summaries and not predictions:

| Method | Purpose |
|---|---|
| Weighted percentile rank | Risk and economic-health scores within each year |
| Isolation Forest | Flags the 8% most unusual country-years |
| K-Means with PCA | Groups countries with similar conditions each year |

## 6. The final product

An eight-page Streamlit dashboard: overview, country comparison, markets, trade, risk, inflation estimate, country groups, and a data explorer with CSV download. Every page follows the selected year. It opens on 2024, the latest year with trade data.

## Run it

```bash
pip install -r requirements.txt
python -m pipeline.run      # clean, validate, score, evaluate, refresh this README
streamlit run app.py
python -m pytest            # needs: pip install pytest
```

GitHub Actions rebuilds every output and tests all eight pages on every push.

```text
Raw Data/                              source workbooks
pipeline/clean.py                      merging, cleaning, validation
pipeline/scores.py                     risk scores, anomalies, clusters
pipeline/run.py                        full run and model evaluation
processed_global_economy_data.csv      clean country-year table
Prediction_Data/                       dashboard inputs
app.py                                 dashboard
reports/metrics.json                   every result shown above
tests/                                 data, leakage and page tests
notebooks/                             first version, kept for reference
```

## Limitations and next steps

- Core inflation is available for 57 of the 87 countries.
- Hyperinflation (above 30%) is outside the inflation model's range.
- Shocks such as COVID-19 cannot be predicted from yearly data. Monthly or survey data would be the next thing to try.

**Author:** Agnes Jeni Makay · [LinkedIn](https://www.linkedin.com/in/agnes-makay) · [Portfolio](https://nesaugust.github.io/)
