"""Turn 13 wide Excel workbooks into one validated country-year panel.

Missing values stay missing. An earlier version filled gaps with the median of
all countries, which replaced 86% of the inflation column with one constant.
"""

from functools import reduce
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "Raw Data"

FILES = {
    "Core_CPI": "Core CPI, seas. adj..xlsx",
    "Exports": "Exports Merchandise, Customs, constant 2010 US$, millions, seas. adj..xlsx",
    "Foreign_Reserves": "Foreign Reserves, Months Import Cover, Goods.xlsx",
    "GDP": "GDP at market prices, constant 2010 US$, millions, seas. adj..xlsx",
    "Imports": "Imports Merchandise, Customs, constant 2010 US$, millions, seas. adj..xlsx",
    "Industrial_Production": "Industrial Production, constant 2010 US$, seas. adj..xlsx",
    "Exchange_Rate": "Official exchange rate, LCU per USD, period average.xlsx",
    "Retail_Sales": "Retail Sales Volume Index, seas. adj..xlsx",
    "Stock_Market": "Stock Markets, US$.xlsx",
    "Total_Reserves": "Total Reserves.xlsx",
    "Unemployment": "Unemployment Rate, seas. adj..xlsx",
}
# Two workbooks are not used: "Terms of Trade" contains no rows, and
# "CPI Price, % y-o-y" covers 12 regional aggregates but no countries.

# Regional and income-group totals would double-count their member countries.
AGGREGATE_PATTERN = r"EMDE|Economies|Income|World"

GROWTH_FROM_LEVEL = {
    "Inflation": "Core_CPI",
    "GDP_Growth": "GDP",
    "Export_Growth": "Exports",
    "Import_Growth": "Imports",
    "Stock_Growth": "Stock_Market",
    "Exchange_Rate_Change": "Exchange_Rate",
    "Industrial_Growth": "Industrial_Production",
}


def read_indicator(name: str) -> pd.DataFrame:
    """Read one workbook (years down, countries across) into long format."""
    wide = pd.read_excel(RAW_DIR / FILES[name])
    wide = wide.rename(columns={wide.columns[0]: "Year"})
    wide["Year"] = pd.to_numeric(wide["Year"], errors="coerce")
    wide = wide.dropna(subset=["Year"]).astype({"Year": int})
    long = wide.melt(id_vars="Year", var_name="Country", value_name=name)
    long["Country"] = long["Country"].astype(str).str.strip()
    long[name] = pd.to_numeric(long[name], errors="coerce")
    return long


def build_panel() -> pd.DataFrame:
    """Merge every indicator, keep countries with GDP, and add growth rates."""
    panel = reduce(
        lambda left, right: left.merge(
            right, on=["Country", "Year"], how="outer", validate="one_to_one"
        ),
        (read_indicator(name) for name in FILES),
    )
    panel = panel[~panel["Country"].str.contains(AGGREGATE_PATTERN)]
    # GDP is the anchor series: rows without it (including all of 2026) are dropped.
    panel = panel.sort_values(["Country", "Year"]).reset_index(drop=True)

    by_country = panel.groupby("Country")
    for growth, level in GROWTH_FROM_LEVEL.items():
        # fill_method=None: never bridge a gap and report it as one year's growth.
        panel[growth] = by_country[level].pct_change(fill_method=None) * 100
    panel["Trade_Balance"] = panel["Exports"] - panel["Imports"]
    panel = panel.replace([np.inf, -np.inf], np.nan)

    for column in ("Inflation", "GDP_Growth", "Unemployment"):
        panel[f"{column}_Lag"] = panel.groupby("Country")[column].shift(1)
    return panel.dropna(subset=["GDP_Growth"]).reset_index(drop=True)


def validate(panel: pd.DataFrame) -> dict[str, bool]:
    """Return every data-quality check with a pass/fail result."""
    gaps = panel.groupby("Country")["Year"].diff().dropna()
    most_common_share = (
        panel["Inflation"].dropna().round(6).value_counts(normalize=True).max()
    )
    return {
        "one row per country and year": not panel.duplicated(["Country", "Year"]).any(),
        "no regional aggregates": not panel["Country"].str.contains(AGGREGATE_PATTERN).any(),
        "GDP is always positive": bool((panel["GDP"] > 0).all()),
        "unemployment is between 0 and 100": bool(
            panel["Unemployment"].dropna().between(0, 100).all()
        ),
        "no infinite growth rates": bool(
            np.isfinite(panel[list(GROWTH_FROM_LEVEL)].fillna(0)).all().all()
        ),
        "inflation is not dominated by one filled value": bool(most_common_share < 0.02),
        "each country's years are consecutive": bool((gaps == 1).all()),
        "at least 80 countries": panel["Country"].nunique() >= 80,
    }
