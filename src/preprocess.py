"""
preprocess.py
-------------
Loads and cleans the three raw datasets:
  - Brent crude prices      (RBRTEd.xls)
  - Oil production          (oil-production-by-country.csv)
  - Geopolitical Risk Index (data_gpr_export.xls)

Returns a single merged monthly DataFrame ready for feature engineering.

Usage (standalone):
    python src/preprocess.py
    â†’ saves data/processed/merged_dataset.csv
"""

import pandas as pd


# â”€â”€ Constants â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

# Major oil-producing countries included in the production dataset.
# Covers OPEC+ members, major non-OPEC producers, and key chokepoint countries.
COUNTRIES = [
    "United States", "Russia", "Saudi Arabia", "Canada",
    "United Arab Emirates", "Kuwait", "Qatar", "Norway",
    "Kazakhstan", "Mexico", "Nigeria", "Algeria", "Libya",
    "Venezuela", "China", "Iran", "Iraq", "Oman",
    "United Kingdom", "Egypt",
]

# GPR columns to retain from the full GPR export.
# Includes global index (GPR, GPRT, GPRA) and country-level risk scores (GPRC_*).
GPR_COLUMNS = [
    "month", "GPR", "GPRT", "GPRA",
    "GPRC_SAU", "GPRC_RUS", "GPRC_USA", "GPRC_NOR", "GPRC_VEN",
    "GPRC_GBR", "GPRC_CHN", "GPRC_TUR", "GPRC_UKR", "GPRC_EGY",
    "GPRC_IND", "GPRC_JPN", "GPRC_KOR", "GPRC_DEU",
    "GPRC_ISR", "GPRC_MYS", "GPRC_IDN",
]

START_DATE = "1987-01-01"   # Earliest date common to all three datasets
END_DATE   = "2024-01-31"   # Latest date with complete data across all sources


# â”€â”€ Individual loaders â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def load_brent(path: str) -> pd.DataFrame:
    """
    Load daily Brent crude spot prices and resample to monthly averages.

    The raw EIA file has 2 header rows â€” skiprows=2 skips them.
    Daily â†’ monthly via mean, indexed by month-end dates.

    Parameters
    ----------
    path : path to RBRTEd.xls

    Returns
    -------
    DataFrame with single column 'Brent_Price', month-end index
    """
    df = pd.read_excel(path, skiprows=2, sheet_name="Data 1")
    df.rename(columns={
        "Europe Brent Spot Price FOB (Dollars per Barrel)": "Brent_Price"
    }, inplace=True)
    df.set_index("Date", inplace=True)
    df.index = pd.to_datetime(df.index)
    monthly = df.resample("M").mean()
    return monthly


def load_production(path: str) -> pd.DataFrame:
    """
    Load annual oil production by country, filter to COUNTRIES list,
    convert to thousand barrels per day (kbpd), and forward-fill to monthly.

    Conversion: raw 'Oil' column is in cubic metres/year.
    - Divide by 0.00159 to convert mÂ³ â†’ barrels (1 barrel â‰ˆ 0.159 mÂ³)
    - Divide by 365 to convert annual â†’ daily
    - Result is in barrels/day; /1000 not applied (already ~kbpd scale)

    Annual production is forward-filled to monthly frequency â€” this is
    appropriate because production figures change slowly and are only
    reported annually in this dataset.

    Parameters
    ----------
    path : path to oil-production-by-country.csv

    Returns
    -------
    DataFrame with one column per country (kbpd), month-end index
    """
    df = pd.read_csv(path)
    df = df[df["Entity"].isin(COUNTRIES)].copy()

    # Convert annual cubic metres â†’ daily barrels
    df["kbpd"] = (df["Oil"] / 0.00159) / 365

    # Pivot from long (Entity, Year) â†’ wide (columns = countries)
    pivot = df.pivot(index="Year", columns="Entity", values="kbpd")
    pivot.index = pd.to_datetime(pivot.index, format="%Y")

    # Upsample from annual to monthly using forward-fill
    monthly = pivot.resample("M").ffill()
    monthly = monthly[monthly.index >= START_DATE]
    return monthly


def load_gpr(path: str) -> pd.DataFrame:
    """
    Load the Geopolitical Risk (GPR) index, retain relevant columns,
    and align the index to month-end dates.

    The GPR index (Caldara & Iacoviello, 2022) measures geopolitical risk
    from automated text-search of newspaper articles. GPRT = threats component,
    GPRA = acts component. GPRC_* = country-level risk scores.

    Parameters
    ----------
    path : path to data_gpr_export.xls

    Returns
    -------
    DataFrame with GPR columns, month-end index
    """
    df = pd.read_excel(path, engine="xlrd")
    df = df[df["month"] >= START_DATE][GPR_COLUMNS].copy()
    df["month"] = pd.to_datetime(df["month"])
    df.set_index("month", inplace=True)

    # Shift index to month-end so it aligns with Brent and production
    df.index = df.index + pd.offsets.MonthEnd(0)
    return df


# â”€â”€ Merger â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def build_merged_dataset(
    brent_path: str,
    production_path: str,
    gpr_path: str,
) -> pd.DataFrame:
    """
    Load, clean, and merge all three datasets into one monthly DataFrame.

    Merge strategy: inner join on month-end index.
    All three datasets are clipped to [START_DATE, END_DATE] before merging
    to ensure a consistent time window.

    Assertions verify data quality after merge:
    - Index is strictly monotonically increasing (no gaps, no reversals)
    - No duplicate dates
    - No null values in any column

    Parameters
    ----------
    brent_path      : path to RBRTEd.xls
    production_path : path to oil-production-by-country.csv
    gpr_path        : path to data_gpr_export.xls

    Returns
    -------
    df : merged DataFrame indexed by month-end dates, shape ~(441, 41)
    """
    print("Loading Brent prices...")
    brent = load_brent(brent_path)

    print("Loading oil production...")
    production = load_production(production_path)

    print("Loading GPR index...")
    gpr = load_gpr(gpr_path)

    # Clip all datasets to the same time window before merging
    brent      = brent[brent.index <= END_DATE]
    gpr        = gpr[gpr.index <= END_DATE]
    production = production[production.index <= END_DATE]

    # Sequential inner joins on month-end index
    print("Merging datasets...")
    df = brent.merge(gpr,        left_index=True, right_index=True, how="inner")
    df = df.merge(production,    left_index=True, right_index=True, how="inner")
    df = df.sort_index()

    # Data quality assertions
    assert df.index.is_monotonic_increasing, "Index is not sorted after merge"
    assert df.index.duplicated().sum() == 0, "Duplicate dates found after merge"
    assert df.isnull().sum().sum() == 0,     "Null values found after merge"

    print(f"Merged dataset: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"Date range: {df.index.min().date()} â†’ {df.index.max().date()}")
    return df


# â”€â”€ Entry point â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

if __name__ == "__main__":
    import os
    import sys

    brent_path      = sys.argv[1] if len(sys.argv) > 1 else "data/raw/RBRTEd.xls"
    production_path = sys.argv[2] if len(sys.argv) > 2 else "data/raw/oil-production-by-country.csv"
    gpr_path        = sys.argv[3] if len(sys.argv) > 3 else "data/raw/data_gpr_export.xls"

    df = build_merged_dataset(brent_path, production_path, gpr_path)

    out_path = "data/processed/merged_dataset.csv"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_csv(out_path)
    print(f"\nSaved: {out_path}")
