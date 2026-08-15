"""
CodeAlpha Internship - Task 2: Unemployment Analysis with Python
==================================================================
Goal: Analyze unemployment data across Indian states/regions to understand
trends over time, regional differences, the impact of the COVID-19
lockdown, and how Rural vs Urban unemployment compares.

This is a DATA ANALYSIS project (no machine learning / no predictions).
Every step prints clearly labeled output and explains what it is doing.
"""

# ---------------------------------------------------------------------------
# STEP 1: Importing libraries
# ---------------------------------------------------------------------------
# pandas    -> load, clean, and analyze the tabular data
# matplotlib.pyplot -> create charts
# seaborn   -> nicer statistical charts, built on top of matplotlib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# A clean, readable default style for all charts in this project
sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (10, 5)

print("=" * 65)
print("STEP 1: Libraries imported successfully")
print("=" * 65)

# ---------------------------------------------------------------------------
# STEP 2: Loading the dataset
# ---------------------------------------------------------------------------
# We read the exact CSV file provided for this task. We only ever READ this
# file - we never write back to it, so the original data is never modified.
# NOTE: The file is kept in the same project folder (inside "data/").
DATA_PATH = "Unemployment in India.csv"
df = pd.read_csv(DATA_PATH)

print("\n" + "=" * 65)
print("STEP 2: Dataset loaded")
print("=" * 65)
print(f"\nLoaded '{DATA_PATH}' successfully.")

# ---------------------------------------------------------------------------
# STEP 3: First look at the dataset
# ---------------------------------------------------------------------------
print("\n" + "=" * 65)
print("STEP 3: First look at the dataset")
print("=" * 65)

print("\nFirst 5 rows:")
print(df.head())

print("\nLast 5 rows:")
print(df.tail())

# ---------------------------------------------------------------------------
# STEP 4: Understanding the dataset
# ---------------------------------------------------------------------------
print("\n" + "=" * 65)
print("STEP 4: Understanding the dataset")
print("=" * 65)

# .shape gives us (number_of_rows, number_of_columns)
print(f"\nDataset shape (rows, columns): {df.shape}")

# Raw column names as they exist in the CSV (notice some have leading spaces -
# this is common in real-world CSV files and will be fixed in the cleaning step)
print(f"\nRaw column names: {list(df.columns)}")

print("\nData types of each column:")
print(df.dtypes)

print("\nMissing values in each column (before cleaning):")
print(df.isnull().sum())

# ---------------------------------------------------------------------------
# STEP 5: Data cleaning
# ---------------------------------------------------------------------------
# All cleaning below happens on the in-memory DataFrame `df` only.
# The original CSV file on disk is NEVER modified, overwritten, or renamed.
print("\n" + "=" * 65)
print("STEP 5: Data cleaning")
print("=" * 65)

# 5a. Clean column names: the raw CSV has extra spaces around some headers
# (e.g. " Date" instead of "Date"). We strip these so columns are easy to
# reference in code. This only changes the DataFrame in memory.
df.columns = [col.strip() for col in df.columns]
print(f"\nCleaned column names: {list(df.columns)}")

# 5b. Strip extra whitespace from text values (Region, Area, Frequency etc.)
# Real-world CSVs often have stray spaces like "Rural " or " Monthly".
text_columns = df.select_dtypes(include="object").columns
for col in text_columns:
    df[col] = df[col].astype(str).str.strip()

# 5c. Drop fully-empty rows. This dataset contains some rows where every
# column is blank (likely formatting artifacts from the original export).
# These rows carry no information, so we remove them rather than guessing
# values for them.
rows_before = df.shape[0]
df = df.dropna(how="all")
rows_after = df.shape[0]
print(f"\nRemoved {rows_before - rows_after} completely empty rows.")
print(f"Remaining rows after cleaning: {rows_after}")

print("\nMissing values in each column (after cleaning):")
print(df.isnull().sum())

# 5d. Convert the Date column into a proper datetime format.
# The dates in this CSV are stored as text like "31-05-2019" (DD-MM-YYYY).
# Converting to datetime lets us sort chronologically and extract the month/year.
df["Date"] = pd.to_datetime(df["Date"], format="%d-%m-%Y", errors="coerce")

# Sort the data chronologically - important for trend analysis.
df = df.sort_values("Date").reset_index(drop=True)

# Extract Year and Month as separate helper columns - useful for grouping.
df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month_name()

print(f"\nDate column converted to datetime.")
print(f"Data covers the period: {df['Date'].min().date()} to {df['Date'].max().date()}")

# ---------------------------------------------------------------------------
# STEP 6: Overall unemployment analysis
# ---------------------------------------------------------------------------
print("\n" + "=" * 65)
print("STEP 6: Overall unemployment analysis")
print("=" * 65)

# Average unemployment rate across the entire dataset
overall_avg = df["Estimated Unemployment Rate (%)"].mean()
overall_max = df["Estimated Unemployment Rate (%)"].max()
overall_min = df["Estimated Unemployment Rate (%)"].min()

print(f"\nOverall average unemployment rate: {overall_avg:.2f}%")
print(f"Highest unemployment rate recorded: {overall_max:.2f}%")
print(f"Lowest unemployment rate recorded:  {overall_min:.2f}%")

# Find the exact row(s) where the highest unemployment rate occurred
peak_row = df.loc[df["Estimated Unemployment Rate (%)"].idxmax()]
print(f"\nPeak unemployment occurred in {peak_row['Region']} ({peak_row['Area']}) "
      f"on {peak_row['Date'].date()} at {peak_row['Estimated Unemployment Rate (%)']:.2f}%")

# National monthly average trend (grouping all regions together by date)
monthly_trend = df.groupby("Date")["Estimated Unemployment Rate (%)"].mean()

print("\nNational average unemployment rate by month (first 5 months shown):")
print(monthly_trend.head())

# ---------------------------------------------------------------------------
# STEP 7: Regional analysis
# ---------------------------------------------------------------------------
print("\n" + "=" * 65)
print("STEP 7: Regional analysis")
print("=" * 65)

# Average unemployment rate per region, sorted from highest to lowest
regional_avg = (
    df.groupby("Region")["Estimated Unemployment Rate (%)"]
    .mean()
    .sort_values(ascending=False)
)

print("\nAverage unemployment rate by region (highest to lowest):")
print(regional_avg)

print(f"\nRegion with the HIGHEST average unemployment rate: "
      f"{regional_avg.index[0]} ({regional_avg.iloc[0]:.2f}%)")
print(f"Region with the LOWEST average unemployment rate: "
      f"{regional_avg.index[-1]} ({regional_avg.iloc[-1]:.2f}%)")

# ---------------------------------------------------------------------------
# STEP 8: COVID-19 impact analysis
# ---------------------------------------------------------------------------
# India's nationwide COVID-19 lockdown began on 25 March 2020. Based on the
# dates actually present in this dataset (May 2019 - June 2020), we define:
#   Pre-COVID period  -> before 2020-03-25
#   COVID/lockdown period -> from 2020-03-25 onward (all dates available)
print("\n" + "=" * 65)
print("STEP 8: COVID-19 impact analysis")
print("=" * 65)

covid_start = pd.Timestamp("2020-03-25")

pre_covid = df[df["Date"] < covid_start]
during_covid = df[df["Date"] >= covid_start]

pre_covid_avg = pre_covid["Estimated Unemployment Rate (%)"].mean()
during_covid_avg = during_covid["Estimated Unemployment Rate (%)"].mean()
change = during_covid_avg - pre_covid_avg
pct_change = (change / pre_covid_avg) * 100

print(f"\nPre-COVID period: {pre_covid['Date'].min().date()} to {pre_covid['Date'].max().date()}"
      f"  ({len(pre_covid)} records)")
print(f"COVID/lockdown period: {during_covid['Date'].min().date()} to {during_covid['Date'].max().date()}"
      f"  ({len(during_covid)} records)")

print(f"\nAverage unemployment rate BEFORE COVID-19: {pre_covid_avg:.2f}%")
print(f"Average unemployment rate DURING COVID-19:  {during_covid_avg:.2f}%")
print(f"Change: {change:+.2f} percentage points ({pct_change:+.1f}% relative change)")

# ---------------------------------------------------------------------------
# STEP 9: Rural vs Urban analysis
# ---------------------------------------------------------------------------
print("\n" + "=" * 65)
print("STEP 9: Rural vs Urban analysis")
print("=" * 65)

area_avg = df.groupby("Area")["Estimated Unemployment Rate (%)"].mean()
print("\nAverage unemployment rate by area:")
print(area_avg)

# Rural vs Urban specifically during the COVID period, to see if one area
# was affected more than the other.
area_covid = (
    during_covid.groupby("Area")["Estimated Unemployment Rate (%)"].mean()
)
print("\nAverage unemployment rate by area DURING the COVID period:")
print(area_covid)

# ---------------------------------------------------------------------------
# STEP 10: Visualizations
# ---------------------------------------------------------------------------
print("\n" + "=" * 65)
print("STEP 10: Creating visualizations")
print("=" * 65)

import os
os.makedirs("visualizations", exist_ok=True)

# --- Chart 1: Overall unemployment trend over time ---
plt.figure()
monthly_trend.plot(marker="o", color="#1D9E75")
plt.axvline(covid_start, color="#D85A30", linestyle="--", label="COVID-19 lockdown start")
plt.title("National average unemployment rate over time")
plt.xlabel("Date")
plt.ylabel("Estimated unemployment rate (%)")
plt.legend()
plt.tight_layout()
plt.savefig("visualizations/1_overall_trend.png", dpi=120)
plt.close()
print("\nSaved: visualizations/1_overall_trend.png")

# --- Chart 2: Average unemployment rate by region ---
plt.figure(figsize=(10, 8))
regional_avg.sort_values().plot(kind="barh", color="#378ADD")
plt.title("Average unemployment rate by region")
plt.xlabel("Average unemployment rate (%)")
plt.ylabel("Region")
plt.tight_layout()
plt.savefig("visualizations/2_regional_comparison.png", dpi=120)
plt.close()
print("Saved: visualizations/2_regional_comparison.png")

# --- Chart 3: COVID-19 period comparison ---
plt.figure()
covid_comparison = pd.Series(
    {"Before COVID-19": pre_covid_avg, "During COVID-19": during_covid_avg}
)
covid_comparison.plot(kind="bar", color=["#1D9E75", "#D85A30"])
plt.title("Unemployment rate: before vs during COVID-19")
plt.ylabel("Average unemployment rate (%)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("visualizations/3_covid_comparison.png", dpi=120)
plt.close()
print("Saved: visualizations/3_covid_comparison.png")

# --- Chart 4: Rural vs Urban comparison ---
plt.figure()
area_avg.plot(kind="bar", color=["#BA7517", "#534AB7"])
plt.title("Average unemployment rate: Rural vs Urban")
plt.ylabel("Average unemployment rate (%)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("visualizations/4_rural_vs_urban.png", dpi=120)
plt.close()
print("Saved: visualizations/4_rural_vs_urban.png")

# --- Chart 5: Monthly seasonal pattern (averaged across all regions/years) ---
month_order = ["January", "February", "March", "April", "May", "June",
               "July", "August", "September", "October", "November", "December"]
monthly_pattern = (
    df.groupby("Month")["Estimated Unemployment Rate (%)"]
    .mean()
    .reindex(month_order)
    .dropna()
)
plt.figure()
monthly_pattern.plot(kind="line", marker="o", color="#993C1D")
plt.title("Average unemployment rate by calendar month")
plt.xlabel("Month")
plt.ylabel("Average unemployment rate (%)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("visualizations/5_monthly_pattern.png", dpi=120)
plt.close()
print("Saved: visualizations/5_monthly_pattern.png")

# ---------------------------------------------------------------------------
# STEP 11: Key findings and conclusion
# ---------------------------------------------------------------------------
print("\n" + "=" * 65)
print("STEP 11: Key findings and conclusion")
print("=" * 65)

highest_region = regional_avg.index[0]
lowest_region = regional_avg.index[-1]
higher_area = area_avg.idxmax()

print(f"""
Summary of findings from the dataset:

1. Overall unemployment: The average estimated unemployment rate across
   all records is {overall_avg:.2f}%, ranging from {overall_min:.2f}% to
   {overall_max:.2f}%.

2. Regional differences: {highest_region} has the highest average
   unemployment rate ({regional_avg.iloc[0]:.2f}%), while {lowest_region}
   has the lowest ({regional_avg.iloc[-1]:.2f}%). This shows unemployment
   is not evenly distributed across India's states.

3. COVID-19 impact: Average unemployment rose from {pre_covid_avg:.2f}%
   before the lockdown (25 March 2020) to {during_covid_avg:.2f}% during
   the lockdown period covered by this dataset - an increase of
   {change:+.2f} percentage points ({pct_change:+.1f}% relative change).
   This is a clear, data-backed signal of the lockdown's disruptive effect
   on employment.

4. Rural vs Urban: {higher_area} areas show a higher average unemployment
   rate ({area_avg.max():.2f}%) compared to {area_avg.idxmin()}
   ({area_avg.min():.2f}%) over the full period covered by the dataset.

5. Seasonal/monthly pattern: Unemployment rates vary across calendar
   months (see visualizations/5_monthly_pattern.png), which may reflect a
   mix of seasonal labour market cycles and the COVID-19 disruption
   overlapping with certain months in 2020.

All five charts have been saved in the 'visualizations/' folder for
reference. The original 'Unemployment in India.csv' file was not modified
at any point in this analysis.
""")
