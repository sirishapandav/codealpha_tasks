# CodeAlpha Internship — Task 2: Unemployment Analysis with Python

## 1. Project Title
Unemployment Analysis with Python — Understanding unemployment trends,
regional differences, and the impact of COVID-19 across Indian states.

## 2. Project Objective
Analyze real unemployment data from India to uncover meaningful patterns:
how unemployment changed over time, how it differs across states,
how the COVID-19 lockdown affected employment, and how Rural and Urban
areas compare. This is a pure data analysis project — no machine learning
or predictive modeling is used.

## 3. Dataset Description
The dataset (`data/Unemployment in India.csv`) contains monthly
unemployment observations across Indian states/regions from **May 2019
to June 2020**.

| Column | Description |
|---|---|
| Region | State/region in India |
| Date | Date of observation |
| Frequency | Measurement frequency (Monthly) |
| Estimated Unemployment Rate (%) | Percentage of unemployed people |
| Estimated Employed | Estimated number of employed people |
| Estimated Labour Participation Rate (%) | Percentage of eligible people in the labour force |
| Area | Rural or Urban |

The raw file contains 768 rows, including 28 fully blank rows and column
headers with extra leading spaces — both are handled during cleaning
(in memory only; the original file is never altered).

## 4. Technologies Used
- Python 3
- pandas — data loading, cleaning, and analysis
- matplotlib — visualizations
- seaborn — chart styling

## 5. Analysis Performed
- Data cleaning: stripped column name/whitespace issues, removed empty
  rows, converted `Date` to proper datetime, sorted chronologically
- Overall unemployment trend over the full time period
- Regional comparison: average unemployment rate per state
- COVID-19 impact: unemployment before vs. during the lockdown
  (using 25 March 2020, India's official lockdown start date, as the
  split point — a date that falls within the dataset's own range)
- Rural vs. Urban comparison, overall and during COVID-19
- Monthly/seasonal pattern across calendar months

## 6. Visualizations Created
All saved in `visualizations/`:
1. `1_overall_trend.png` — national average unemployment rate over time
2. `2_regional_comparison.png` — average unemployment rate by region
3. `3_covid_comparison.png` — before vs. during COVID-19
4. `4_rural_vs_urban.png` — Rural vs. Urban average unemployment
5. `5_monthly_pattern.png` — average unemployment rate by calendar month

## 7. Key Findings
- **Overall:** Average unemployment rate across all records is **11.79%**
  (ranging from 0% to a peak of 76.74% in one region/month).
- **COVID-19 impact:** Unemployment jumped from an average of **9.51%**
  before the lockdown to **17.77%** during it — an increase of **+8.26
  percentage points (+86.9%)**, clearly visible as a sharp spike in
  April–May 2020 before beginning to recover by June 2020.
- **Regional differences:** **Tripura** had the highest average
  unemployment rate (28.35%), while **Meghalaya** had the lowest (4.80%),
  showing unemployment is unevenly distributed across states.
- **Rural vs. Urban:** Urban areas had a higher average unemployment rate
  (13.17%) than Rural areas (10.32%) overall, and this gap persisted
  during COVID-19 (Urban 19.28% vs. Rural 16.18%).
- **Monthly pattern:** Unemployment rates vary by calendar month, with
  the clearest spike coinciding with the 2020 lockdown months rather than
  a purely seasonal effect.

## 8. How to Run the Project
1. Make sure `unemployment_analysis.py` and the `data/` folder (containing
   `Unemployment in India.csv`) are in the same project folder.
2. Install dependencies:
   ```bash
   pip install pandas matplotlib seaborn
   ```
3. Run the script (from VS Code terminal or any terminal, inside the
   project folder):
   ```bash
   python unemployment_analysis.py
   ```
4. The script will print each analysis step to the console and save 5
   charts into the `visualizations/` folder.

## 9. Conclusion
This analysis shows that India's unemployment rate rose sharply during
the COVID-19 lockdown period captured in this dataset, with Urban areas
and certain states (like Tripura) affected more severely than others.
The data supports a clear, evidence-based narrative of the pandemic's
disruptive effect on the labour market, while also highlighting that
unemployment patterns vary meaningfully by region and by Rural/Urban
classification even outside the lockdown period.

---
*Submitted as part of the CodeAlpha Data Science Internship — Task 2.*
