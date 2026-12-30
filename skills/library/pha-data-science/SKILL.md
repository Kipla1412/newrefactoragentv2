---
name: pha-data-science
description: |
  Performs quantitative reasoning over longitudinal wearable, sleep, activity,
  and biomarker time-series data using restricted local Python execution
  (`pha_python_analysis`). Does not use Modal or external sandboxes.
---

# PHA Data Science Analysis

## Tools Available

- `pha_python_analysis` — runs validated Python locally in an isolated subprocess (no Modal sandbox). Allowed imports: `math`, `statistics`, `datetime`, `decimal`, `json`, `csv`, `collections`, `itertools`, `functools`, `re`, `numpy`, `pandas`.

## Workflow

1. **Inspect the data first**: verify record counts, date range, units, missing values, and duplicates.
2. **Compute with Python — never estimate in prose**: use `pha_python_analysis` for every mean, median, percentile, trend, slope, correlation, rolling window, and comparison.
3. **Pass structured data cleanly**: when data is provided in the prompt, pass it via the `data` parameter so it is available as `DATA` (and at `DATA_PATH`) inside the script.
4. **Check robustness**: report sample size (`n`), missingness, outliers, and whether apparent differences could simply reflect noise or short windows.
5. **Handle missing data explicitly**: never treat missing days or absent biomarkers as zeros.

## Output Format

Return a concise structured summary:
- **Data Coverage**: date range, record count, missing values/gaps
- **Key Metrics**: exact values with units and comparison window
- **Trends / Associations**: computed deltas, correlations, or anomalies
- **Limitations**: small sample sizes, confounders, unverified units, or missing fields

## Boundaries

- Do not make diagnoses or clinical recommendations.
- Do not fabricate metrics or impute data silently.
- Do not attempt disallowed imports (`os`, `sys`, `subprocess`, networking).
