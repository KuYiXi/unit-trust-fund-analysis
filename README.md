# Unit Trust Fund Research and Screening

Personal quantitative investment research | Python, pandas, NumPy, Matplotlib and Jupyter | July 2026

## Research question

How can a systematic multi-criteria screen compare unit trust funds against peers, without ranking unlike risk categories together? This project studies Public Mutual's 2016–2025 calendar-year fund returns using an extracted workbook for the full universe and a separate PUBLIC e-series subset.

## Explore the research

- [Data preparation notebook](%281e%29%20Public%20Mutual%20Fund%20data.ipynb)
- [Full Public Mutual screening notebook](%282e%29%20Analysis%20of%20Public%20Mutual%20Fund.ipynb)
- [PUBLIC e-series screening notebook](%282e%29%20Analysis%20of%20Public%20e-series%20fund.ipynb)
- [Full reproducible source and data archive](unit-trust-fund-analysis-source.zip) (extract first; retains the original directory structure and all scripts, tables and figures)
- [Annual-return source workbook](Public%20Mutual%20Fund%2010Y%20data.xlsx) and [e-series composition workbook](Public%20e-series%20composition.xlsx)
- [Full category results](public_mutual_fund_category_summary_2e.csv) and [e-series category results](public_e_series_fund_category_summary_2e.csv)

## Methodology

The pipeline extracts the annual return data, converts missing N.D observations to missing values, calculates geometric average returns, volatility, downside deviation, consistency and annual-return drawdown proxies, then ranks funds within their own category. The composite uses 30% geometric average return, 20% risk-adjusted return, 20% downside protection, 15% consistency, 10% volatility control and 5% data completeness. The full universe requires at least seven valid annual observations for shortlisting; the e-series subset requires at least three.

## Selected historical results

The supplied workbook contains 169 funds; 131 satisfy the full-universe minimum history rule. The e-series subset contains 25 funds, of which 23 qualify.

| Universe | Category | Funds | Eligible | Average geometric return | Average annual volatility |
|---|---|---:|---:|---:|---:|
| Full | Equity | 106 | 79 | 5.28% | 13.39% |
| Full | Bond | 24 | 21 | 3.96% | 2.31% |
| Full | Money market | 8 | 7 | 2.88% | 0.68% |
| E-series | Equity | 12 | 11 | 7.35% | 18.39% |
| E-series | Bond | 3 | 3 | 2.97% | 1.91% |

These values are averages of individual funds' historical metrics, not portfolio performance. Awards are compared as descriptive group differences; they are not treated as proof of future outperformance.

![Full universe: historic risk and return](public_mutual_fund_risk_return_2e.png)

![PUBLIC e-series: historic risk and return](public_e_series_fund_risk_return_2e.png)

## Reproduce

Download and extract the source ZIP. From the extracted source directory:

```sh
python -m pip install -r requirements.txt
python "jupyter/(1e) Public Mutual Fund data/public_mutual_fund_data.py"
python "jupyter/(2e) Analysis of Public Mutual Fund/public_mutual_fund_analysis_2e.py"
python "jupyter/(2e) Analysis of Public e-series fund/public_e_series_fund_analysis_2e.py"
```

The three notebooks should be opened from their respective folders. Generated outputs are included. Individual root-level copies on GitHub are for convenient reading and inspection; use the ZIP's nested structure to run the original code. The e-series composition workbook is a supplementary reference, not an input to the scoring pipeline.

## Data and limitations

The figures are taken from the user-provided public fund information workbooks, not downloaded from a live API. The annual-return worksheet spans 2016–2025; project results were generated July 23, 2026. The workbooks have not been independently reconciled against issuer factsheets. Annual-only data cannot measure true intra-year drawdowns or daily volatility, and histories differ between funds. Category-conditional scoring, sample selection, historical coverage and chosen weights affect ranks. No regime/subperiod split was carried out, and no forecast or investment recommendation is claimed.

This is personal research developed with AI-assisted coding and is not an official Public Mutual publication. Past performance is not indicative of future returns.
