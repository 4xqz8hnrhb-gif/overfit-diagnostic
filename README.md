# Overfit Diagnostic

A local, no-nonsense tool that tells you whether a trading-strategy backtest's Sharpe is **real edge or just overfitting** — before you risk real capital.

Most great-looking backtests are luck or curve-fitting. This runs the standard rigorous checks and gives you a plain-English verdict plus a PDF report.

## What it does
- **Monte Carlo permutation test** — how likely your Sharpe is pure chance
- **Bootstrap confidence intervals** + equity confidence cone
- **In-sample vs out-of-sample decay**
- **Deflated Sharpe Ratio** & **Probability of Backtest Overfitting (PBO / CSCV)** — methods from Bailey & López de Prado

Outputs a PDF report, charts, and a `summary.json`.

> It does not trade, upload, submit, or give investment advice. All computation is local.

## Example
Run on a sample strategy (Sharpe 0.49), the tool flags it as **likely overfit**:
permutation p = 0.19 · PBO = 53% · OOS decay = -155% · Deflated Sharpe confidence = 15%.

![permutation test](examples/02_permutation.png)

## Install
```
pip install -r requirements.txt
```
Requires Python 3.10+ (numpy, pandas, scipy, matplotlib, reportlab).

## Usage
Input is a CSV of daily returns (`date,strategy`):
```
python overfit_diagnostic.py --input your_returns.csv --returns-col strategy --output-dir output
```
Try it on a generated sample:
```
python make_sample.py
python overfit_diagnostic.py --input sample/sample_strategy_returns.csv --returns-col strategy --output-dir output
```
If your CSV has multiple return columns (strategy variants), PBO/CSCV runs across them; with a single column it reports a clearly-labeled OOS-decay proxy.

## Why
A high Sharpe means nothing if it doesn't survive out-of-sample. These are the checks that separate skill from luck.

## References
- Bailey & López de Prado, *The Deflated Sharpe Ratio* (2014)
- Bailey, Borwein, López de Prado & Zhu, *The Probability of Backtest Overfitting* (2017)

## License
MIT
