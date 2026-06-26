"""Overfit Diagnostic v1.

Local-only strategy return diagnostics:
- Monte Carlo permutation test
- Bootstrap Sharpe/return confidence intervals and equity cone
- Time-series IS/OOS split decay
- Deflated Sharpe
- PBO / PBO proxy
- PDF report with charts and conclusions

This tool does not submit, trade, upload, or provide investment advice.
"""
from __future__ import annotations

import argparse
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

TRADING_DAYS = 252
RNG_SEED = 20260625


@dataclass
class Metrics:
    n_days: int
    annual_return: float
    annual_vol: float
    sharpe: float
    max_drawdown: float
    total_return: float
    skew: float
    kurtosis: float


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def load_returns(csv_path: Path, returns_col: str | None = None) -> tuple[pd.Series, pd.DataFrame]:
    df = pd.read_csv(csv_path)
    if df.empty:
        raise ValueError("CSV is empty")

    date_col = None
    for candidate in ("date", "Date", "timestamp", "time"):
        if candidate in df.columns:
            date_col = candidate
            break
    if date_col:
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        df = df.sort_values(date_col)

    numeric = df.select_dtypes(include=[np.number]).copy()
    if numeric.empty:
        raise ValueError("CSV needs at least one numeric daily returns column")

    if returns_col:
        if returns_col not in df.columns:
            raise ValueError(f"returns column not found: {returns_col}")
        returns = pd.to_numeric(df[returns_col], errors="coerce")
    else:
        preferred = [c for c in numeric.columns if c.lower() in ("return", "returns", "daily_return", "strategy")]
        returns = numeric[preferred[0] if preferred else numeric.columns[0]]

    returns = pd.Series(returns, name="strategy_return").replace([np.inf, -np.inf], np.nan).dropna()
    if returns.empty:
        raise ValueError("returns column has no valid numeric values")
    return returns.astype(float), numeric.loc[returns.index].astype(float)


def compute_metrics(r: pd.Series) -> Metrics:
    arr = np.asarray(r, dtype=float)
    n = len(arr)
    equity = np.cumprod(1.0 + arr)
    total = float(equity[-1] - 1.0)
    ann_return = float(equity[-1] ** (TRADING_DAYS / n) - 1.0) if n > 0 and equity[-1] > 0 else float("nan")
    ann_vol = float(np.std(arr, ddof=1) * math.sqrt(TRADING_DAYS)) if n > 1 else float("nan")
    sharpe = float(np.mean(arr) / np.std(arr, ddof=1) * math.sqrt(TRADING_DAYS)) if np.std(arr, ddof=1) > 0 else float("nan")
    running_max = np.maximum.accumulate(equity)
    dd = equity / running_max - 1.0
    return Metrics(
        n_days=n,
        annual_return=ann_return,
        annual_vol=ann_vol,
        sharpe=sharpe,
        max_drawdown=float(dd.min()),
        total_return=total,
        skew=float(stats.skew(arr, bias=False)) if n > 2 else float("nan"),
        kurtosis=float(stats.kurtosis(arr, fisher=False, bias=False)) if n > 3 else float("nan"),
    )


def permutation_test(r: pd.Series, n_perm: int, rng: np.random.Generator) -> dict:
    """Permutation test against random timing of long/flat exposure.

    Plain shuffling preserves mean and volatility exactly, making Sharpe unchanged.
    For a single return stream, v1 uses sign-flip permutations around zero, which
    tests whether the observed directional edge is larger than random signs.
    """
    arr = np.asarray(r, dtype=float)
    original = compute_metrics(r).sharpe
    null = np.empty(n_perm)
    centered = arr - np.mean(arr)
    for i in range(n_perm):
        signs = rng.choice([-1.0, 1.0], size=len(centered))
        sample = centered * signs
        null[i] = compute_metrics(pd.Series(sample)).sharpe
    percentile = float((null <= original).mean())
    p_value = float((np.sum(null >= original) + 1) / (n_perm + 1))
    return {"original_sharpe": original, "null": null, "percentile": percentile, "p_value": p_value}


def bootstrap_ci(r: pd.Series, n_boot: int, rng: np.random.Generator) -> dict:
    arr = np.asarray(r, dtype=float)
    n = len(arr)
    sharpes = np.empty(n_boot)
    ann_returns = np.empty(n_boot)
    equity_paths = np.empty((n_boot, n))
    block = max(5, int(math.sqrt(n)))
    for i in range(n_boot):
        chunks = []
        while sum(len(c) for c in chunks) < n:
            start = int(rng.integers(0, max(1, n - block + 1)))
            chunks.append(arr[start:start + block])
        sample = np.concatenate(chunks)[:n]
        m = compute_metrics(pd.Series(sample))
        sharpes[i] = m.sharpe
        ann_returns[i] = m.annual_return
        equity_paths[i] = np.cumprod(1.0 + sample)
    return {
        "sharpe_ci": tuple(np.percentile(sharpes, [2.5, 50, 97.5])),
        "annual_return_ci": tuple(np.percentile(ann_returns, [2.5, 50, 97.5])),
        "equity_paths": equity_paths,
        "sharpes": sharpes,
        "annual_returns": ann_returns,
    }


def is_oos_split(r: pd.Series, split: float) -> dict:
    n = len(r)
    cut = int(n * split)
    cut = min(max(cut, 20), n - 20)
    is_r = r.iloc[:cut]
    oos_r = r.iloc[cut:]
    is_m = compute_metrics(is_r)
    oos_m = compute_metrics(oos_r)
    decay = float((oos_m.sharpe - is_m.sharpe) / abs(is_m.sharpe)) if is_m.sharpe and not np.isnan(is_m.sharpe) else float("nan")
    return {"cut": cut, "is": is_m, "oos": oos_m, "decay": decay}


def deflated_sharpe(r: pd.Series, trials: int) -> dict:
    arr = np.asarray(r, dtype=float)
    n = len(arr)
    daily_mean = float(np.mean(arr))
    daily_std = float(np.std(arr, ddof=1))
    daily_sr = daily_mean / daily_std if daily_std > 0 else float("nan")
    skew = float(stats.skew(arr, bias=False)) if n > 2 else 0.0
    kurt = float(stats.kurtosis(arr, fisher=False, bias=False)) if n > 3 else 3.0
    trials = max(1, int(trials))
    gamma = 0.5772156649
    var_sr = max(1e-12, (1 - skew * daily_sr + ((kurt - 1) / 4.0) * daily_sr**2) / max(1, n - 1))
    if trials == 1:
        expected_max = 0.0
    else:
        expected_max = math.sqrt(var_sr) * (
            (1 - gamma) * stats.norm.ppf(1 - 1 / trials)
            + gamma * stats.norm.ppf(1 - 1 / (trials * math.e))
        )
    z = (daily_sr - expected_max) / math.sqrt(var_sr)
    probability = float(stats.norm.cdf(z))
    return {
        "daily_sr": daily_sr,
        "annual_sharpe": daily_sr * math.sqrt(TRADING_DAYS),
        "assumed_trials": trials,
        "expected_max_daily_sr": expected_max,
        "deflated_sharpe_probability": probability,
        "z": float(z),
    }


def pbo_cscv(returns_matrix: pd.DataFrame, folds: int = 8) -> dict:
    """Combinatorially symmetric cross-validation PBO for multiple variants.

    If only one return column is available, returns a stability proxy instead,
    because true PBO needs a family of tried strategies or parameter variants.
    """
    matrix = returns_matrix.replace([np.inf, -np.inf], np.nan).dropna(axis=0, how="any")
    numeric_cols = [c for c in matrix.columns if matrix[c].std(ddof=1) > 0]
    matrix = matrix[numeric_cols]
    if matrix.shape[1] < 2:
        r = matrix.iloc[:, 0] if matrix.shape[1] == 1 else pd.Series(dtype=float)
        split = is_oos_split(r, 0.7) if len(r) >= 40 else None
        proxy = float(max(0.0, min(1.0, -split["decay"]))) if split and not np.isnan(split["decay"]) else float("nan")
        return {
            "mode": "single_strategy_proxy",
            "pbo": proxy,
            "n_variants": int(matrix.shape[1]),
            "note": "True PBO needs multiple strategy variants; this is an OOS decay proxy.",
            "lambdas": np.array([]),
        }

    n = len(matrix)
    folds = min(folds, max(4, n // 30))
    folds = folds if folds % 2 == 0 else folds - 1
    folds = max(4, folds)
    fold_ids = np.array_split(np.arange(n), folds)
    combos = []
    from itertools import combinations

    for train_fold_idx in combinations(range(folds), folds // 2):
        train_idx = np.concatenate([fold_ids[i] for i in train_fold_idx])
        test_fold_idx = [i for i in range(folds) if i not in train_fold_idx]
        test_idx = np.concatenate([fold_ids[i] for i in test_fold_idx])
        train_perf = matrix.iloc[train_idx].apply(lambda x: compute_metrics(x).sharpe)
        test_perf = matrix.iloc[test_idx].apply(lambda x: compute_metrics(x).sharpe)
        best = train_perf.idxmax()
        rank = test_perf.rank(method="average", pct=True)[best]
        rank = min(max(float(rank), 1e-6), 1 - 1e-6)
        lam = math.log(rank / (1 - rank))
        combos.append(lam)
    lambdas = np.array(combos, dtype=float)
    pbo = float(np.mean(lambdas < 0)) if lambdas.size else float("nan")
    return {
        "mode": "cscv",
        "pbo": pbo,
        "n_variants": int(matrix.shape[1]),
        "note": "CSCV PBO over numeric return columns in the CSV.",
        "lambdas": lambdas,
    }


def conclusion_text(metrics: Metrics, perm: dict, split: dict, dsr: dict, pbo: dict) -> str:
    flags = 0
    if perm["p_value"] > 0.05:
        flags += 1
    if split["decay"] < -0.5:
        flags += 1
    if dsr["deflated_sharpe_probability"] < 0.8:
        flags += 1
    if not np.isnan(pbo["pbo"]) and pbo["pbo"] > 0.2:
        flags += 1
    if flags == 0:
        verdict = "Low overfit warning in this diagnostic set."
    elif flags <= 2:
        verdict = "Moderate overfit warning. Treat the backtest as fragile until tested on fresh data."
    else:
        verdict = "High overfit warning. The headline backtest is likely luck, selection, or parameter mining."
    return (
        f"{verdict} Observed Sharpe is {metrics.sharpe:.2f}. "
        f"Permutation p-value is {perm['p_value']:.3f}; OOS Sharpe decay is {split['decay']:.1%}; "
        f"Deflated Sharpe confidence is {dsr['deflated_sharpe_probability']:.1%}; "
        f"PBO estimate is {pbo['pbo']:.1%} ({pbo['mode']})."
    )


def plot_equity(r: pd.Series, out: Path) -> None:
    equity = np.cumprod(1 + np.asarray(r))
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(equity, color="#1f77b4", linewidth=1.8)
    ax.set_title("Observed Equity Curve")
    ax.set_xlabel("Trading day")
    ax.set_ylabel("Growth of $1")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def plot_permutation(perm: dict, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(perm["null"], bins=50, color="#8aa6c1", edgecolor="white")
    ax.axvline(perm["original_sharpe"], color="#c0392b", linewidth=2, label="Observed")
    ax.set_title("Monte Carlo Sign-Permutation Null Sharpe")
    ax.set_xlabel("Annualized Sharpe")
    ax.set_ylabel("Count")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def plot_bootstrap_cone(r: pd.Series, boot: dict, out: Path) -> None:
    obs = np.cumprod(1 + np.asarray(r))
    paths = boot["equity_paths"]
    lo, med, hi = np.percentile(paths, [2.5, 50, 97.5], axis=0)
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(obs))
    ax.fill_between(x, lo, hi, color="#d8e6f3", label="95% bootstrap cone")
    ax.plot(x, med, color="#4c78a8", linestyle="--", label="Bootstrap median")
    ax.plot(x, obs, color="#c0392b", linewidth=1.8, label="Observed")
    ax.set_title("Bootstrap Confidence Cone")
    ax.set_xlabel("Trading day")
    ax.set_ylabel("Growth of $1")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def plot_is_oos(r: pd.Series, split: dict, out: Path) -> None:
    equity = np.cumprod(1 + np.asarray(r))
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(equity, color="#1f77b4", linewidth=1.6)
    ax.axvline(split["cut"], color="#c0392b", linestyle="--", label="IS/OOS split")
    ax.set_title("In-Sample vs Out-of-Sample Split")
    ax.set_xlabel("Trading day")
    ax.set_ylabel("Growth of $1")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def plot_pbo(pbo: dict, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    if pbo["lambdas"].size:
        ax.hist(pbo["lambdas"], bins=30, color="#9bbf8a", edgecolor="white")
        ax.axvline(0, color="#c0392b", linewidth=2, label="Overfit boundary")
        ax.set_xlabel("Logit OOS rank")
        ax.set_ylabel("Count")
        ax.legend()
    else:
        ax.bar(["PBO proxy"], [pbo["pbo"]], color="#d98c5f")
        ax.set_ylim(0, 1)
        ax.set_ylabel("Probability")
    ax.set_title("PBO / Backtest Overfit Probability")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def pct(x: float) -> str:
    return "n/a" if np.isnan(x) else f"{x:.2%}"


def num(x: float) -> str:
    return "n/a" if np.isnan(x) else f"{x:.3f}"


def build_pdf(pdf_path: Path, charts: dict, metrics: Metrics, perm: dict, boot: dict, split: dict, dsr: dict, pbo: dict, conclusion: str) -> None:
    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=letter,
        rightMargin=0.55 * inch,
        leftMargin=0.55 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
    )
    styles = getSampleStyleSheet()
    story = []
    story.append(Paragraph("Overfit Diagnostic Report v1", styles["Title"]))
    story.append(Paragraph("Local-only statistical review of a daily returns backtest. This is not investment advice.", styles["BodyText"]))
    story.append(Spacer(1, 0.15 * inch))
    story.append(Paragraph("<b>Executive conclusion</b>", styles["Heading2"]))
    story.append(Paragraph(conclusion, styles["BodyText"]))
    story.append(Spacer(1, 0.15 * inch))

    summary_rows = [
        ["Metric", "Value"],
        ["Trading days", str(metrics.n_days)],
        ["Total return", pct(metrics.total_return)],
        ["Annual return", pct(metrics.annual_return)],
        ["Annual volatility", pct(metrics.annual_vol)],
        ["Sharpe", num(metrics.sharpe)],
        ["Max drawdown", pct(metrics.max_drawdown)],
        ["Permutation p-value", num(perm["p_value"])],
        ["Sharpe 95% CI", f"{boot['sharpe_ci'][0]:.2f} / {boot['sharpe_ci'][1]:.2f} / {boot['sharpe_ci'][2]:.2f}"],
        ["Annual return 95% CI", f"{pct(boot['annual_return_ci'][0])} / {pct(boot['annual_return_ci'][1])} / {pct(boot['annual_return_ci'][2])}"],
        ["IS Sharpe", num(split["is"].sharpe)],
        ["OOS Sharpe", num(split["oos"].sharpe)],
        ["OOS Sharpe decay", pct(split["decay"])],
        ["Deflated Sharpe confidence", pct(dsr["deflated_sharpe_probability"])],
        ["PBO", pct(pbo["pbo"])],
    ]
    table = Table(summary_rows, colWidths=[2.6 * inch, 4.1 * inch])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f2937")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#d1d5db")),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
    ]))
    story.append(table)
    story.append(Spacer(1, 0.2 * inch))
    story.append(Image(str(charts["equity"]), width=7.0 * inch, height=3.5 * inch))
    story.append(PageBreak())

    sections = [
        ("Monte Carlo permutation test", charts["permutation"],
         f"Observed Sharpe percentile vs random sign permutations: {perm['percentile']:.1%}; p-value={perm['p_value']:.3f}."),
        ("Bootstrap confidence interval", charts["bootstrap"],
         f"Sharpe 95% CI: {boot['sharpe_ci'][0]:.2f} to {boot['sharpe_ci'][2]:.2f}. Annual return 95% CI: {pct(boot['annual_return_ci'][0])} to {pct(boot['annual_return_ci'][2])}."),
        ("IS vs OOS decay", charts["is_oos"],
         f"IS Sharpe={split['is'].sharpe:.2f}; OOS Sharpe={split['oos'].sharpe:.2f}; decay={split['decay']:.1%}."),
        ("Deflated Sharpe and PBO", charts["pbo"],
         f"DSR confidence={dsr['deflated_sharpe_probability']:.1%} using assumed trials={dsr['assumed_trials']}. PBO={pbo['pbo']:.1%}. {pbo['note']}"),
    ]
    for title, chart, text in sections:
        story.append(Paragraph(f"<b>{title}</b>", styles["Heading2"]))
        story.append(Paragraph(text, styles["BodyText"]))
        story.append(Spacer(1, 0.1 * inch))
        story.append(Image(str(chart), width=7.0 * inch, height=3.5 * inch))
        story.append(Spacer(1, 0.15 * inch))
    doc.build(story)


def write_summary_json(path: Path, metrics: Metrics, perm: dict, boot: dict, split: dict, dsr: dict, pbo: dict, conclusion: str) -> None:
    import json

    payload = {
        "metrics": metrics.__dict__,
        "permutation": {"p_value": perm["p_value"], "percentile": perm["percentile"], "original_sharpe": perm["original_sharpe"]},
        "bootstrap": {"sharpe_ci": list(map(float, boot["sharpe_ci"])), "annual_return_ci": list(map(float, boot["annual_return_ci"]))},
        "is_oos": {"cut": split["cut"], "is": split["is"].__dict__, "oos": split["oos"].__dict__, "decay": split["decay"]},
        "deflated_sharpe": dsr,
        "pbo": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in pbo.items()},
        "conclusion": conclusion,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def run(args: argparse.Namespace) -> Path:
    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    _ensure_dir(output_dir)
    charts_dir = output_dir / "charts"
    _ensure_dir(charts_dir)

    rng = np.random.default_rng(args.seed)
    returns, numeric = load_returns(input_path, args.returns_col)
    metrics = compute_metrics(returns)
    perm = permutation_test(returns, args.permutations, rng)
    boot = bootstrap_ci(returns, args.bootstraps, rng)
    split = is_oos_split(returns, args.split)
    dsr = deflated_sharpe(returns, args.trials)
    pbo = pbo_cscv(numeric, args.pbo_folds)
    conclusion = conclusion_text(metrics, perm, split, dsr, pbo)

    charts = {
        "equity": charts_dir / "01_equity.png",
        "permutation": charts_dir / "02_permutation.png",
        "bootstrap": charts_dir / "03_bootstrap_cone.png",
        "is_oos": charts_dir / "04_is_oos.png",
        "pbo": charts_dir / "05_pbo.png",
    }
    plot_equity(returns, charts["equity"])
    plot_permutation(perm, charts["permutation"])
    plot_bootstrap_cone(returns, boot, charts["bootstrap"])
    plot_is_oos(returns, split, charts["is_oos"])
    plot_pbo(pbo, charts["pbo"])

    pdf_path = output_dir / args.report_name
    build_pdf(pdf_path, charts, metrics, perm, boot, split, dsr, pbo, conclusion)
    write_summary_json(output_dir / "summary.json", metrics, perm, boot, split, dsr, pbo, conclusion)
    print(f"PDF_REPORT={pdf_path.resolve()}")
    print(f"SUMMARY_JSON={(output_dir / 'summary.json').resolve()}")
    print(conclusion)
    return pdf_path


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Local overfit diagnostic for daily returns CSV.")
    parser.add_argument("--input", required=True, help="CSV with daily returns. First numeric column is used unless --returns-col is set.")
    parser.add_argument("--returns-col", default=None, help="Daily returns column name.")
    parser.add_argument("--output-dir", default="output", help="Directory for PDF, charts, and summary JSON.")
    parser.add_argument("--report-name", default="overfit_diagnostic_report.pdf", help="PDF filename.")
    parser.add_argument("--permutations", type=int, default=1000, help="Monte Carlo permutation count.")
    parser.add_argument("--bootstraps", type=int, default=1000, help="Bootstrap sample count.")
    parser.add_argument("--split", type=float, default=0.70, help="IS split fraction, time ordered.")
    parser.add_argument("--trials", type=int, default=20, help="Assumed number of tried strategies for Deflated Sharpe.")
    parser.add_argument("--pbo-folds", type=int, default=8, help="Even fold count for CSCV PBO when multiple return columns exist.")
    parser.add_argument("--seed", type=int, default=RNG_SEED)
    return parser.parse_args(argv)


if __name__ == "__main__":
    run(parse_args())
