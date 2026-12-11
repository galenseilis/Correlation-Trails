#!/usr/bin/env python3
"""Generate a correlation-trail comparison report.

Converted from Untitled.ipynb into a reproducible script that saves figures and
writes a Markdown report with similar content.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import make_spd_matrix

from generate_corr_variables import cov_to_r, match_cov
from pcorr_explore import cov_trail, spcorr


ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "report_assets"
OUTPUT = ROOT / "report.md"


def save_covariance_figure(c_true: np.ndarray, x: np.ndarray, x_matched: np.ndarray) -> str:
    fig, ax = plt.subplots(1, 3, figsize=(15, 10))
    ax[0].imshow(c_true, cmap="coolwarm")
    ax[0].title.set_text("True Covariance")
    ax[1].imshow(np.cov(x.T), cmap="coolwarm")
    ax[1].title.set_text("Original Data Covariance")
    ax[2].imshow(np.cov(x_matched), cmap="coolwarm")
    ax[2].title.set_text("Transformed-Data Covariance")
    fig.tight_layout()
    path = ASSETS / "covariance_comparison.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path.name


def save_correlation_figure(c_true: np.ndarray, df: pd.DataFrame, cols: list[str]) -> str:
    cov_hyp = cov_trail(df, cols, {i: [j for j in cols if i != j] for i in cols})[0]
    r_trail = spcorr(df, cols, cov_hyp)
    r_full = spcorr(df, cols)

    fig, ax = plt.subplots(1, 3, figsize=(15, 10))
    ax[0].imshow(cov_to_r(c_true), cmap="coolwarm")
    ax[0].title.set_text("True Correlation Matrix")
    ax[1].imshow(r_trail, cmap="coolwarm")
    ax[1].title.set_text("Corr Trail (Recreated)")
    ax[2].imshow(r_full, cmap="coolwarm")
    ax[2].title.set_text("Corr Fully Cov (Recreated)")
    fig.tight_layout()
    path = ASSETS / "correlation_comparison.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path.name


def main() -> None:
    ASSETS.mkdir(exist_ok=True)
    np.random.seed(0)

    x = np.random.random((1000, 10))
    c_true = make_spd_matrix(10)
    x_matched = match_cov(x.T, c_true)

    cov_fig = save_covariance_figure(c_true, x, x_matched)

    cols = [f"x{i}" for i in range(10)]
    df = pd.DataFrame(x_matched.T, columns=cols)
    corr_fig = save_correlation_figure(c_true, df, cols)

    report = f"""# Correlation Trails Report

This report reproduces the exploratory analysis from the original notebook.

## Setup

- Samples: {x.shape[0]}
- Variables: {x.shape[1]}
- Random seed: 0

## Covariance comparison

The figure compares the target covariance matrix, the covariance of the original
random data, and the covariance after matching the target covariance.

![Covariance comparison](report_assets/{cov_fig})

## Correlation comparison

The figure compares the true correlation matrix, the correlation-trail
reconstruction, and the fully conditioned correlation reconstruction.

![Correlation comparison](report_assets/{corr_fig})
"""
    OUTPUT.write_text(report, encoding="utf-8")
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
