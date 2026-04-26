"""Shared plotting utilities for survival analysis outputs."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
from lifelines import KaplanMeierFitter
from lifelines.plotting import add_at_risk_counts

PALETTE = ["#2196F3", "#F44336", "#4CAF50", "#FF9800", "#9C27B0", "#00BCD4", "#795548"]


def plot_km_curves(fitters: dict[str, KaplanMeierFitter], title: str = "",
                   at_risk: bool = True, figsize: tuple = (10, 6),
                   save_path: str | None = None) -> plt.Figure:
    fig, ax = plt.subplots(figsize=figsize)
    for (label, kmf), color in zip(fitters.items(), PALETTE):
        kmf.plot_survival_function(ax=ax, color=color, label=label, ci_show=True)
    if at_risk:
        add_at_risk_counts(*fitters.values(), ax=ax)
    ax.set_xlabel("Time (months)")
    ax.set_ylabel("Survival probability")
    ax.set_title(title)
    ax.legend(loc="upper right")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_cox_hazard_ratios(cph, figsize: tuple = (8, 6),
                           save_path: str | None = None) -> plt.Figure:
    fig, ax = plt.subplots(figsize=figsize)
    cph.plot(ax=ax)
    ax.set_title("Cox PH — Hazard Ratios (95% CI)")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_aft_coefs(aft_model, figsize: tuple = (8, 6),
                   save_path: str | None = None) -> plt.Figure:
    fig, ax = plt.subplots(figsize=figsize)
    aft_model.plot(ax=ax)
    ax.set_title(f"AFT ({type(aft_model).__name__}) — Coefficients (95% CI)")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_baseline_hazard(cph, figsize: tuple = (8, 5),
                         save_path: str | None = None) -> plt.Figure:
    fig, ax = plt.subplots(figsize=figsize)
    cph.baseline_hazard_.plot(ax=ax)
    ax.set_xlabel("Time (months)")
    ax.set_ylabel("Baseline hazard")
    ax.set_title("Cox PH — Baseline Hazard Function")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig
