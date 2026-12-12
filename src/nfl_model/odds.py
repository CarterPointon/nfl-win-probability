"""Betting-odds helpers (American odds <-> probability, removing the vig)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def american_to_prob(odds):
    """Implied probability of American odds, *including* the bookmaker's margin."""
    odds = np.asarray(odds, dtype=float)
    odds = np.where(np.abs(odds) < 100, np.nan, odds)   # 0 / missing lines -> NaN
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(odds < 0, -odds / (-odds + 100), 100 / (odds + 100))


def prob_to_american(p):
    """Fair American odds for a probability (no margin)."""
    p = np.asarray(p, dtype=float)
    out = np.where(p >= 0.5, -100 * p / (1 - p), 100 * (1 - p) / p)
    return np.round(out).astype(int) if out.ndim else int(round(float(out)))


def american_to_decimal(odds):
    odds = np.asarray(odds, dtype=float)
    return np.where(odds < 0, 1 + 100 / -odds, 1 + odds / 100)


def devig_two_way(home_odds, away_odds) -> pd.Series:
    """Market's home win probability with the vig removed (proportional method)."""
    ph = american_to_prob(home_odds)
    pa = american_to_prob(away_odds)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = ph / (ph + pa)
    return pd.Series(out, index=getattr(home_odds, "index", None))
