"""A股宽基 ETF 与红利 ETF 的绩效统计、相关性与分红特征分析。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from etf_analyzer.data import MarketDataset
from etf_analyzer.universe import CATEGORY_LABELS, ETFInfo

TRADING_DAYS_PER_YEAR = 252


@dataclass
class AnalysisBundle:
    """分析汇总结果集合。"""

    etf_metrics: pd.DataFrame
    category_nav: pd.DataFrame
    category_metrics: pd.DataFrame
    annual_returns: pd.DataFrame
    correlation: pd.DataFrame
    correlation_summary: dict[str, float | None]
    dividend_summary: pd.DataFrame


def compute_drawdown_series(nav: pd.Series, *, initial: float | None = None) -> pd.Series:
    """计算净值序列的动态回撤（非正值，例如 -0.15 表示回撤 15%）。"""
    clean = nav.dropna()
    if clean.empty:
        return pd.Series(dtype=float)
    running_max = clean.cummax()
    if initial is not None:
        running_max = running_max.clip(lower=initial)
    return clean / running_max - 1.0


def compute_return_metrics(
    nav: pd.Series,
    *,
    risk_free_rate: float = 0.02,
    initial: float | None = None,
) -> dict[str, Any]:
    """计算净值序列的核心风险收益指标。"""
    clean = nav.dropna()
    if len(clean) < 2:
        return {
            "start_date": clean.index[0].strftime("%Y-%m-%d") if len(clean) == 1 else None,
            "end_date": clean.index[-1].strftime("%Y-%m-%d") if len(clean) == 1 else None,
            "trading_days": len(clean),
            "total_return": np.nan,
            "cagr": np.nan,
            "ann_volatility": np.nan,
            "sharpe": np.nan,
            "sortino": np.nan,
            "max_drawdown": np.nan,
            "mdd_peak_date": None,
            "mdd_trough_date": None,
            "mdd_recovery_date": None,
            "calmar": np.nan,
            "daily_win_rate": np.nan,
        }

    returns = clean.pct_change().dropna()
    n_periods = len(returns)
    base = clean.iloc[0] if initial is None else initial
    total_return = float(clean.iloc[-1] / base - 1.0)
    years = (clean.index[-1] - clean.index[0]).days / 365.2425
    cagr = float((1.0 + total_return) ** (1.0 / years) - 1.0) if years > 0 and (1.0 + total_return) > 0 else np.nan

    daily_std = float(returns.std(ddof=1)) if n_periods > 1 else 0.0
    ann_vol = daily_std * np.sqrt(TRADING_DAYS_PER_YEAR)

    daily_rf = risk_free_rate / TRADING_DAYS_PER_YEAR
    excess = returns - daily_rf
    sharpe = (
        float((excess.mean() / daily_std) * np.sqrt(TRADING_DAYS_PER_YEAR))
        if daily_std > 1e-12
        else np.nan
    )

    downside = np.minimum(excess.to_numpy(dtype=float), 0.0)
    downside_dev = float(np.sqrt(np.mean(downside**2)))
    sortino = (
        float((excess.mean() / downside_dev) * np.sqrt(TRADING_DAYS_PER_YEAR))
        if downside_dev > 1e-12
        else np.nan
    )

    dd = compute_drawdown_series(clean, initial=initial)
    max_dd = float(dd.min())
    trough_dt = dd.idxmin()
    peak_dt = clean.loc[:trough_dt].idxmax()
    after_trough = clean.loc[trough_dt:]
    peak = max(base, clean.loc[peak_dt])
    if peak > clean.loc[peak_dt]:
        peak_dt = clean.index[0]
    recovered = after_trough[after_trough >= peak]
    recovery_dt = recovered.index[0] if not recovered.empty else None

    calmar = (
        float(cagr / abs(max_dd))
        if pd.notna(cagr) and max_dd < -1e-12
        else np.nan
    )
    win_rate = float((returns > 0).mean())

    return {
        "start_date": clean.index[0].strftime("%Y-%m-%d"),
        "end_date": clean.index[-1].strftime("%Y-%m-%d"),
        "trading_days": int(len(clean)),
        "total_return": total_return,
        "cagr": cagr,
        "ann_volatility": ann_vol,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": max_dd,
        "mdd_peak_date": peak_dt.strftime("%Y-%m-%d"),
        "mdd_trough_date": trough_dt.strftime("%Y-%m-%d"),
        "mdd_recovery_date": recovery_dt.strftime("%Y-%m-%d") if recovery_dt is not None else None,
        "calmar": calmar,
        "daily_win_rate": win_rate,
    }


def build_equal_weight_index(close_df: pd.DataFrame) -> pd.Series:
    """按可用成分每日等权收益合成类别净值曲线（基准 1.0）。"""
    if close_df.empty:
        return pd.Series(dtype=float)
    returns = close_df.dropna().pct_change(fill_method=None)
    ew_ret = returns.mean(axis=1, skipna=True).dropna()
    if ew_ret.empty:
        return pd.Series(dtype=float)
    first_date = returns.index[returns.index < ew_ret.index[0]]
    nav = (1.0 + ew_ret).cumprod()
    if len(first_date) > 0:
        anchor = pd.Series([1.0], index=[first_date[-1]])
        nav = pd.concat([anchor, nav])
    else:
        nav = nav / nav.iloc[0]
    return nav


def compute_annual_returns(nav_df: pd.DataFrame) -> pd.DataFrame:
    """计算各净值序列的分自然年度收益率。"""
    if nav_df.empty:
        return pd.DataFrame()
    records: dict[int, dict[str, float]] = {}
    for col in nav_df.columns:
        series = nav_df[col].dropna()
        if len(series) < 2:
            continue
        rets = series.pct_change().dropna()
        for year, grp in rets.groupby(rets.index.year):
            yr = int(year)
            records.setdefault(yr, {})[col] = float((1.0 + grp).prod() - 1.0)
    if not records:
        return pd.DataFrame()
    return pd.DataFrame.from_dict(records, orient="index").sort_index()


def _summarize_correlations(
    corr: pd.DataFrame,
    broad_codes: list[str],
    dividend_codes: list[str],
) -> dict[str, float | None]:
    def _upper_mean(codes: list[str]) -> float | None:
        valid = [c for c in codes if c in corr.index]
        if len(valid) < 2:
            return None
        sub = corr.loc[valid, valid].to_numpy(dtype=float)
        tri = sub[np.triu_indices(len(valid), k=1)]
        tri = tri[~np.isnan(tri)]
        return float(tri.mean()) if len(tri) > 0 else None

    valid_b = [c for c in broad_codes if c in corr.index]
    valid_d = [c for c in dividend_codes if c in corr.index]
    cross_val: float | None = None
    if valid_b and valid_d:
        cross = corr.loc[valid_b, valid_d].to_numpy(dtype=float).ravel()
        cross = cross[~np.isnan(cross)]
        if len(cross) > 0:
            cross_val = float(cross.mean())

    return {
        "broad_intra_corr": _upper_mean(broad_codes),
        "dividend_intra_corr": _upper_mean(dividend_codes),
        "broad_vs_dividend_corr": cross_val,
    }


def _build_dividend_summary(
    etfs: list[ETFInfo],
    dividends: dict[str, dict[str, Any]],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for etf in etfs:
        div = dividends.get(etf.thscode) or {}
        items = div.get("item") or []
        last_ex_date: str | None = None
        last_per_ten: float | None = None
        if items:
            dated = [it for it in items if it.get("ex_dividend_date")]
            if dated:
                latest = max(dated, key=lambda x: str(x["ex_dividend_date"]))
                last_ex_date = str(latest["ex_dividend_date"])
                val = latest.get("per_ten_cash")
                last_per_ten = float(val) if val is not None else None
        rows.append(
            {
                "thscode": etf.thscode,
                "short_name": etf.short_name,
                "category": CATEGORY_LABELS[etf.category],
                "dividend_count": div.get("dividend_count", len(items)),
                "dividend_total": div.get("dividend_total_per_10"),
                "latest_ex_date": last_ex_date,
                "latest_per_10_cash": last_per_ten,
            }
        )
    return pd.DataFrame(rows)


def analyze_universe(
    dataset: MarketDataset,
    *,
    risk_free_rate: float = 0.02,
) -> AnalysisBundle:
    """对宽基 ETF 与红利 ETF 标的池执行完整统计分析。"""
    etf_rows: list[dict[str, Any]] = []
    etf_map = {etf.thscode: etf for etf in dataset.etfs}

    for etf in dataset.etfs:
        code = etf.thscode
        if code not in dataset.close.columns:
            continue
        series = dataset.close[code].dropna()
        metrics = compute_return_metrics(series, risk_free_rate=risk_free_rate)
        avg_turnover_yi = (
            float(dataset.turnover[code].dropna().mean() / 1e8)
            if code in dataset.turnover.columns and not dataset.turnover[code].dropna().empty
            else np.nan
        )
        div_info = dataset.dividends.get(code) or {}

        etf_rows.append(
            {
                "thscode": code,
                "short_name": etf.short_name,
                "name": etf.name,
                "category_key": etf.category,
                "category": CATEGORY_LABELS[etf.category],
                "benchmark": etf.benchmark,
                "avg_daily_turnover_yi": avg_turnover_yi,
                "dividend_count": div_info.get("dividend_count"),
                **metrics,
            }
        )

    etf_metrics = pd.DataFrame(etf_rows)

    broad_codes = [
        etf.thscode
        for etf in dataset.etfs
        if etf.category == "broad" and etf.thscode in dataset.close.columns
    ]
    dividend_codes = [
        etf.thscode
        for etf in dataset.etfs
        if etf.category == "dividend" and etf.thscode in dataset.close.columns
    ]

    cat_nav_dict: dict[str, pd.Series] = {}
    if broad_codes:
        cat_nav_dict["宽基ETF等权"] = build_equal_weight_index(dataset.close[broad_codes])
    if dividend_codes:
        cat_nav_dict["红利ETF等权"] = build_equal_weight_index(dataset.close[dividend_codes])
    category_nav = pd.DataFrame(cat_nav_dict).dropna(how="all")

    cat_metric_rows: list[dict[str, Any]] = []
    for label, series in category_nav.items():
        m = compute_return_metrics(series, risk_free_rate=risk_free_rate)
        cat_metric_rows.append({"basket": label, **m})
    category_metrics = pd.DataFrame(cat_metric_rows, columns=["basket", *compute_return_metrics(pd.Series(dtype=float))])

    # 分年度收益（同时包含个基与类别等权）
    nav_for_annual = dataset.close.copy()
    nav_for_annual.columns = [
        f"{etf_map[c].short_name}({c})" if c in etf_map else c
        for c in nav_for_annual.columns
    ]
    for label in category_nav.columns:
        nav_for_annual[label] = category_nav[label]
    annual_returns = compute_annual_returns(nav_for_annual)

    daily_returns = dataset.close.pct_change(fill_method=None)
    corr = daily_returns.corr()
    corr_summary = _summarize_correlations(corr, broad_codes, dividend_codes)

    dividend_summary = _build_dividend_summary(dataset.etfs, dataset.dividends)

    return AnalysisBundle(
        etf_metrics=etf_metrics,
        category_nav=category_nav,
        category_metrics=category_metrics,
        annual_returns=annual_returns,
        correlation=corr,
        correlation_summary=corr_summary,
        dividend_summary=dividend_summary,
    )
