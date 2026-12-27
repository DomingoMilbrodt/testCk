"""热点股票走势统计分析与严格时间切分样本外预测模型。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from hot_stock.features import OUTCOME_ORDER

MODEL_FEATURES: list[str] = [
    "board_20pct",
    "is_consecutive",
    "is_yiziban_t",
    "ret_pre_20d",
    "ret_pre_60d",
    "ret_pre_120d",
    "pos_250d",
    "dist_from_low_250d",
    "bias_ma20",
    "bias_ma60",
    "turnover_t",
    "turnover_5d",
    "turnover_ratio_20d",
    "log_amount_yi_t",
    "log_float_cap_yi_t",
    "market_above_ma20",
    "market_above_ma60",
    "market_ret_20d",
]

FEATURE_LABELS: dict[str, str] = {
    "board_20pct": "20cm双创板(创业/科创)",
    "is_consecutive": "连续二板(vs N字反包)",
    "is_yiziban_t": "触发日一字涨停",
    "ret_pre_20d": "触发前20日涨幅",
    "ret_pre_60d": "触发前60日涨幅",
    "ret_pre_120d": "触发前120日涨幅",
    "pos_250d": "近一年相对高低位(0~1)",
    "dist_from_low_250d": "距近一年低点涨幅",
    "bias_ma20": "MA20乖离率",
    "bias_ma60": "MA60乖离率",
    "turnover_t": "触发日换手率(%)",
    "turnover_5d": "近5日均换手率(%)",
    "turnover_ratio_20d": "相对20日换手放大倍数",
    "vol_ratio_5d_20d": "5日/20日成交量比",
    "log_amount_yi_t": "对数成交额(亿)",
    "log_float_cap_yi_t": "触发日对数流通市值(亿)",
    "market_above_ma20": "大盘站上MA20",
    "market_above_ma60": "大盘站上MA60",
    "market_ret_20d": "大盘近20日涨幅",
}


@dataclass
class ModelEvaluation:
    """严格时间切分样本外模型评估结果。"""

    target_name: str
    train_period: str
    test_period: str
    train_count: int
    test_count: int
    train_pos_rate: float
    test_pos_rate: float
    lr_auc: float
    hgb_auc: float
    lr_ap: float
    hgb_ap: float
    quintile_table: pd.DataFrame
    feature_coefs: pd.DataFrame
    test_predictions: pd.DataFrame


@dataclass
class HotStockAnalysisResult:
    """热点股票全套统计分析与建模结果集合。"""

    events: pd.DataFrame
    cohort_summary: pd.DataFrame
    tier_distribution_250d: pd.DataFrame
    tier_distribution_60d: pd.DataFrame
    yearly_summary: pd.DataFrame
    factor_tables: dict[str, pd.DataFrame]
    top_multibaggers: pd.DataFrame
    worst_traps: pd.DataFrame
    model_double: ModelEvaluation | None
    model_strong: ModelEvaluation | None
    model_trap: ModelEvaluation | None


def _prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["log_amount_yi_t"] = np.log1p(out["amount_yi_t"].clip(lower=0))
    out["log_float_cap_yi_t"] = np.log1p(out["est_float_cap_yi_t"].clip(lower=0))
    return out


def _temporal_split(df, target_col, horizon, cut, data_end=None):
    """标签截止日严格早于首个测试日。老缓存使用剩余工作日上界。"""
    cut = pd.Timestamp(cut)
    when = pd.to_datetime(df["trigger_date"])
    full = (df.fwd_days >= horizon) & df[target_col].notna()
    end_col = f"end_{horizon}d"
    if end_col in df:
        end = pd.to_datetime(df[end_col], errors="coerce")
        known = (end < cut) & (end > when)
        full &= end.notna() & (end > when)
        if data_end is not None:
            full &= end <= pd.Timestamp(data_end)
    elif data_end is not None:
        # 停牌只会减少个股未来的可用行数。按周一至周五全算，避免低估跨界窗口。
        if pd.Timestamp(data_end) < when.max():
            raise ValueError("快照日期早于最新事件")
        known = df.fwd_days >= horizon + len(pd.bdate_range(cut, data_end))
    else:
        raise ValueError(f"缺少 {end_col}，旧缓存请提供 scan_meta.json 的 scan_end")
    train = df[full & (when < cut) & known].copy()
    test = df[full & (when >= cut)].copy()
    # 只在训练集上拟合极值边界，不改变原始事件表。
    for col in ("ret_pre_20d", "ret_pre_60d", "ret_pre_120d", "dist_from_low_250d",
                "turnover_ratio_20d", "vol_ratio_5d_20d"):
        if col in train and train[col].count() >= 20:
            lo, hi = train[col].quantile([.01, .99])
            train[col] = train[col].clip(lo, hi)
            test[col] = test[col].clip(lo, hi)
    return train, test


def _summarize_group(sub: pd.DataFrame, *, gain_col: str = "max_gain_250d") -> dict[str, Any]:
    n = len(sub)
    if n == 0:
        return {"样本数": 0}
    g = sub[gain_col].dropna()
    g60 = sub.loc[sub.fwd_days >= 60, "max_gain_60d"].dropna()
    sim = sub["tradable_sim_ret"].dropna()
    return {
        "样本数": n,
        "无后续行情(<15%)%": round(float((g60 < 0.15).mean()) * 100, 2) if len(g60) else np.nan,
        "极致埋人(<5%或回撤>20%)%": round(float(sub["instant_trap_60d"].dropna().mean()) * 100, 2),
        "主升浪(>=50%)%": round(float((g >= 0.50).mean()) * 100, 2) if len(g) else np.nan,
        "翻倍股(>=100%)%": round(float((g >= 1.00).mean()) * 100, 2) if len(g) else np.nan,
        "3倍股(>=200%)%": round(float((g >= 2.00).mean()) * 100, 2) if len(g) else np.nan,
        "5倍股(>=400%)%": round(float((g >= 4.00).mean()) * 100, 2) if len(g) else np.nan,
        "中位最大涨幅%": round(float(g.median()) * 100, 2) if len(g) else np.nan,
        "平均最大涨幅%": round(float(g.mean()) * 100, 2) if len(g) else np.nan,
        "60日收盘中位收益%": round(float(sub["close_ret_60d"].dropna().median()) * 100, 2),
        "可买次日模拟均收益%": round(float(sim.mean()) * 100, 2) if len(sim) else np.nan,
        "可买次日模拟胜率%": round(float((sim > 0).mean()) * 100, 2) if len(sim) else np.nan,
    }


def _tier_table(sub: pd.DataFrame, tier_col: str) -> pd.DataFrame:
    valid = sub[sub[tier_col].isin(OUTCOME_ORDER)]
    total = len(valid)
    rows = []
    for tier in OUTCOME_ORDER:
        cnt = int((valid[tier_col] == tier).sum())
        rows.append(
            {
                "走势层级": tier,
                "事件数": cnt,
                "占比%": round(cnt / total * 100, 2) if total > 0 else 0.0,
            }
        )
    return pd.DataFrame(rows)


def _train_time_split_model(
    df: pd.DataFrame,
    *,
    target_col: str,
    target_name: str,
    min_fwd_days: int = 120,
    train_ratio: float = 0.65,
    data_end: str | None = None,
) -> ModelEvaluation | None:
    """严格按触发日期先后切分训练集与样本外测试集，评估走势预测模型。"""
    work = df[(df["fwd_days"] >= min_fwd_days) & df[target_col].notna()].copy()
    if len(work) < 120:
        return None

    work = work.sort_values("trigger_date").reset_index(drop=True)
    split_idx = int(len(work) * train_ratio)
    # 保留原 65% 位置对应的日期用于对照。入模要求完整 60 或 250 日。
    horizon = 250 if target_col.endswith("_250d") else 60
    train_df, test_df = _temporal_split(
        work, target_col, horizon, work.iloc[split_idx]["trigger_date"], data_end
    )
    if len(train_df) < 30 or len(test_df) < 5:
        return None

    y_train = train_df[target_col].astype(int).to_numpy()
    y_test = test_df[target_col].astype(int).to_numpy()
    if len(np.unique(y_train)) < 2 or len(np.unique(y_test)) < 2:
        return None

    X_train = train_df[MODEL_FEATURES]
    X_test = test_df[MODEL_FEATURES]

    lr_pipe = Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=500, class_weight="balanced")),
        ]
    )
    lr_pipe.fit(X_train, y_train)
    p_lr = lr_pipe.predict_proba(X_test)[:, 1]

    hgb = HistGradientBoostingClassifier(
        max_depth=3,
        learning_rate=0.04,
        max_iter=150,
        min_samples_leaf=30,
        l2_regularization=2.0,
        random_state=42,
    )
    hgb.fit(X_train, y_train)
    p_hgb = hgb.predict_proba(X_test)[:, 1]

    # 等权集成评分（兼顾线性稳健性与非线性交互）
    p_blend = 0.5 * p_lr + 0.5 * p_hgb

    lr_auc = float(roc_auc_score(y_test, p_lr))
    hgb_auc = float(roc_auc_score(y_test, p_hgb))
    lr_ap = float(average_precision_score(y_test, p_lr))
    hgb_ap = float(average_precision_score(y_test, p_hgb))

    test_eval = test_df.copy()
    test_eval["score_lr"] = p_lr
    test_eval["score_hgb"] = p_hgb
    test_eval["score_blend"] = p_blend
    test_eval["quintile"] = pd.qcut(
        test_eval["score_blend"].rank(method="first"),
        q=5,
        labels=["Q1(最低分)", "Q2", "Q3", "Q4", "Q5(最高分)"],
    )

    q_rows = []
    for q_label, grp in test_eval.groupby("quintile", observed=False):
        gain = grp.loc[grp.fwd_days >= 250, "max_gain_250d"].dropna()
        q_rows.append(
            {
                "样本外模型分层": str(q_label),
                "样本数": len(grp),
                f"目标命中率({target_name})%": round(float(grp[target_col].mean()) * 100, 2),
                "翻倍率(>=100%)%": round(float((gain >= 1.0).mean()) * 100, 2),
                "3倍率(>=200%)%": round(float((gain >= 2.0).mean()) * 100, 2),
                "无后续(<15%)%": round(float((grp["max_gain_60d"] < 0.15).mean()) * 100, 2),
                "中位最大涨幅%": round(float(gain.median()) * 100, 2),
                "可买模拟均收益%": round(float(grp["tradable_sim_ret"].dropna().mean()) * 100, 2),
            }
        )
    quintile_table = pd.DataFrame(q_rows)

    coefs = lr_pipe.named_steps["clf"].coef_[0]
    coef_df = (
        pd.DataFrame(
            {
                "feature": MODEL_FEATURES,
                "label": [FEATURE_LABELS[f] for f in MODEL_FEATURES],
                "std_coef": coefs,
                "abs_coef": np.abs(coefs),
            }
        )
        .sort_values("abs_coef", ascending=False)
        .reset_index(drop=True)
    )

    return ModelEvaluation(
        target_name=target_name,
        train_period=f"{train_df['trigger_date'].iloc[0]} ~ {train_df['trigger_date'].iloc[-1]}",
        test_period=f"{test_df['trigger_date'].iloc[0]} ~ {test_df['trigger_date'].iloc[-1]}",
        train_count=len(train_df),
        test_count=len(test_df),
        train_pos_rate=float(y_train.mean()),
        test_pos_rate=float(y_test.mean()),
        lr_auc=lr_auc,
        hgb_auc=hgb_auc,
        lr_ap=lr_ap,
        hgb_ap=hgb_ap,
        quintile_table=quintile_table,
        feature_coefs=coef_df,
        test_predictions=test_eval,
    )


def run_hot_stock_analysis(events_df: pd.DataFrame, *, data_end: str | None = None) -> HotStockAnalysisResult:
    """执行全套“5日两板”热点股后续走势分析、单因子分层与样本外走势建模。"""
    if events_df.empty:
        raise ValueError("事件表为空，无法进行分析")

    df = _prepare_features(events_df)
    df["is_strong_50_250d"] = (df["max_gain_250d"] >= 0.50).astype(float)
    df.loc[df["max_gain_250d"].isna(), "is_strong_50_250d"] = np.nan

    # 1. 不同观察期成熟度队列汇总（消除近期右删失偏差！）
    cohorts = [
        ("全量3年触发事件(含近期未走完)", df, "max_gain_all"),
        ("完整60日队列（涨幅按60日）", df[df["fwd_days"] >= 60], "max_gain_60d"),
        ("完整120日队列（涨幅按120日）", df[df["fwd_days"] >= 120], "max_gain_120d"),
        ("完整一年队列(后续>=250交易日/满1年)", df[df["fwd_days"] >= 250], "max_gain_250d"),
    ]
    cohort_rows = []
    for label, sub, gcol in cohorts:
        cohort_rows.append({"研究队列": label, **_summarize_group(sub, gain_col=gcol)})
    cohort_summary = pd.DataFrame(cohort_rows)

    mature = df[df["fwd_days"] >= 250].copy()
    tier_250d = _tier_table(mature, "outcome_tier_250d")
    tier_60d = _tier_table(df[df["fwd_days"] >= 60], "outcome_tier_60d")

    # 2. 分触发年份对比
    yr_rows = []
    for yr, grp in mature.groupby("trigger_year"):
        yr_rows.append({"触发年份": int(yr), **_summarize_group(grp, gain_col="max_gain_250d")})
    yearly_summary = pd.DataFrame(yr_rows)

    # 3. 单因子分层分析（基于成熟队列）
    factor_tables: dict[str, pd.DataFrame] = {}

    def _factor_group(col_name: str, series: pd.Series) -> pd.DataFrame:
        tmp = mature.copy()
        tmp["_grp"] = series
        rows = []
        for g_val, grp in tmp.groupby("_grp", observed=False):
            if pd.isna(g_val) or len(grp) == 0:
                continue
            rows.append({col_name: str(g_val), **_summarize_group(grp, gain_col="max_gain_250d")})
        return pd.DataFrame(rows)

    factor_tables["形态结构(连板vs反包)"] = _factor_group("形态", mature["pattern"])
    factor_tables["板块属性(10cm主板vs20cm双创)"] = _factor_group(
        "板块",
        mature["board"].map({"main": "主板(10%涨停)", "chinext": "创业板(20%涨停)", "star": "科创板(20%涨停)"}),
    )
    factor_tables["触发日流通市值分层"] = _factor_group(
        "触发日流通市值",
        pd.cut(
            mature["est_float_cap_yi_t"],
            bins=[0, 25, 50, 100, 300, 1e9],
            labels=["<25亿(微盘)", "25~50亿(小盘)", "50~100亿(中小盘)", "100~300亿(中盘)", ">300亿(大盘)"],
        ),
    )
    factor_tables["启动前60日位置(低位vs高位)"] = _factor_group(
        "启动前60日涨幅",
        pd.cut(
            mature["ret_pre_60d"],
            bins=[-10, -0.10, 0.10, 0.30, 0.60, 100],
            labels=["超跌启动(<-10%)", "低位横盘(-10%~10%)", "温和抬升(10%~30%)", "中位加速(30%~60%)", "高位再加速(>60%)"],
        ),
    )
    factor_tables["触发日换手率分层"] = _factor_group(
        "触发日换手率",
        pd.cut(
            mature["turnover_t"],
            bins=[0, 5, 10, 20, 35, 1000],
            labels=["<5%(缩量/一字)", "5%~10%(温和)", "10%~20%(活跃)", "20%~35%(高换手)", ">35%(极端爆量)"],
        ),
    )
    factor_tables["触发日大盘环境(沪深300 vs MA60)"] = _factor_group(
        "大盘环境",
        mature["market_above_ma60"].map({1.0: "大盘在MA60上方(偏强)", 0.0: "大盘在MA60下方(偏弱)"}),
    )

    # 4. 典型 3倍/5倍大妖股 Top 20 & 典型见顶埋人案例 Top 15
    top_cols = [
        "code",
        "name",
        "board",
        "trigger_date",
        "pattern",
        "est_float_cap_yi_t",
        "ret_pre_60d",
        "max_gain_60d",
        "max_gain_250d",
        "max_gain_all",
        "days_to_peak_250d",
    ]
    top_multibaggers = (
        mature.sort_values("max_gain_250d", ascending=False)
        .head(20)[top_cols]
        .reset_index(drop=True)
    )
    worst_traps = (
        df[df["fwd_days"] >= 60]
        .sort_values(["max_gain_60d", "max_dd_60d"], ascending=[True, True])
        .head(15)[
            [
                "code",
                "name",
                "board",
                "trigger_date",
                "pattern",
                "est_float_cap_yi_t",
                "ret_pre_60d",
                "turnover_t",
                "max_gain_60d",
                "max_dd_60d",
                "close_ret_60d",
            ]
        ]
        .reset_index(drop=True)
    )

    # 5. 严格时间切分样本外预测模型
    model_double = _train_time_split_model(
        df, target_col="is_2x_250d", target_name="1年内翻倍(>=100%)", min_fwd_days=120, data_end=data_end
    )
    model_strong = _train_time_split_model(
        df, target_col="is_strong_50_250d", target_name="1年内主升(>=50%)", min_fwd_days=120, data_end=data_end
    )
    model_trap = _train_time_split_model(
        df, target_col="no_followup_60d", target_name="60日无后续行情(<15%)", min_fwd_days=60, data_end=data_end
    )

    return HotStockAnalysisResult(
        events=df,
        cohort_summary=cohort_summary,
        tier_distribution_250d=tier_250d,
        tier_distribution_60d=tier_60d,
        yearly_summary=yearly_summary,
        factor_tables=factor_tables,
        top_multibaggers=top_multibaggers,
        worst_traps=worst_traps,
        model_double=model_double,
        model_strong=model_strong,
        model_trap=model_trap,
    )
