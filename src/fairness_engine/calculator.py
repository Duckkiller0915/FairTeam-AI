"""
公平貢獻計算引擎

v0 的問題：
    使用 min-max 正規化 → 每個維度的最低者一律 0 分、最高者一律 1 分。
    即使三人只差 1 行程式碼（100/101/102 行），也會變成 0 / 0.5 / 1，Gini 被嚴重放大，
    而且分數無法解讀為「佔全組多少比例」。

v1 做法（佔比法 share-based）：
    1. 每個維度計算成員佔全組的比例 share_d = x_d / Σx_d
    2. 該維度全組皆為 0（例如沒有上傳聊天紀錄）則不納入，權重自動重新分配
    3. 綜合佔比 share = Σ w_d · share_d / Σ w_d    （所有成員加總 = 100%）
    4. 公平指數 fair_ratio = share × n             （1.0 = 剛好平均分攤）
    5. Gini 係數以綜合佔比計算，並乘上 n/(n-1) 做小樣本修正，
       使 3 人組與 6 人組的數值可比較（範圍 0 ~ 1）
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

# 維度：(欄位, 中文名稱, 預設權重, 來源)；權重由 scripts/calibrate.py 在獨立校準集上決定
DIMENSIONS = [
    ("lines_changed", "程式碼變更（有效行數）", 0.35, "git"),
    ("commits", "Commit 次數", 0.20, "git"),
    ("active_days", "活躍天數", 0.20, "git"),
    ("task_mentions", "完成任務回報", 0.20, "chat"),
    ("messages", "溝通發言", 0.05, "chat"),
]
DEFAULT_WEIGHTS: Dict[str, float] = {k: w for k, _, w, _ in DIMENSIONS}
DIM_LABELS: Dict[str, str] = {k: label for k, label, _, _ in DIMENSIONS}

LOW_RATIO = 0.55     # 公平指數低於 0.55 → 可能搭便車（門檻由 scripts/calibrate.py 校準）
HIGH_RATIO = 1.6     # 高於平均分攤的 160% → 負擔過重
FAIR_LEVELS = [(0.20, "相當公平"), (0.40, "輕微不均"), (float("inf"), "明顯不公平")]


def gini_coefficient(values: List[float], corrected: bool = True) -> float:
    """Gini 係數。corrected=True 時乘上 n/(n-1)，讓最大值為 1（一人包辦全部）。"""
    x = np.asarray(values, dtype=float)
    n = len(x)
    if n < 2 or np.all(x == 0):
        return 0.0
    x = np.sort(x)
    idx = np.arange(1, n + 1)
    g = (2 * np.sum(idx * x) - (n + 1) * np.sum(x)) / (n * np.sum(x))
    if corrected:
        g *= n / (n - 1)
    return float(max(0.0, min(1.0, g)))


def fairness_level(gini: float) -> str:
    for th, label in FAIR_LEVELS:
        if gini < th:
            return label
    return FAIR_LEVELS[-1][1]


def share_normalize(series: pd.Series) -> pd.Series:
    total = series.sum()
    if total <= 0:
        return pd.Series([0.0] * len(series), index=series.index)
    return series / total


def min_max_normalize(series: pd.Series) -> pd.Series:
    """保留給 v0 基準比較使用。"""
    if series.max() == series.min():
        return pd.Series([1.0] * len(series), index=series.index)
    return (series - series.min()) / (series.max() - series.min())


def _member_rows(df: pd.DataFrame, key_col: str, member: str) -> pd.DataFrame:
    if df is None or df.empty or key_col not in df.columns:
        return pd.DataFrame()
    return df[df[key_col] == member]


def calculate_fairness(git_result: Optional[Dict], text_result: Optional[Dict], members: List[str],
                       weights: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
    """
    git_result / text_result 的作者名稱應已透過 IdentityResolver 對應成組員本名。
    """
    weights = {**DEFAULT_WEIGHTS, **(weights or {})}
    git_df = (git_result or {}).get("dataframe", pd.DataFrame())
    text_df = (text_result or {}).get("dataframe", pd.DataFrame())

    rows = []
    for member in [m.strip() for m in members if m and m.strip()]:
        g = _member_rows(git_df, "author", member)
        t = _member_rows(text_df, "speaker", member)

        def gsum(col):
            return float(g[col].sum()) if not g.empty and col in g.columns else 0.0

        def tsum(col):
            return float(t[col].sum()) if not t.empty and col in t.columns else 0.0

        rows.append({
            "member": member,
            "commits": int(gsum("commits")),
            "lines_changed": int(gsum("lines_changed")),
            "raw_lines": int(gsum("raw_lines")),
            "code_lines": int(gsum("code_lines")),
            "test_lines": int(gsum("test_lines")),
            "docs_lines": int(gsum("docs_lines")),
            "files_touched": int(gsum("files_touched")),
            "active_days": int(gsum("active_days")),
            "messages": int(tsum("messages")),
            "task_mentions": int(tsum("task_mentions")),
            "commitments": int(tsum("commitments")),
            "delays": int(tsum("delays")),
        })

    df = pd.DataFrame(rows)
    if df.empty:
        return {"summary": df, "gini": 0.0, "level": fairness_level(0.0), "details": [],
                "weights_used": {}, "dimension_gini": {}}

    n = len(df)
    used: Dict[str, float] = {}
    for key, _, _, _ in DIMENSIONS:
        df[f"{key}_share"] = share_normalize(df[key].astype(float))
        if df[key].sum() > 0 and weights.get(key, 0) > 0:
            used[key] = weights[key]
    wsum = sum(used.values())

    if wsum > 0:
        df["share"] = sum(df[f"{k}_share"] * w for k, w in used.items()) / wsum
    else:
        df["share"] = 0.0
    df["total_score"] = (df["share"] * 100).round(1)          # 貢獻佔比 (%)
    df["fair_ratio"] = (df["share"] * n).round(2)              # 1.0 = 平均分攤

    # 各維度對總分的貢獻（堆疊長條圖用）
    for k, w in used.items():
        df[f"{k}_contrib"] = df[f"{k}_share"] * w / wsum * 100

    df["flags"] = df.apply(lambda r: _flags(r, used, n), axis=1)

    gini = gini_coefficient(df["share"].tolist())
    dim_gini = {k: round(gini_coefficient(df[k].astype(float).tolist()), 3) for k in used}

    summary_cols = ["member", "total_score", "fair_ratio", "lines_changed", "commits", "active_days",
                    "task_mentions", "messages", "flags"]
    summary = df[summary_cols].sort_values("total_score", ascending=False).reset_index(drop=True)

    return {
        "summary": summary,
        "gini": round(gini, 3),
        "level": fairness_level(gini),
        "details": df.to_dict(orient="records"),
        "frame": df,
        "weights_used": {k: round(w / wsum, 3) for k, w in used.items()} if wsum else {},
        "dimension_gini": dim_gini,
    }


def _flags(r: pd.Series, used: Dict[str, float], n: int) -> str:
    flags = []
    ratio = r["share"] * n
    has_git = any(k in used for k in ("lines_changed", "commits", "active_days"))
    has_chat = any(k in used for k in ("messages", "task_mentions"))
    if ratio < LOW_RATIO:
        flags.append("低貢獻")
    elif ratio > HIGH_RATIO:
        flags.append("負擔過重")
    if has_git and has_chat:
        code_ratio = r["lines_changed_share"] * n
        talk_ratio = r["messages_share"] * n
        if talk_ratio >= 1.3 and code_ratio < 0.5:
            flags.append("溝通活躍但實作偏少")
        if r["task_mentions"] >= 3 and r["commits"] == 0:
            flags.append("口頭回報多但無程式紀錄")
        if code_ratio > 1.3 and talk_ratio < 0.5:
            flags.append("默默做事型")
    if r.get("delays", 0) >= 3:
        flags.append("多次延遲訊號")
    return "、".join(flags)
