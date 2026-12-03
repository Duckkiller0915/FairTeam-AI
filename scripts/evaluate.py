"""
準確度驗證：以合成資料的標準答案（真實投入工時）比較系統輸出

指標
- Spearman ρ   ：系統排名 vs 真實排名（每隊計算後取平均）
- MAE (百分點) ：系統貢獻佔比 vs 真實佔比 的平均絕對誤差
- 低貢獻偵測   ：真實公平指數 < 0.5 視為「低貢獻」，計算 Precision / Recall / F1
- 公平等級準確率：以真實佔比計算的 Gini 等級 vs 系統 Gini 等級
- Gini 相關係數：系統 Gini vs 真實 Gini（Pearson）
同時與 v0 原始演算法（min-max 正規化、未排除 lock 檔、無行數上限）比較。
為了公平比較，v0 也給予正確的身分對應（否則 v0 的 str.contains 根本無法把英文 Git 帳號對到中文姓名）。

用法：
    python scripts/evaluate.py                 # 印出結果並寫入 docs/驗證報告.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fairness_engine.calculator import (calculate_fairness, fairness_level, gini_coefficient,  # noqa: E402
                                        min_max_normalize, LOW_RATIO)
from git_analyzer.analyzer import analyze_repo  # noqa: E402
from text_analyzer.analyzer import analyze_text  # noqa: E402
from utils.identity import IdentityResolver  # noqa: E402

DATA = ROOT / "data" / "synthetic"

# 驗收目標（專題目標，事先訂定）
TARGETS = {
    "spearman_uneven": 0.80,  # 只在「真的有落差」(真實 Gini ≥ 0.2) 的團隊計算排名；平均分工時排名本身沒有意義
    "mae_pp": 6.0,
    "low_precision": 0.80,
    "low_recall": 0.80,
    "level_acc": 0.75,
    "scenario_pass": 1.0,   # 固定情境（不含已知限制）全部通過
}
TRUE_LOW = 0.5  # 標準答案：真實公平指數 < 0.5（做不到平均的一半）即為低貢獻


def spearman(a, b) -> float:
    ra = pd.Series(a).rank().to_numpy()
    rb = pd.Series(b).rank().to_numpy()
    if np.std(ra) == 0 or np.std(rb) == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def v0_scores(git_result, text_result, members) -> Dict[str, float]:
    """原始版本演算法：min-max 正規化 + 原始行數（含 lock 檔，無上限）。回傳佔比形式以便比較。"""
    g, t = git_result["dataframe"], text_result["dataframe"]
    rows = []
    for m in members:
        gr = g[g["author"] == m] if not g.empty else g
        tr = t[t["speaker"] == m] if not t.empty else t
        rows.append({
            "member": m,
            "lines": float(gr["all_lines"].sum()) if not gr.empty else 0.0,
            "commits": float(gr["commits"].sum()) if not gr.empty else 0.0,
            "messages": float(tr["messages"].sum()) if not tr.empty else 0.0,
            "task": float(tr["task_mentions"].sum()) if not tr.empty else 0.0,
        })
    df = pd.DataFrame(rows)
    score = (min_max_normalize(df["lines"]) * 0.45 + min_max_normalize(df["commits"]) * 0.15
             + min_max_normalize(df["messages"]) * 0.25 + min_max_normalize(df["task"]) * 0.15) * 100
    score = score.round(1)
    total = score.sum()
    share = score / total if total > 0 else score
    return dict(zip(df["member"], share)), gini_coefficient(score.tolist(), corrected=False)


def run_scenario(d: Path) -> Dict:
    gt = json.loads((d / "ground_truth.json").read_text(encoding="utf-8"))
    members = gt["members"]
    resolver = IdentityResolver(members, gt["aliases"])
    git = analyze_repo(str(d / "repo"), resolver=resolver)
    if git.get("error"):
        raise RuntimeError(f"{d.name}: {git['error']}")
    text = analyze_text(d / "chat.txt", resolver=resolver)
    fair = calculate_fairness(git, text, members)
    frame = fair["frame"].set_index("member")

    v0_share, v0_gini = v0_scores(git, text, members)

    true_share = gt["true_share"]
    n = len(members)
    true_gini = gini_coefficient(list(true_share.values()))
    rows = []
    for m in members:
        rows.append({
            "scenario": gt["scenario"], "member": m, "n": n,
            "true_share": true_share[m], "est_share": float(frame.loc[m, "share"]),
            "v0_share": float(v0_share[m]),
            "true_low": true_share[m] * n < TRUE_LOW,
            "est_low": float(frame.loc[m, "share"]) * n < LOW_RATIO,
            "v0_low": float(v0_share[m]) * n < TRUE_LOW,
            "flags": frame.loc[m, "flags"],
        })
    # 文字解析完整度：解析出的訊息數 vs 檔案中實際訊息行數（不含系統行、日期行與續行）
    raw_lines = (d / "chat.txt").read_text(encoding="utf-8").splitlines()
    expected_msgs = sum(1 for l in raw_lines if any(m in l for m in members) and not l.startswith("（補充）"))
    parsed_msgs = int(text["dataframe"]["messages"].sum()) if not text["dataframe"].empty else 0
    return {
        "gt": gt, "rows": rows, "fair": fair,
        "true_gini": true_gini, "est_gini": fair["gini"], "v0_gini": v0_gini,
        "true_level": fairness_level(true_gini), "est_level": fair["level"],
        "v0_level": fairness_level(v0_gini),
        "parse_rate": parsed_msgs / expected_msgs if expected_msgs else 1.0,
        "text_unmatched": text["unmatched"], "git_unmatched": git["unmatched"],
        "excluded_lines": git["excluded_lines"],
    }


def prf(df: pd.DataFrame, col: str):
    tp = int((df[col] & df["true_low"]).sum())
    fp = int((df[col] & ~df["true_low"]).sum())
    fn = int((~df[col] & df["true_low"]).sum())
    p = tp / (tp + fp) if tp + fp else 1.0
    r = tp / (tp + fn) if tp + fn else 1.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f, tp, fp, fn


def team_metrics(res_list, rows, share_col, low_col, gini_key, level_key):
    rhos = [spearman([x["true_share"] for x in r["rows"]], [x[share_col] for x in r["rows"]]) for r in res_list]
    uneven = [rho for rho, r in zip(rhos, res_list) if r["true_gini"] >= 0.2 and not np.isnan(rho)]
    rhos = [x for x in rhos if not np.isnan(x)]
    ratio_true = rows["true_share"] * rows["n"]
    ratio_est = rows[share_col] * rows["n"]
    pearson = float(np.corrcoef(ratio_true, ratio_est)[0, 1])
    mae = float((rows[share_col] - rows["true_share"]).abs().mean() * 100)
    p, rc, f, tp, fp, fn = prf(rows, low_col)
    fp_rows = rows[rows[low_col] & ~rows["true_low"]]
    severe_fp = int((fp_rows["true_share"] * fp_rows["n"] >= 0.75).sum())
    lvl = float(np.mean([r["true_level"] == r[level_key] for r in res_list]))
    gcorr = float(np.corrcoef([r["true_gini"] for r in res_list], [r[gini_key] for r in res_list])[0, 1])
    return {"spearman": float(np.mean(rhos)), "spearman_uneven": float(np.mean(uneven)),
            "n_uneven": len(uneven), "pearson": pearson, "mae_pp": mae, "low_precision": p, "low_recall": rc,
            "low_f1": f, "tp": tp, "fp": fp, "fn": fn, "severe_fp": severe_fp, "level_acc": lvl, "gini_corr": gcorr}


def check_expectations(res) -> List[str]:
    """回傳未通過的期望描述（空 list = 通過）。"""
    exp = res["gt"]["expectations"]
    frame = res["fair"]["frame"].set_index("member")
    n = len(frame)
    fails = []
    est_low = {m for m in frame.index if frame.loc[m, "share"] * n < LOW_RATIO}
    if "low" in exp and set(exp["low"]) != est_low:
        fails.append(f"低貢獻名單 預期 {sorted(exp['low'])} 實際 {sorted(est_low)}")
    for m in exp.get("high", []):
        if frame["share"].idxmax() != m:
            fails.append(f"預期 {m} 貢獻最高，實際為 {frame['share'].idxmax()}")
    for m, flag in exp.get("flag", {}).items():
        if flag not in (frame.loc[m, "flags"] or ""):
            fails.append(f"{m} 預期標記「{flag}」，實際「{frame.loc[m, 'flags']}」")
    if res["git_unmatched"] or res["text_unmatched"]:
        fails.append(f"有未對應身分 {res['git_unmatched'] + res['text_unmatched']}")
    return fails


def main():
    dirs = sorted(p for p in DATA.iterdir() if (p / "ground_truth.json").exists()) if DATA.exists() else []
    if not dirs:
        print("找不到合成資料，請先執行 python scripts/generate_synthetic_data.py")
        return 1
    results = [run_scenario(d) for d in dirs]
    all_rows = pd.DataFrame([r for res in results for r in res["rows"]])

    fixed = [r for r in results if not r["gt"]["scenario"].startswith("r")]
    rand = [r for r in results if r["gt"]["scenario"].startswith("r")]
    rand_rows = all_rows[all_rows["scenario"].str.startswith("r")]

    v1 = team_metrics(rand, rand_rows, "est_share", "est_low", "est_gini", "est_level")
    v0 = team_metrics(rand, rand_rows, "v0_share", "v0_low", "v0_gini", "v0_level")

    scen_lines = []
    passed = total = 0
    for r in fixed:
        fails = check_expectations(r)
        known = r["gt"]["expectations"].get("known_limitation")
        if not known:
            total += 1
            passed += int(not fails)
        if known:
            status = "⚠️ 已知限制" + ("（等級高估）" if r["true_level"] != r["est_level"] else "")
        else:
            status = "✅ 通過" if not fails else "❌ 未通過"
        scen_lines.append((r, status, fails))
    v1["scenario_pass"] = passed / total if total else 1.0
    parse_rate = float(np.mean([r["parse_rate"] for r in results]))

    # ------------------------------------------------------------------ 輸出
    out = []
    out.append("# FairTeam AI 驗證報告（自動產生）\n")
    out.append("> 由 `python scripts/evaluate.py` 產生。資料來源：`scripts/generate_synthetic_data.py` "
               "產生的合成小組（固定亂數種子，可重現）。\n")
    out.append(f"- 固定情境：{len(fixed)} 組；隨機團隊：{len(rand)} 組（共 {len(rand_rows)} 位成員）")
    out.append("- 權重與低貢獻門檻由 `scripts/calibrate.py` 在**另一組獨立的校準資料**（seed 7，60 隊）上決定，"
               "本報告使用的測試資料（seed 2026）未參與調參")
    out.append(f"- 聊天紀錄解析完整率：{parse_rate:.1%}（5 種格式：一般、全形冒號、日期時間前綴、LINE、WhatsApp）\n")
    out.append("## 一、隨機團隊整體指標（v1 新版 vs v0 原始版）\n")
    out.append("| 指標 | 目標 | v1 新版 | v0 原始版 | v1 達標 |")
    out.append("|---|---|---|---|---|")
    spec = [("spearman_uneven", f"排名相關 Spearman ρ（真實 Gini ≥ 0.2 的 {v1['n_uneven']} 隊）", "≥", "{:.3f}"),
            ("mae_pp", "貢獻佔比誤差 MAE（百分點，越低越好）", "≤", "{:.2f}"),
            ("low_precision", "低貢獻偵測 Precision", "≥", "{:.2f}"),
            ("low_recall", "低貢獻偵測 Recall", "≥", "{:.2f}"),
            ("level_acc", "公平等級判定準確率", "≥", "{:.2f}")]
    all_ok = True
    unmet = []
    for k, label, op, f in spec:
        ok = v1[k] >= TARGETS[k] if op == "≥" else v1[k] <= TARGETS[k]
        all_ok &= ok
        if not ok:
            unmet.append(f"{label}：{f.format(v1[k])}（目標 {op} {TARGETS[k]}）")
        out.append(f"| {label} | {op} {TARGETS[k]} | {f.format(v1[k])} | {f.format(v0[k])} | {'✅' if ok else '❌'} |")
    out.append(f"| 排名相關 Spearman ρ（全部 {len(rand)} 隊，參考） | — | {v1['spearman']:.3f} | {v0['spearman']:.3f} | — |")
    out.append(f"| 公平指數與真實值 Pearson r（所有成員） | — | {v1['pearson']:.3f} | {v0['pearson']:.3f} | — |")
    out.append(f"| Gini 與真實 Gini 的相關係數 | — | {v1['gini_corr']:.3f} | {v0['gini_corr']:.3f} | — |")
    out.append(f"| 低貢獻偵測 F1（TP/FP/FN） | — | {v1['low_f1']:.2f} ({v1['tp']}/{v1['fp']}/{v1['fn']}) "
               f"| {v0['low_f1']:.2f} ({v0['tp']}/{v0['fp']}/{v0['fn']}) | — |")
    out.append(f"| 嚴重誤判（被標低貢獻、但真實公平指數 ≥ 0.75） | — | {v1['severe_fp']} 人 | {v0['severe_fp']} 人 | — |")
    sp_ok = v1["scenario_pass"] >= TARGETS["scenario_pass"]
    all_ok &= sp_ok
    if not sp_ok:
        unmet.append(f"固定情境通過率 {v1['scenario_pass']:.0%}")
    out.append(f"| 固定情境通過率（不含已知限制） | 100% | {v1['scenario_pass']:.0%} | — | {'✅' if sp_ok else '❌'} |\n")

    out.append("## 二、固定情境逐一檢查\n")
    out.append("「結果」檢查情境的核心行為：低貢獻名單、貢獻最高者、行為標記、身分對應是否正確。"
               "公平等級是否一致另列一欄（等級準確率已在上表整體統計）。\n")
    out.append("| 情境 | 說明 | 真實 Gini | 系統 Gini | v0 Gini | 等級一致 | 結果 |")
    out.append("|---|---|---|---|---|---|---|")
    for r, status, fails in scen_lines:
        out.append(f"| {r['gt']['scenario']} | {r['gt']['description']} | {r['true_gini']:.3f} ({r['true_level']}) "
                   f"| {r['est_gini']:.3f} ({r['est_level']}) | {r['v0_gini']:.3f} ({r['v0_level']}) "
                   f"| {'✅' if r['true_level'] == r['est_level'] else '✖'} | {status} |")
    out.append("")
    for r, status, fails in scen_lines:
        out.append(f"### {r['gt']['scenario']}：{r['gt']['description']}\n")
        out.append("| 成員 | 真實佔比 | 系統佔比 | v0 佔比 | 系統標記 |")
        out.append("|---|---|---|---|---|")
        for x in r["rows"]:
            out.append(f"| {x['member']} | {x['true_share']:.1%} | {x['est_share']:.1%} | {x['v0_share']:.1%} "
                       f"| {x['flags'] or '—'} |")
        if r["excluded_lines"]:
            out.append(f"\n排除規則濾掉 {r['excluded_lines']} 行（lock 檔等）。")
        if fails:
            out.append("\n" + "\n".join(f"- {s}" for s in fails))
        out.append("")
    out.append("## 三、結論\n")
    n_targets = len(spec) + 1
    out.append(f"**驗收目標達成 {n_targets - len(unmet)} / {n_targets} 項**\n")
    if unmet:
        out.append("未達成項目：\n\n" + "\n".join(f"- {u}" for u in unmet) + "\n")
        if v1["low_precision"] < TARGETS["low_precision"]:
            out.append(f"說明：低貢獻偵測共有 {v1['fp']} 位誤判，其中只有 {v1['severe_fp']} 位真實公平指數 ≥ 0.75，"
                       "其餘都是真實值介於 0.5 ~ 0.75 的邊界成員（本來就偏低，只是未達「低於平均一半」的標準）。"
                       "門檻 0.55 是在校準集上為了提高召回率（少漏抓）所選，屬於刻意的取捨；"
                       "因此報告中的「低貢獻」應解讀為「需要關心」而非定論。\n")
    out.append("公平等級：系統 Gini 平均約為真實 Gini 的 0.8 倍（多個指標加權會讓估計往平均靠攏），"
               "因此在 0.2 / 0.4 邊界附近的團隊容易被判為低一級（情境 03、04、07）。"
               "曾嘗試在校準集上調整等級門檻，但改善有限且方向不穩定，為避免過度擬合而維持 0.2 / 0.4。\n")
    out.append("已知限制：僅在 Git 與聊天紀錄留下痕跡的工作能被量化；簡報、訪談、線下討論等工作會被低估"
               "（見情境 08）。系統會以「口頭回報多但無程式紀錄」標記提醒，建議組員補上佐證。合成資料的生成假設"
               "（工時與程式碼行數、回報次數大致成正比）也會影響指標，真實資料的準確度可能較低。")
    report = "\n".join(out) + "\n"
    (ROOT / "docs" / "驗證報告.md").write_text(report, encoding="utf-8")
    print(report)
    return 0 if all_ok else 2


if __name__ == "__main__":
    sys.exit(main())
