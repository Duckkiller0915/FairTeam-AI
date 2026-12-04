"""
報告生成

- 預設：規則式報告（完全離線，不傳送任何資料）
- 可選：LLM 強化（Gemini / OpenAI）。為保護隱私，只送出「去識別化的統計摘要」
  （成員以 成員A / 成員B 代稱，不送出聊天原文），LLM 回覆後再在本地換回真名。
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:  # pragma: no cover
    pass

try:
    from fairness_engine.calculator import DIM_LABELS
except ImportError:  # pragma: no cover
    from src.fairness_engine.calculator import DIM_LABELS  # type: ignore


def _member_suggestions(flags: str) -> list:
    tips = []
    if "低貢獻" in flags:
        tips.append("與組員確認目前認領的任務，訂出下次會議前可交付的具體成果（例如一個功能或一份文件）。")
    if "負擔過重" in flags:
        tips.append("將部分工作拆分給其他成員，並安排一次程式碼導讀，避免知識與負擔集中在一人。")
    if "溝通活躍但實作偏少" in flags:
        tips.append("溝通協調也是貢獻；建議把協調成果具體化（會議紀錄、任務看板），並認領可驗收的實作項目。")
    if "口頭回報多但無程式紀錄" in flags:
        tips.append("若完成的是簡報、文件或設計等非程式工作，建議上傳到共用資料夾或 Repo 作為佐證。")
    if "默默做事型" in flags:
        tips.append("貢獻可能被低估；建議在群組中定期簡短回報進度，讓其他人了解工作量。")
    if "多次延遲訊號" in flags:
        tips.append("出現多次延遲或缺席訊號，建議主動說明困難並重新協調期限。")
    return tips


def build_rule_report(fairness: Dict[str, Any]) -> str:
    summary = fairness.get("summary")
    if summary is None or summary.empty:
        return "無法生成報告，資料不足。"
    gini = fairness.get("gini", 0.0)
    level = fairness.get("level", "")
    n = len(summary)
    weights = fairness.get("weights_used", {})

    lines = [
        "### FairTeam AI 貢獻分析報告",
        "",
        f"**整體不公平程度（Gini 係數）**：{gini}（{level}），團隊人數 {n} 人，平均分攤 = {100 / n:.1f}%",
        "",
        "#### 評分說明",
        "- Gini 0.00 ~ 0.20：相當公平；0.20 ~ 0.40：輕微不均；0.40 以上：明顯不公平，建議介入",
        "- **貢獻佔比**：成員在各維度佔全組比例的加權平均，所有成員加總為 100%",
        "- **公平指數**：貢獻佔比 ÷ 平均分攤；1.0 代表剛好平均，低於 0.55 標記為「低貢獻」、高於 1.6 標記為「負擔過重」",
        "- 本次使用的維度與權重：" + "、".join(f"{DIM_LABELS.get(k, k)} {w:.0%}" for k, w in weights.items()),
        "",
        "#### 各成員貢獻摘要",
    ]
    for _, r in summary.iterrows():
        flags = r.get("flags", "") or ""
        lines += [
            "",
            f"**{r['member']}** — 貢獻佔比 {r['total_score']}%（公平指數 {r['fair_ratio']}）"
            + (f"　⚠️ {flags}" if flags else ""),
            f"- 有效程式碼行數 {int(r['lines_changed'])}、Commit {int(r['commits'])} 次、活躍 {int(r['active_days'])} 天",
            f"- 發言 {int(r['messages'])} 則，其中完成任務回報 {int(r['task_mentions'])} 則",
        ]
        for tip in _member_suggestions(flags):
            lines.append(f"- 建議：{tip}")

    lines += ["", "#### 團隊調解建議"]
    team = []
    if gini >= 0.4:
        team.append("貢獻差距明顯，建議召開一次 30 分鐘的對齊會議，以本報告數據為基礎重新分配剩餘工作，必要時與指導老師討論。")
    elif gini >= 0.2:
        team.append("存在輕微不均，建議在下一個里程碑前調整分工，讓公平指數偏低的成員承接明確的任務。")
    else:
        team.append("整體分工相當平均，請維持目前的協作模式。")
    team += [
        "每週固定 10 分鐘進度同步，並使用任務看板（GitHub Projects / Trello）記錄誰負責什麼。",
        "非程式工作（簡報、文件、訪談、設計）請留下可檢視的產出，避免被系統低估。",
        "本報告僅為客觀參考，請與全體組員共同檢視後再決定是否提交給老師。",
    ]
    lines += [f"{i}. {t}" for i, t in enumerate(team, 1)]
    return "\n".join(lines) + "\n"


def _anonymized_payload(fairness: Dict[str, Any]):
    summary = fairness["summary"]
    mapping = {}
    rows = []
    for i, (_, r) in enumerate(summary.iterrows()):
        alias = f"成員{chr(ord('A') + i)}"
        mapping[alias] = r["member"]
        rows.append({
            "member": alias, "share_pct": float(r["total_score"]), "fair_ratio": float(r["fair_ratio"]),
            "effective_lines": int(r["lines_changed"]), "commits": int(r["commits"]),
            "active_days": int(r["active_days"]), "messages": int(r["messages"]),
            "task_reports": int(r["task_mentions"]), "flags": r.get("flags", ""),
        })
    payload = {"gini": fairness["gini"], "level": fairness["level"], "members": rows}
    return payload, mapping


PROMPT = """你是一位溫和、中立的大學專題課程助教。以下是一個學生小組的貢獻統計（已去識別化）：
{data}

請用繁體中文撰寫：
1. 每位成員 2~3 句的貢獻摘要（指出優勢與可改進之處，避免指責語氣）
2. 3~5 點具體、可執行的團隊調解建議
3. 一段提醒：數據無法反映線下討論、簡報與設計等非程式貢獻
請使用 Markdown，成員一律以代稱稱呼。"""


def call_llm(prompt: str, provider: Optional[str] = None) -> str:
    provider = (provider or os.getenv("LLM_PROVIDER", "gemini")).split("#")[0].strip().lower()
    if provider == "openai":
        from openai import OpenAI
        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        resp = client.chat.completions.create(
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            messages=[{"role": "user", "content": prompt}], temperature=0.3)
        return resp.choices[0].message.content or ""
    import google.generativeai as genai
    genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
    model = genai.GenerativeModel(os.getenv("GEMINI_MODEL", "gemini-1.5-flash"))
    return model.generate_content(prompt).text


def generate_report(fairness_result: Dict[str, Any], use_llm: bool = False,
                    provider: Optional[str] = None) -> str:
    report = build_rule_report(fairness_result)
    if not use_llm or fairness_result.get("summary") is None or fairness_result["summary"].empty:
        return report
    try:
        payload, mapping = _anonymized_payload(fairness_result)
        text = call_llm(PROMPT.format(data=json.dumps(payload, ensure_ascii=False, indent=1)), provider)
        for alias, real in mapping.items():
            text = text.replace(alias, real)
        return report + "\n---\n### 🤖 AI 進階分析\n\n" + text
    except Exception as e:  # noqa: BLE001
        return report + f"\n---\n*（LLM 分析未執行：{type(e).__name__}: {e}。已改用規則式報告。）*\n"
