"""
聊天 / 會議紀錄分析

支援格式（可混用）：
    王小明: 內容                      （半形冒號）
    王小明：內容                      （全形冒號）
    2024/03/01 10:30 王小明: 內容      （前置日期時間；舊版會把「10」誤當成發言者）
    [2024-03-01 10:30] 王小明: 內容
    10:30\t王小明\t內容               （LINE 匯出 txt）
    01/03/2024, 10:30 - 王小明: 內容   （WhatsApp 匯出）
沒有發言者的行視為上一則訊息的續行，不會被算成「Unknown」的一則新訊息。

訊息分類（以關鍵字規則，含否定詞排除）：
    task_reports : 回報已完成的工作（「寫完了」「已提交」「修好」…）
    commitments  : 認領工作（「我來」「我負責」…）
    delays       : 拖延 / 缺席訊號（「沒空」「晚點」「忘了」…）
"""
from __future__ import annotations

import io
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import pandas as pd

try:
    from utils.identity import IdentityResolver
except ImportError:  # pragma: no cover
    from src.utils.identity import IdentityResolver  # type: ignore

COMPLETION_KW = [
    "完成", "做完", "寫完", "寫好", "做好", "改好", "修好", "弄好", "整理好", "搞定", "測完", "跑完",
    "已提交", "提交了", "已上傳", "上傳了", "推上去", "push", "已更新", "更新了", "補上", "解決了",
    "處理了", "處理好", "處理完",
    "merge", "done", "finished", "fixed", "implemented", "pushed",
]
COMMITMENT_KW = ["我來", "我負責", "我會", "交給我", "我處理", "我去", "i'll", "i will"]
DELAY_KW = ["沒空", "在忙", "晚點", "忘了", "來不及", "下次", "明天再", "抱歉", "不好意思", "還沒", "sorry"]
NEGATION_KW = ["還沒", "沒有", "尚未", "沒做", "未完成", "沒完成", "不會", "沒辦法", "沒寫", "not yet", "didn't"]

_DATE = r"(?:\d{4}[/.\-]\d{1,2}[/.\-]\d{1,2}|\d{1,2}/\d{1,2}/\d{2,4})"
_TIME = r"(?:(?:上午|下午|早上|晚上|AM|PM)\s*)?\d{1,2}:\d{2}(?::\d{2})?(?:\s*(?:AM|PM|am|pm))?"
_WEEKDAY = r"(?:\s*[（(][一二三四五六日天MonTueWdhFriSatSun]{1,3}[)）])?"
_PREFIX = rf"^\s*[\[(（]?\s*(?:{_DATE}{_WEEKDAY})?[\s,，T]*(?:{_TIME})?\s*[\])）]?\s*(?:[-–—]\s*)?"
GENERIC_RE = re.compile(_PREFIX + r"(?P<speaker>[^:：\t\[\]]{1,40}?)\s*[:：]\s*(?P<text>.*)$")
LINE_TAB_RE = re.compile(rf"^\s*{_TIME}\t(?P<speaker>[^\t]+)\t(?P<text>.*)$")
DATE_HEADER_RE = re.compile(rf"^\s*{_DATE}{_WEEKDAY}\s*$")
SYSTEM_HINTS = ["[line]", "聊天記錄", "儲存日期", "已收回訊息", "加入聊天", "離開聊天", "邀請",
                "end-to-end encrypted", "<media omitted>", "已傳送貼圖", "已傳送照片"]


def _read_content(source: Union[None, str, bytes, Path, io.IOBase]) -> str:
    if source is None:
        return ""
    if isinstance(source, bytes):
        return source.decode("utf-8-sig", errors="ignore")
    if isinstance(source, Path) or (isinstance(source, str) and "\n" not in source and len(source) < 260
                                    and Path(source).is_file()):
        return Path(source).read_text(encoding="utf-8-sig", errors="ignore")
    if isinstance(source, str):
        return source
    data = source.read()
    if hasattr(source, "seek"):
        try:
            source.seek(0)  # 讓 Streamlit 的 UploadedFile 可以重複讀取
        except Exception:  # noqa: BLE001
            pass
    return data.decode("utf-8-sig", errors="ignore") if isinstance(data, bytes) else str(data)


def parse_line(line: str):
    """回傳 (speaker, text)；若為續行回傳 (None, text)；若為系統訊息/日期標題回傳 None。"""
    s = line.strip()
    if not s:
        return None
    low = s.lower()
    if DATE_HEADER_RE.match(s) or any(h in low for h in SYSTEM_HINTS):
        return None
    m = LINE_TAB_RE.match(s) or GENERIC_RE.match(s)
    if m:
        speaker = m.group("speaker").strip()
        # 發言者不應是純數字、網址或過長句子
        if speaker and not re.fullmatch(r"[\d\s:/.\-]+", speaker) and "http" not in speaker.lower():
            return speaker, m.group("text").strip()
    return None, s


def _has_any(text: str, kws: List[str]) -> bool:
    t = text.lower()
    return any(k in t for k in kws)


def classify_message(text: str) -> Dict[str, bool]:
    negated = _has_any(text, NEGATION_KW)
    return {
        "task_report": _has_any(text, COMPLETION_KW) and not negated,
        "commitment": _has_any(text, COMMITMENT_KW),
        "delay": _has_any(text, DELAY_KW),
    }


def analyze_text(source, members: Optional[List[str]] = None,
                 resolver: Optional[IdentityResolver] = None) -> Dict[str, Any]:
    """
    source 可為：Streamlit UploadedFile / 任何 file-like / bytes / 檔案路徑 / 純文字字串
    """
    empty = {"dataframe": pd.DataFrame(), "messages": pd.DataFrame(), "unmatched": [], "raw": {}}
    if source is None:
        return {**empty, "error": None}
    try:
        content = _read_content(source)
    except Exception as e:  # noqa: BLE001
        return {**empty, "error": str(e)}

    if resolver is None and members:
        resolver = IdentityResolver(members)

    stats = defaultdict(lambda: {"messages": 0, "words": 0, "task_mentions": 0,
                                 "commitments": 0, "delays": 0})
    msgs: List[Dict[str, Any]] = []
    unmatched = set()
    last_speaker = None

    for raw in content.splitlines():
        parsed = parse_line(raw)
        if parsed is None:
            continue
        speaker, text = parsed
        if speaker is None:
            # 續行：只加字數到上一位發言者
            if last_speaker is not None:
                stats[last_speaker]["words"] += len(text)
                if msgs:
                    msgs[-1]["text"] += "\n" + text
            continue
        if resolver is not None:
            canon = resolver.resolve(speaker)
            if canon is None:
                unmatched.add(speaker)
                canon = speaker
        else:
            canon = speaker
        last_speaker = canon
        c = classify_message(text)
        st = stats[canon]
        st["messages"] += 1
        st["words"] += len(text)
        st["task_mentions"] += int(c["task_report"])
        st["commitments"] += int(c["commitment"])
        st["delays"] += int(c["delay"])
        msgs.append({"speaker": canon, "text": text, **c})

    records = [{"speaker": k, **v} for k, v in stats.items()]
    df = pd.DataFrame(records)
    if not df.empty:
        df = df.sort_values("messages", ascending=False).reset_index(drop=True)
    return {
        "dataframe": df,
        "messages": pd.DataFrame(msgs),
        "unmatched": sorted(unmatched),
        "raw": {k: dict(v) for k, v in stats.items()},
        "error": None,
    }
