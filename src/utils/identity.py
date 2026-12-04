"""
身分對應（Identity Resolution）

同一位組員在 Git 與聊天紀錄中常以不同名稱出現，例如：
    王小明 / wangxm / Xiaoming Wang / xm.wang@gmail.com

使用者可提供別名表，每行一位成員：
    王小明 = wangxm, Xiaoming Wang, xm.wang@gmail.com
    陳小華 = chenxh
沒有 "=" 的行視為只有本名。
"""
from __future__ import annotations

import re
from typing import Dict, Iterable, List, Optional


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", str(s)).strip().lower()


def parse_alias_text(text: str) -> Dict[str, List[str]]:
    """把別名文字轉成 {本名: [別名, ...]}。"""
    mapping: Dict[str, List[str]] = {}
    for raw in (text or "").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "=" in line:
            name, rest = line.split("=", 1)
            aliases = [a.strip() for a in re.split(r"[,，;；]", rest) if a.strip()]
        else:
            name, aliases = line, []
        name = name.strip()
        if name:
            mapping.setdefault(name, [])
            mapping[name].extend(a for a in aliases if a not in mapping[name])
    return mapping


class IdentityResolver:
    """將 Git 作者 / Email / 聊天暱稱對應回組員本名。"""

    def __init__(self, members: Iterable[str], aliases: Optional[Dict[str, List[str]]] = None):
        self.members: List[str] = [m.strip() for m in members if m and m.strip()]
        self._exact: Dict[str, str] = {}
        for m in self.members:
            self._exact[_norm(m)] = m
        for canonical, alias_list in (aliases or {}).items():
            canonical = canonical.strip()
            if canonical not in self.members:
                self.members.append(canonical)
                self._exact[_norm(canonical)] = canonical
            for a in alias_list:
                self._exact[_norm(a)] = canonical

    def resolve(self, *candidates: Optional[str]) -> Optional[str]:
        """
        依序嘗試每個候選字串（例如 author name、author email）。
        1) 完全相符（不分大小寫）優先
        2) 否則只有在「唯一」成員名稱出現在候選字串中時才採用，
           避免舊版 str.contains 造成「小明」同時匹配「王小明」「李小明」的誤判。
        """
        cands = [_norm(c) for c in candidates if c]
        for c in cands:
            if c in self._exact:
                return self._exact[c]
        for c in cands:
            hits = {canon for key, canon in self._exact.items() if len(key) >= 2 and key in c}
            if len(hits) == 1:
                return hits.pop()
        return None
