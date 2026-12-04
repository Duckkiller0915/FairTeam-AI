"""
Git 貢獻分析

改進重點（相對於 v0）：
- 排除 lock 檔、壓縮檔、建置產物、第三方函式庫、資料檔等「非人工撰寫」內容，避免行數灌水
- 單一 commit 的有效行數設上限，降低一次貼上大量程式碼 / 搬移資料夾造成的偏差
- 略過 merge commit，避免重複計算
- 透過 IdentityResolver 合併同一人的多個 Git 身分
- 額外統計活躍天數、檔案類型（程式 / 測試 / 文件）與每筆 commit 時間序列
- 改用 `git log --numstat`（不需逐一計算 diff，比 PyDriller 快數十倍）
"""
from __future__ import annotations

import fnmatch
import re
import shutil
import subprocess
import tempfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any, Dict, Iterator, List, Optional

import pandas as pd

try:
    from utils.identity import IdentityResolver
except ImportError:  # pragma: no cover
    from src.utils.identity import IdentityResolver  # type: ignore

DEFAULT_EXCLUDE_PATTERNS: List[str] = [
    # lock / 相依套件鎖定檔
    "package-lock.json", "yarn.lock", "pnpm-lock.yaml", "poetry.lock", "pipfile.lock",
    "composer.lock", "cargo.lock", "go.sum", "gemfile.lock",
    # 壓縮 / 產生的檔案
    "*.min.js", "*.min.css", "*.map", "*.pyc", "*.lock",
    # 建置產物與套件資料夾
    "node_modules/*", "dist/*", "build/*", "venv/*", ".venv/*", "__pycache__/*",
    "*/node_modules/*", "*/dist/*", "*/build/*", "*/__pycache__/*",
    # 第三方 / vendored 程式碼
    "vendor/*", "*/vendor/*", "third_party/*", "*/third_party/*",
    # 大型資料檔
    "*.csv", "*.tsv", "*.xlsx", "*.xls", "*.parquet", "*.sqlite", "*.db",
]

CODE_EXT = {".py", ".js", ".ts", ".jsx", ".tsx", ".java", ".c", ".cpp", ".h", ".hpp", ".cs",
            ".go", ".rs", ".rb", ".php", ".kt", ".swift", ".html", ".css", ".scss", ".vue",
            ".sql", ".sh", ".ipynb", ".r", ".m", ".dart"}
DOC_EXT = {".md", ".rst", ".txt", ".tex", ".adoc"}

DEFAULT_COMMIT_LINE_CAP = 800


def is_excluded(path: str, patterns: Optional[List[str]] = None) -> bool:
    patterns = DEFAULT_EXCLUDE_PATTERNS if patterns is None else patterns
    p = path.replace("\\", "/").lower()
    name = PurePosixPath(p).name
    return any(fnmatch.fnmatch(p, pat) or fnmatch.fnmatch(name, pat) for pat in patterns)


def classify_file(path: str) -> str:
    p = path.replace("\\", "/").lower()
    ext = PurePosixPath(p).suffix
    if "test" in p and ext in CODE_EXT:
        return "test"
    if ext in DOC_EXT or p.startswith("docs/"):
        return "docs"
    if ext in CODE_EXT:
        return "code"
    return "other"


def _is_remote(path: str) -> bool:
    return bool(re.match(r"^(https?://|git@|ssh://|git://)", path.strip()))


def _resolve_rename(path: str) -> str:
    """numstat 的改名格式：'src/{old => new}/a.py' 或 'old.py => new.py' → 取新路徑。"""
    if "=>" not in path:
        return path
    m = re.match(r"^(.*)\{(.*) => (.*)\}(.*)$", path)
    if m:
        return (m.group(1) + m.group(3) + m.group(4)).replace("//", "/")
    return path.split(" => ", 1)[1]


def iter_commits(repo_path: str, since: Optional[datetime] = None,
                 to: Optional[datetime] = None) -> Iterator[Dict[str, Any]]:
    """產出 dict: name, email, date, msg, files=[(path, added, deleted)]，略過 merge commit。"""
    cmd = ["git", "-c", "core.quotepath=off", "-C", repo_path, "log", "--no-merges", "-M", "--numstat",
           "--encoding=UTF-8", "--format=%x1e%an%x1f%ae%x1f%aI%x1f%s"]
    if since:
        cmd.append(f"--since={since.isoformat()}")
    if to:
        cmd.append(f"--until={to.isoformat()}")
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.decode("utf-8", errors="replace").strip() or "git log 失敗")
    out = proc.stdout.decode("utf-8", errors="replace")
    for block in out.split("\x1e"):
        if not block.strip():
            continue
        header, _, body = block.partition("\n")
        name, email, date, msg = (header.split("\x1f") + ["", "", "", ""])[:4]
        files = []
        for line in body.splitlines():
            parts = line.split("\t")
            if len(parts) != 3:
                continue
            a, d, path = parts
            added = int(a) if a.isdigit() else 0      # 二進位檔顯示為 "-"
            deleted = int(d) if d.isdigit() else 0
            files.append((_resolve_rename(path), added, deleted))
        yield {"name": name, "email": email, "date": datetime.fromisoformat(date), "msg": msg, "files": files}


def analyze_repo(
    repo_path: str,
    since: Optional[datetime] = None,
    to: Optional[datetime] = None,
    resolver: Optional[IdentityResolver] = None,
    exclude_patterns: Optional[List[str]] = None,
    commit_line_cap: int = DEFAULT_COMMIT_LINE_CAP,
) -> Dict[str, Any]:
    """
    分析 Git Repository 的貢獻情況。

    repo_path 可以是本地路徑或遠端 URL（https://… / git@…，會先 clone 到暫存資料夾）。
    回傳:
        dataframe : 每位作者一列（all_lines = 未排除、未設上限的原始行數）
        timeline  : 每筆 commit 一列（作者、時間、有效行數），供視覺化
        unmatched : 無法對應到任何組員的 Git 身分（提醒使用者補別名）
        excluded_lines : 被排除規則濾掉的行數
    """
    empty = {"dataframe": pd.DataFrame(), "timeline": pd.DataFrame(), "unmatched": [],
             "excluded_lines": 0, "raw": {}}
    if not repo_path or not str(repo_path).strip():
        return {**empty, "error": "未提供 Repo 路徑"}
    repo_path = str(repo_path).strip()

    tmpdir = None
    try:
        if _is_remote(repo_path):
            tmpdir = tempfile.mkdtemp(prefix="fairteam_")
            proc = subprocess.run(["git", "clone", "--quiet", "--no-checkout", repo_path, tmpdir],
                                  capture_output=True, timeout=300)
            if proc.returncode != 0:
                raise RuntimeError("無法 clone：" + proc.stderr.decode("utf-8", errors="replace").strip())
            local = tmpdir
        else:
            local = repo_path
            if not Path(local).exists():
                raise FileNotFoundError(f"找不到路徑 {local}")
        commits = list(iter_commits(local, since, to))
    except Exception as e:  # noqa: BLE001
        return {**empty, "error": f"{type(e).__name__}: {e}"}
    finally:
        if tmpdir:
            shutil.rmtree(tmpdir, ignore_errors=True)

    stats = defaultdict(lambda: {
        "commits": 0, "insertions": 0, "deletions": 0, "all_lines": 0, "raw_lines": 0, "effective_lines": 0,
        "code_lines": 0, "test_lines": 0, "docs_lines": 0, "other_lines": 0,
        "files": set(), "days": set(), "identities": set(),
        "first_commit": None, "last_commit": None,
    })
    timeline: List[Dict[str, Any]] = []
    unmatched = set()
    excluded_total = 0

    for c in commits:
        name, email = c["name"], c["email"]
        if resolver is not None:
            author = resolver.resolve(name, email)
            if author is None:
                author = name or email or "Unknown"
                unmatched.add(f"{name} <{email}>")
        else:
            author = name or email or "Unknown"

        s = stats[author]
        s["identities"].add(f"{name} <{email}>")
        commit_lines = 0
        by_type: Dict[str, int] = defaultdict(int)
        for path, added, deleted in c["files"]:
            changed = added + deleted
            s["all_lines"] += changed
            if is_excluded(path, exclude_patterns):
                excluded_total += changed
                continue
            s["insertions"] += added
            s["deletions"] += deleted
            s["files"].add(path)
            commit_lines += changed
            by_type[classify_file(path)] += changed

        effective = min(commit_lines, commit_line_cap) if commit_line_cap else commit_lines
        ratio = (effective / commit_lines) if commit_lines else 0.0
        for t, v in by_type.items():
            s[f"{t}_lines"] += v * ratio
        s["commits"] += 1
        s["raw_lines"] += commit_lines
        s["effective_lines"] += effective

        d = c["date"]
        s["days"].add(d.date())
        if s["first_commit"] is None or d < s["first_commit"]:
            s["first_commit"] = d
        if s["last_commit"] is None or d > s["last_commit"]:
            s["last_commit"] = d
        timeline.append({"author": author, "date": d, "lines": effective, "msg": c["msg"][:80]})

    records = []
    for author, s in stats.items():
        records.append({
            "author": author,
            "commits": s["commits"],
            "insertions": s["insertions"],
            "deletions": s["deletions"],
            "all_lines": s["all_lines"],
            "raw_lines": s["raw_lines"],
            "lines_changed": s["effective_lines"],
            "code_lines": round(s["code_lines"]),
            "test_lines": round(s["test_lines"]),
            "docs_lines": round(s["docs_lines"]),
            "files_touched": len(s["files"]),
            "active_days": len(s["days"]),
            "first_commit": s["first_commit"],
            "last_commit": s["last_commit"],
            "identities": ", ".join(sorted(s["identities"])),
        })

    df = pd.DataFrame(records)
    if not df.empty:
        df = df.sort_values("lines_changed", ascending=False).reset_index(drop=True)
    tl = pd.DataFrame(timeline)
    if not tl.empty:
        tl["date"] = pd.to_datetime(tl["date"], utc=True)

    return {
        "dataframe": df,
        "timeline": tl,
        "unmatched": sorted(unmatched),
        "excluded_lines": excluded_total,
        "raw": {k: {**v, "files": sorted(v["files"]), "days": sorted(map(str, v["days"])),
                    "identities": sorted(v["identities"])} for k, v in stats.items()},
        "error": None,
    }
