import io
import random
import subprocess

import pandas as pd
import pytest

from fairness_engine.calculator import calculate_fairness, gini_coefficient, fairness_level
from git_analyzer.analyzer import analyze_repo, is_excluded, classify_file, _resolve_rename
from llm_report.generator import generate_report, _anonymized_payload
from text_analyzer.analyzer import analyze_text, parse_line, classify_message
from utils.identity import IdentityResolver, parse_alias_text


# ------------------------------------------------------------------ Gini / 公平計算
def test_gini_bounds():
    assert gini_coefficient([1, 1, 1]) == 0
    assert gini_coefficient([0, 0, 0]) == 0
    assert gini_coefficient([0, 0, 1]) == pytest.approx(1.0)        # 一人包辦 → 1（已做小樣本修正）
    assert 0 < gini_coefficient([1, 2, 3]) < 1


def test_gini_small_differences_stay_small():
    """v0 的 min-max 會把 100/101/102 放大成 0/0.5/1；新版應接近 0。"""
    git = {"dataframe": pd.DataFrame({"author": ["A", "B", "C"], "commits": [10, 10, 10],
                                      "lines_changed": [100, 101, 102], "active_days": [5, 5, 5]})}
    res = calculate_fairness(git, None, ["A", "B", "C"])
    assert res["gini"] < 0.02
    assert res["level"] == "相當公平"
    assert res["summary"]["total_score"].sum() == pytest.approx(100, abs=0.2)


def test_missing_chat_redistributes_weights():
    git = {"dataframe": pd.DataFrame({"author": ["A", "B"], "commits": [5, 5],
                                      "lines_changed": [50, 50], "active_days": [3, 3]})}
    res = calculate_fairness(git, None, ["A", "B"])
    assert set(res["weights_used"]) == {"lines_changed", "commits", "active_days"}
    assert sum(res["weights_used"].values()) == pytest.approx(1.0, abs=0.01)


def test_free_rider_flagged():
    git = {"dataframe": pd.DataFrame({"author": ["A", "B", "C"], "commits": [20, 18, 1],
                                      "lines_changed": [900, 800, 20], "active_days": [12, 11, 1]})}
    res = calculate_fairness(git, None, ["A", "B", "C"])
    flags = dict(zip(res["summary"]["member"], res["summary"]["flags"]))
    assert "低貢獻" in flags["C"]
    assert "低貢獻" not in flags["A"]


def test_fairness_levels():
    assert fairness_level(0.1) == "相當公平"
    assert fairness_level(0.3) == "輕微不均"
    assert fairness_level(0.5) == "明顯不公平"


# ------------------------------------------------------------------ 身分對應
def test_alias_parsing_and_resolution():
    al = parse_alias_text("王小明 = wangxm, xm@gmail.com\n陳小華\n# 註解")
    r = IdentityResolver(["王小明", "陳小華"], al)
    assert r.resolve("WangXM") == "王小明"
    assert r.resolve("someone", "xm@gmail.com") == "王小明"
    assert r.resolve("陳小華") == "陳小華"
    assert r.resolve("stranger") is None


def test_ambiguous_substring_not_matched():
    r = IdentityResolver(["小明", "王小明"])
    # 「李小明」只包含「小明」→ 唯一匹配
    assert r.resolve("李小明") == "小明"
    # 「王小明的筆電」同時包含兩個名字 → 不確定，不亂配
    assert r.resolve("王小明的筆電") is None


# ------------------------------------------------------------------ 文字分析
@pytest.mark.parametrize("line,speaker,text", [
    ("王小明: 我寫完了", "王小明", "我寫完了"),
    ("王小明：我寫完了", "王小明", "我寫完了"),
    ("2024/03/01 10:30 王小明: 會議 10:30 開始", "王小明", "會議 10:30 開始"),
    ("[2024-03-01 10:30] 陳小華: ok", "陳小華", "ok"),
    ("10:30\t林小美\t簡報做好了", "林小美", "簡報做好了"),
    ("01/03/2024, 10:30 - 林小美: hi", "林小美", "hi"),
    ("下午3:05\t林小美\t好", "林小美", "好"),
])
def test_parse_formats(line, speaker, text):
    assert parse_line(line) == (speaker, text)


def test_parse_skips_system_and_continuation():
    assert parse_line("2024/03/01（五）") is None
    assert parse_line("[LINE] 專題的聊天記錄") is None
    assert parse_line("這是上一則的第二行") == (None, "這是上一則的第二行")


def test_negation_not_counted_as_done():
    assert classify_message("登入功能寫完了")["task_report"]
    assert not classify_message("我還沒寫完")["task_report"]
    assert classify_message("這個交給我")["commitment"]


def test_analyze_text_uploaded_file_and_continuation():
    content = "王小明: 我寫完 API 了\n補充一下細節\n陳小華：收到\n".encode("utf-8")
    res = analyze_text(io.BytesIO(content), ["王小明", "陳小華"])
    df = res["dataframe"].set_index("speaker")
    assert df.loc["王小明", "messages"] == 1          # 續行不算新訊息
    assert df.loc["王小明", "task_mentions"] == 1
    assert "Unknown" not in df.index


def test_sample_chat_file():
    res = analyze_text("data/sample_chat.txt", ["王小明", "陳小華", "林小美"])
    assert res["dataframe"]["messages"].sum() == 9
    assert res["unmatched"] == []


# ------------------------------------------------------------------ Git 分析
def test_exclusion_rules():
    assert is_excluded("web/package-lock.json")
    assert is_excluded("node_modules/react/index.js")
    assert is_excluded("static/js/app.min.js")
    assert is_excluded("web/vendor/chart.js")
    assert not is_excluded("src/app.py")
    assert classify_file("tests/test_api.py") == "test"
    assert classify_file("docs/guide.md") == "docs"
    assert _resolve_rename("src/{old => new}/a.py") == "src/new/a.py"


def _git(repo, *args, env=None):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, env=env)


@pytest.fixture
def tiny_repo(tmp_path):
    import os
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    def commit(name, email, path, lines, date):
        f = repo / path
        f.parent.mkdir(parents=True, exist_ok=True)
        with open(f, "a", encoding="utf-8") as fh:
            fh.write("".join(f"line {random.random()}\n" for _ in range(lines)))
        env = {**os.environ, "GIT_AUTHOR_NAME": name, "GIT_AUTHOR_EMAIL": email, "GIT_COMMITTER_NAME": name,
               "GIT_COMMITTER_EMAIL": email, "GIT_AUTHOR_DATE": date, "GIT_COMMITTER_DATE": date}
        _git(repo, "add", "-A", env=env)
        _git(repo, "commit", "-q", "-m", f"edit {path}", env=env)
    commit("wangxm", "xm@gmail.com", "src/a.py", 100, "2026-09-01T10:00:00+08:00")
    commit("Laptop", "xm@lab.local", "src/b.py", 50, "2026-09-02T10:00:00+08:00")
    commit("chenxh", "xh@gmail.com", "src/c.py", 30, "2026-09-03T10:00:00+08:00")
    commit("chenxh", "xh@gmail.com", "package-lock.json", 5000, "2026-09-03T11:00:00+08:00")
    commit("chenxh", "xh@gmail.com", "src/big.py", 2000, "2026-09-04T11:00:00+08:00")
    return repo


def test_analyze_repo_end_to_end(tiny_repo):
    members = ["王小明", "陳小華"]
    r = IdentityResolver(members, {"王小明": ["wangxm", "xm@lab.local"], "陳小華": ["chenxh"]})
    res = analyze_repo(str(tiny_repo), resolver=r)
    assert res["error"] is None
    df = res["dataframe"].set_index("author")
    assert df.loc["王小明", "commits"] == 2                # 兩個身分被合併
    assert df.loc["王小明", "lines_changed"] == 150
    assert df.loc["陳小華", "all_lines"] == 7030
    assert df.loc["陳小華", "raw_lines"] == 2030            # lock 檔被排除
    assert df.loc["陳小華", "lines_changed"] == 830         # 2000 行的 commit 被限制在 800
    assert res["excluded_lines"] == 5000
    assert res["unmatched"] == []
    fair = calculate_fairness(res, None, members)
    assert len(fair["summary"]) == 2


def test_analyze_repo_bad_path():
    res = analyze_repo("Z:/definitely/not/here")
    assert res["error"]
    assert res["dataframe"].empty


# ------------------------------------------------------------------ 報告
def test_report_and_anonymization():
    git = {"dataframe": pd.DataFrame({"author": ["王小明", "陳小華"], "commits": [10, 1],
                                      "lines_changed": [500, 10], "active_days": [6, 1]})}
    fair = calculate_fairness(git, None, ["王小明", "陳小華"])
    report = generate_report(fair)
    assert "王小明" in report and "調解建議" in report
    payload, mapping = _anonymized_payload(fair)
    assert "王小明" not in str(payload)                    # 送給 LLM 的資料不含真名
    assert set(mapping.values()) == {"王小明", "陳小華"}


def test_llm_failure_falls_back(monkeypatch):
    import llm_report.generator as gen
    monkeypatch.setattr(gen, "call_llm", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no key")))
    git = {"dataframe": pd.DataFrame({"author": ["A", "B"], "commits": [1, 1],
                                      "lines_changed": [1, 1], "active_days": [1, 1]})}
    out = gen.generate_report(calculate_fairness(git, None, ["A", "B"]), use_llm=True)
    assert "LLM 分析未執行" in out
