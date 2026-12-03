"""
合成資料產生器（含標準答案 ground truth）

每個情境產生：
    data/synthetic/<情境>/repo/           真正的 Git repository（以 git fast-import 建立，含真實 diff）
    data/synthetic/<情境>/chat.txt        聊天紀錄（混合多種匯出格式）
    data/synthetic/<情境>/ground_truth.json

模擬原則：
- 每位成員有「真實投入工時」effort（標準答案），貢獻佔比 = effort / Σeffort
- 系統「看不到」effort，只能看到其副作用：commit、程式碼行數、聊天內容
- 加入真實世界的雜訊：
    個人寫程式風格差異（每小時行數、commit 頻率 ±40%）、
    線下工作（簡報 / 訪談不會出現在 Git）、聊天多寡與實際工作無關的「話量個性」、
    lock 檔灌水、一次貼上大量程式碼、同一人用兩個 Git 身分、最後一週爆肝
用法：
    python scripts/generate_synthetic_data.py              # 產生 8 個固定情境 + 40 組隨機團隊
    python scripts/generate_synthetic_data.py --random 100
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import subprocess
import sys
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "synthetic"
TZ = timezone(timedelta(hours=8))
PROJECT_START = datetime(2026, 9, 7, 9, 0, tzinfo=TZ)
PROJECT_WEEKS = 8

NAME_POOL = [
    ("王小明", "Xiaoming Wang", "xm.wang"), ("陳小華", "chenxh", "xh.chen"), ("林小美", "Mei Lin", "meilin"),
    ("張志豪", "zhihao", "zh.chang"), ("李佳穎", "Jiaying Li", "jy.li"), ("黃柏翰", "bohan-h", "bohan"),
    ("吳怡君", "yijun wu", "yjwu"), ("劉冠宇", "guanyu", "gy.liu"), ("蔡宜庭", "Yiting Tsai", "ytt"),
    ("楊承恩", "chengen", "ce.yang"), ("許雅婷", "Yating Hsu", "yating"), ("鄭家豪", "jiahao-cheng", "jhc"),
]
AREAS = {
    "backend": ["src/api/routes.py", "src/api/models.py", "src/api/db.py", "src/services/auth.py"],
    "frontend": ["web/app.js", "web/components/Login.jsx", "web/components/Dashboard.jsx", "web/style.css"],
    "data": ["src/analysis/pipeline.py", "src/analysis/features.py", "notebooks/eda.py"],
    "test": ["tests/test_api.py", "tests/test_auth.py", "tests/test_pipeline.py"],
    "docs": ["docs/report.md", "docs/user_guide.md", "README.md"],
}
CHAT_FORMATS = ["plain", "fullwidth", "datetime", "line", "whatsapp"]


@dataclass
class Member:
    name: str
    git_name: str
    email: str
    effort: float                       # 真實投入工時（標準答案）
    role: str = "backend"
    offline_ratio: float = 0.0          # 有多少比例的工作不在 Git（簡報、訪談…）
    lines_per_hour: float = 35.0        # 個人風格
    commits_per_hour: float = 0.35
    chattiness: float = 1.0             # 話量個性，與工作量無關
    report_rate: float = 1.0            # 會不會回報進度
    pattern: str = "steady"             # steady / last_minute
    alt_identity: Optional[str] = None  # 第二個 Git 身分（換電腦沒設定 user.name）
    fake_claims: int = 0                # 宣稱完成但實際沒做
    lockfile_dump: bool = False
    bulk_paste: bool = False


@dataclass
class Scenario:
    name: str
    description: str
    members: List[Member]
    chat_format: str = "plain"
    expectations: Dict = field(default_factory=dict)


# --------------------------------------------------------------------------- 內容產生
CODE_SNIPPETS = [
    "def handle_{w}(request):", "    data = request.get('{w}')", "    if not data:", "        return None",
    "    result = compute_{w}(data)", "    return result", "class {W}Service:", "    def __init__(self):",
    "        self.cache = {{}}", "const {w} = useState(null);", "export function {w}() {{", "  return fetch('/api/{w}');",
    "}}", "for item in items:", "    total += item.{w}", "assert response.status_code == 200",
    "# TODO: refactor {w}", "logger.info('{w} done')",
]
WORDS = ["user", "login", "score", "report", "token", "member", "chart", "upload", "parse", "group",
         "task", "commit", "export", "filter", "session", "profile", "summary", "config"]


def gen_lines(rng: random.Random, n: int, doc: bool = False) -> List[str]:
    out = []
    for _ in range(n):
        w = rng.choice(WORDS)
        if doc:
            out.append(f"- {w} 功能說明：本段描述 {w} 的使用方式與注意事項 {rng.randint(1, 999)}")
        else:
            out.append(rng.choice(CODE_SNIPPETS).format(w=w, W=w.capitalize()) + f"  # {rng.randint(1, 9999)}")
    return out


# --------------------------------------------------------------------------- Git 產生
def _commit_times(rng: random.Random, k: int, pattern: str) -> List[datetime]:
    days = PROJECT_WEEKS * 7
    times = []
    for _ in range(k):
        if pattern == "last_minute":
            d = rng.uniform(days - 7, days - 0.2)
        else:
            d = rng.uniform(0, days - 0.2)
        times.append(PROJECT_START + timedelta(days=d, hours=rng.uniform(0, 14)))
    return times


def build_commits(rng: random.Random, members: List[Member]):
    """回傳依時間排序的 commit 規劃清單。"""
    plan = []
    for m in members:
        git_hours = m.effort * (1 - m.offline_ratio)
        if git_hours <= 0:
            continue
        k = max(0, round(rng.gauss(git_hours * m.commits_per_hour, 1.0)))
        if git_hours >= 1:
            k = max(k, 1)
        if k == 0:
            continue
        total_lines = max(k, int(git_hours * m.lines_per_hour * rng.uniform(0.85, 1.15)))
        # 用 Dirichlet 分配每個 commit 的行數（大小不一，較符合真實情況）
        weights = [rng.gammavariate(1.2, 1.0) for _ in range(k)]
        ws = sum(weights)
        sizes = [max(1, round(total_lines * w / ws)) for w in weights]
        times = _commit_times(rng, k, m.pattern)
        for i, (t, sz) in enumerate(zip(times, sizes)):
            identity = (m.git_name, m.email)
            if m.alt_identity and rng.random() < 0.4:
                identity = (m.alt_identity, f"{m.alt_identity.lower().replace(' ', '')}@lab-pc.local")
            area = "docs" if m.role == "docs" else m.role
            if m.role != "docs" and rng.random() < 0.15:
                area = "test"
            plan.append({"time": t, "member": m, "identity": identity, "area": area, "lines": sz, "kind": "normal"})
        if m.lockfile_dump:
            plan.append({"time": times[0] + timedelta(minutes=5), "member": m, "identity": (m.git_name, m.email),
                         "area": "lock", "lines": 6000, "kind": "lockfile"})
        if m.bulk_paste:
            plan.append({"time": times[-1] + timedelta(minutes=5), "member": m, "identity": (m.git_name, m.email),
                         "area": "vendor", "lines": 2500, "kind": "bulk"})
    plan.sort(key=lambda c: c["time"])
    return plan


def write_repo(path: Path, plan, rng: random.Random):
    if path.exists():
        shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", "-b", "main", str(path)], check=True)
    files: Dict[str, List[str]] = {}
    buf = bytearray()

    def data(b: bytes):
        buf.extend(f"data {len(b)}\n".encode())
        buf.extend(b)
        buf.extend(b"\n")

    for i, c in enumerate(plan, 1):
        name, email = c["identity"]
        ts = int(c["time"].timestamp())
        if c["kind"] == "lockfile":
            fpath = "web/package-lock.json"
            files[fpath] = [f'    "pkg-{j}": {{"version": "1.{j % 30}.{j % 7}"}},' for j in range(c["lines"])]
            msg = "add dependencies"
        elif c["kind"] == "bulk":
            fpath = "web/vendor/chart_lib.js"
            files[fpath] = gen_lines(rng, c["lines"])
            msg = "add chart library"
        else:
            fpath = rng.choice(AREAS[c["area"]])
            cur = files.setdefault(fpath, [])
            budget = c["lines"]
            # 修改既有內容：刪掉一部分行再加入新行（diff 行數 = 刪除 + 新增）
            n_del = min(len(cur), int(budget * rng.uniform(0.0, 0.35)))
            n_add = max(1, budget - n_del)
            if n_del:
                start = rng.randrange(0, len(cur) - n_del + 1)
                del cur[start:start + n_del]
            pos = rng.randrange(0, len(cur) + 1)
            cur[pos:pos] = gen_lines(rng, n_add, doc=(c["area"] == "docs"))
            msg = f"{rng.choice(['add', 'update', 'fix', 'refactor'])} {rng.choice(WORDS)}"
        content = ("\n".join(files[fpath]) + "\n").encode("utf-8")
        buf.extend(b"commit refs/heads/main\n")
        buf.extend(f"mark :{i}\n".encode())
        who = f"{name} <{email}> {ts} +0800\n".encode("utf-8")
        buf.extend(b"author " + who)
        buf.extend(b"committer " + who)
        data(msg.encode("utf-8"))
        if i > 1:
            buf.extend(f"from :{i - 1}\n".encode())
        buf.extend(f"M 100644 inline {fpath}\n".encode("utf-8"))
        data(content)
    subprocess.run(["git", "-C", str(path), "fast-import", "--quiet"], input=bytes(buf), check=True)
    subprocess.run(["git", "-C", str(path), "reset", "-q", "--hard"], check=True)


# --------------------------------------------------------------------------- 聊天產生
FILLER = ["好喔", "收到", "哈哈", "+1", "大家辛苦了", "明天幾點開會？", "我覺得可以", "有人看到老師的公告嗎",
          "這個需求是什麼意思？", "讚", "OK", "我晚上會上線", "要不要約個時間討論", "我看一下", "😂"]
REPORT_TMPL = ["{x}已經寫完了，已經 push 上去", "{x}修好了，已提交", "{x}做好了，大家可以看一下", "{x}搞定了",
               "{x}完成了，有更新在 repo", "剛剛把{x}補上了"]
OFFLINE_TMPL = ["簡報第{k}版做好了，放在雲端", "訪談紀錄整理好了", "海報設計完成了", "使用者問卷已經整理好了"]
COMMIT_TMPL = ["{x}我來處理", "{x}我負責", "{x}交給我"]
DELAY_TMPL = ["抱歉這週比較忙，晚點再做", "我還沒開始，明天再弄", "不好意思忘了", "這週沒空，下週補"]
TASKS = ["登入功能", "API", "資料庫", "前端頁面", "測試", "圖表", "匯出功能", "README", "bug", "排程"]


def fmt_chat(fmt: str, t: datetime, speaker: str, text: str) -> str:
    if fmt == "plain":
        return f"{speaker}: {text}"
    if fmt == "fullwidth":
        return f"{speaker}：{text}"
    if fmt == "datetime":
        return f"{t:%Y/%m/%d %H:%M} {speaker}: {text}"
    if fmt == "line":
        return f"{t:%H:%M}\t{speaker}\t{text}"
    if fmt == "whatsapp":
        return f"{t:%d/%m/%Y}, {t:%H:%M} - {speaker}: {text}"
    raise ValueError(fmt)


def build_chat(rng: random.Random, members: List[Member], fmt: str) -> str:
    events = []
    days = PROJECT_WEEKS * 7
    for m in members:
        n_filler = max(0, round(rng.gauss(6 * PROJECT_WEEKS * m.chattiness / 4, 2)))
        for _ in range(n_filler):
            events.append((rng.uniform(0, days), m.name, rng.choice(FILLER)))
        git_hours = m.effort * (1 - m.offline_ratio)
        n_rep = max(0, round(rng.gauss(git_hours * 0.12 * m.report_rate, 0.8)))
        for _ in range(n_rep):
            events.append((rng.uniform(0, days), m.name, rng.choice(REPORT_TMPL).format(x=rng.choice(TASKS))))
        n_off = max(0, round(m.effort * m.offline_ratio * 0.12 * m.report_rate))
        for k in range(n_off):
            events.append((rng.uniform(0, days), m.name, rng.choice(OFFLINE_TMPL).format(k=k + 1)))
        for _ in range(max(1, round(m.effort / 25))):
            events.append((rng.uniform(0, days), m.name, rng.choice(COMMIT_TMPL).format(x=rng.choice(TASKS))))
        for _ in range(m.fake_claims):
            events.append((rng.uniform(0, days), m.name, rng.choice(REPORT_TMPL).format(x=rng.choice(TASKS))))
        if m.effort < 12:
            for _ in range(rng.randint(1, 4)):
                events.append((rng.uniform(0, days), m.name, rng.choice(DELAY_TMPL)))
    events.sort()
    out = []
    if fmt == "line":
        out.append("[LINE] 專題小組的聊天記錄")
        out.append("儲存日期：2026/11/02 22:10")
        out.append("")
    last_day = None
    for d, sp, text in events:
        t = PROJECT_START + timedelta(days=d)
        if fmt == "line" and t.date() != last_day:
            out.append(f"{t:%Y/%m/%d}（{'一二三四五六日'[t.weekday()]}）")
            last_day = t.date()
        out.append(fmt_chat(fmt, t, sp, text))
        if rng.random() < 0.03:  # 偶爾出現多行訊息
            out.append("（補充）細節我寫在文件裡")
    return "\n".join(out) + "\n"


# --------------------------------------------------------------------------- 情境
def M(idx: int, effort: float, **kw) -> Member:
    name, git, user = NAME_POOL[idx]
    return Member(name=name, git_name=git, email=f"{user}@gmail.com", effort=effort, **kw)


def fixed_scenarios() -> List[Scenario]:
    return [
        Scenario("01_balanced", "三人平均分工", [
            M(0, 40, role="backend"), M(1, 38, role="frontend"), M(2, 42, role="data")],
            "plain", {"low": []}),
        Scenario("02_free_rider", "四人組，其中一人幾乎沒做事（搭便車）", [
            M(0, 45, role="backend"), M(1, 40, role="frontend"), M(2, 42, role="data"),
            M(3, 4, role="frontend", chattiness=0.4)],
            "datetime", {"low": ["張志豪"]}),
        Scenario("03_chatty_slacker", "一人群組很活躍、但實作很少（聊天活躍 ≠ 做事）", [
            M(0, 50, role="backend", chattiness=0.6), M(1, 48, role="frontend"),
            M(4, 7, role="frontend", chattiness=4.0, fake_claims=2)],
            "fullwidth", {"low": ["李佳穎"], "flag": {"李佳穎": "溝通活躍但實作偏少"}}),
        Scenario("04_lockfile_inflation", "一人只提交 lock 檔與貼上外部函式庫，行數灌水", [
            M(0, 45, role="backend"), M(1, 42, role="data"),
            M(5, 6, role="frontend", lockfile_dump=True, bulk_paste=True)],
            "plain", {"low": ["黃柏翰"]}),
        Scenario("05_one_carry", "一人扛起大部分工作", [
            M(0, 90, role="backend"), M(1, 10, role="frontend"), M(2, 8, role="data"), M(3, 9, role="test")],
            "line", {"low": ["陳小華", "林小美", "張志豪"], "high": ["王小明"]}),
        Scenario("06_alias_identity", "一人用兩台電腦、兩個 Git 身分提交", [
            M(0, 40, role="backend", alt_identity="DESKTOP-7F3K user"), M(1, 40, role="frontend"),
            M(2, 40, role="data")],
            "whatsapp", {"low": []}),
        Scenario("07_silent_coder", "一人默默寫大量程式、很少說話", [
            M(0, 70, role="backend", chattiness=0.15, report_rate=0.1), M(1, 35, role="frontend", chattiness=2.0),
            M(2, 35, role="data", chattiness=2.0)],
            "plain", {"high": ["王小明"], "low": []}),
        Scenario("08_offline_contributor", "已知限制：一人主要做簡報/訪談等線下工作（Git 看不到）", [
            M(0, 40, role="backend"), M(1, 40, role="frontend"),
            M(2, 40, role="docs", offline_ratio=0.85, report_rate=1.5)],
            "plain", {"known_limitation": True, "low": []}),
    ]


def random_scenario(rng: random.Random, idx: int, noise: float = 1.0) -> Scenario:
    """noise：個人風格差異的倍率（1.0 = 預設；2.0 = 成員之間寫程式 / 聊天習慣差異加倍）。"""
    n = rng.randint(3, 6)
    picks = rng.sample(range(len(NAME_POOL)), n)
    archetype = rng.choice(["balanced", "balanced", "free_rider", "carry", "mixed", "mixed"])
    members = []
    for j, p in enumerate(picks):
        if archetype == "balanced":
            effort = rng.uniform(30, 50)
        elif archetype == "free_rider":
            effort = rng.uniform(2, 8) if j == 0 else rng.uniform(30, 55)
        elif archetype == "carry":
            effort = rng.uniform(70, 110) if j == 0 else rng.uniform(5, 30)
        else:
            effort = rng.uniform(3, 70)
        role = rng.choice(["backend", "frontend", "data", "test"])
        offline = 0.0
        if rng.random() < 0.15:
            role, offline = "docs", rng.uniform(0.2, 0.5)
        members.append(M(p, round(effort, 1), role=role, offline_ratio=round(offline, 2),
                         lines_per_hour=rng.lognormvariate(3.55, 0.35 * noise),        # 個人風格 ±40%
                         commits_per_hour=rng.lognormvariate(-1.05, 0.35 * noise),
                         chattiness=rng.lognormvariate(0, 0.6 * noise),
                         report_rate=rng.lognormvariate(0, 0.4 * noise),
                         pattern="last_minute" if rng.random() < 0.15 else "steady",
                         alt_identity=(f"user-pc-{p}" if rng.random() < 0.1 else None),
                         lockfile_dump=rng.random() < 0.1, bulk_paste=rng.random() < 0.05))
    return Scenario(f"r{idx:03d}_{archetype}", f"隨機團隊（{archetype}，{n} 人）", members,
                    rng.choice(CHAT_FORMATS), {"archetype": archetype, "noise": noise})


def write_scenario(sc: Scenario, seed: int, out_dir: Path = OUT_DIR):
    rng = random.Random(seed)
    d = out_dir / sc.name
    d.mkdir(parents=True, exist_ok=True)
    plan = build_commits(rng, sc.members)
    write_repo(d / "repo", plan, rng)
    (d / "chat.txt").write_text(build_chat(rng, sc.members, sc.chat_format), encoding="utf-8")
    total = sum(m.effort for m in sc.members)
    aliases = {}
    for m in sc.members:
        al = [m.git_name, m.email]
        if m.alt_identity:
            al.append(m.alt_identity)
        aliases[m.name] = al
    gt = {
        "scenario": sc.name,
        "description": sc.description,
        "chat_format": sc.chat_format,
        "members": [m.name for m in sc.members],
        "aliases": aliases,
        "true_share": {m.name: m.effort / total for m in sc.members},
        "member_profiles": [asdict(m) for m in sc.members],
        "expectations": sc.expectations,
        "n_commits": len(plan),
    }
    (d / "ground_truth.json").write_text(json.dumps(gt, ensure_ascii=False, indent=2), encoding="utf-8")
    (d / "aliases.txt").write_text(
        "\n".join(f"{k} = {', '.join(v)}" for k, v in aliases.items()) + "\n", encoding="utf-8")
    return gt


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--random", type=int, default=40, help="隨機團隊數量")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--only-fixed", action="store_true")
    ap.add_argument("--out", type=Path, default=OUT_DIR, help="輸出資料夾")
    args = ap.parse_args(argv)

    out = args.out.resolve()
    if out.exists():
        shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    scenarios = fixed_scenarios()
    if not args.only_fixed:
        rng = random.Random(args.seed)
        scenarios += [random_scenario(rng, i) for i in range(1, args.random + 1)]
    for i, sc in enumerate(scenarios):
        gt = write_scenario(sc, args.seed * 1000 + i, out)
        print(f"[{i + 1:>3}/{len(scenarios)}] {sc.name:<28} commits={gt['n_commits']:>4}  {sc.description}")
    print(f"完成，輸出於 {out}")


if __name__ == "__main__":
    sys.exit(main())
