"""
大規模驗證：多組獨立亂數種子 + 雜訊壓力測試 + 分類別分析 + Bootstrap 信賴區間

    python scripts/large_scale_eval.py                     # 預設：5 個種子 × 100 隊 + 3 個雜訊等級 × 100 隊
    python scripts/large_scale_eval.py --teams 30 --seeds 2  # 快速版

輸出 docs/大規模驗證報告.md。所有種子都與校準集（seed 7）不同，未參與調參。
"""
from __future__ import annotations

import argparse
import pickle
import warnings
import random
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate as ev  # noqa: E402
import generate_synthetic_data as gen  # noqa: E402

OUT = ROOT / "data" / "large"
warnings.filterwarnings("ignore", category=RuntimeWarning)


def rmtree(path):
    """Windows 上 git 物件檔是唯讀的，需先移除唯讀屬性才能刪除。"""
    import os
    import stat

    def onerror(func, p, _exc):
        os.chmod(p, stat.S_IWRITE)
        func(p)
    if Path(path).exists():
        if sys.version_info >= (3, 12):
            shutil.rmtree(path, onexc=onerror)
        else:
            shutil.rmtree(path, onerror=onerror)
METRICS = [("spearman_uneven", "Spearman ρ（有落差團隊）", "≥", "{:.3f}"),
           ("mae_pp", "佔比誤差 MAE（百分點）", "≤", "{:.2f}"),
           ("low_precision", "低貢獻 Precision", "≥", "{:.2f}"),
           ("low_recall", "低貢獻 Recall", "≥", "{:.2f}"),
           ("level_acc", "公平等級準確率", "≥", "{:.2f}")]


def _build_one(args):
    """產生並評估單一團隊（供多行程平行執行）。"""
    out_dir, seed, idx, noise = args
    rng = random.Random(seed * 100003 + idx)
    sc = gen.random_scenario(rng, idx, noise=noise)
    gen.write_scenario(sc, seed * 100003 + idx + 7_000_000, out_dir)
    res = ev.run_scenario(out_dir / sc.name)
    profiles = res["gt"]["member_profiles"]
    tags = {
        "archetype": res["gt"]["expectations"]["archetype"],
        "n": len(profiles),
        "chat_format": res["gt"]["chat_format"],
        "has_lockfile": any(m["lockfile_dump"] or m["bulk_paste"] for m in profiles),
        "has_alias": any(m["alt_identity"] for m in profiles),
        "has_offline": any(m["offline_ratio"] > 0 for m in profiles),
        "has_last_minute": any(m["pattern"] == "last_minute" for m in profiles),
    }
    rmtree(out_dir / sc.name / "repo")   # 節省空間，結果已算完
    # 只回傳可序列化的精簡結果
    return {"rows": res["rows"], "true_gini": res["true_gini"], "est_gini": res["est_gini"],
            "v0_gini": res["v0_gini"], "true_level": res["true_level"], "est_level": res["est_level"],
            "v0_level": res["v0_level"], "parse_rate": res["parse_rate"],
            "unmatched": len(res["git_unmatched"]) + len(res["text_unmatched"]), "seed": seed, "noise": noise,
            "scenario": f"s{seed}_{res['gt']['scenario']}", **tags}


def metrics(teams, which="est"):
    rows = pd.DataFrame([r for t in teams for r in t["rows"]])
    share = {"est": "est_share", "v0": "v0_share"}[which]
    low = {"est": "est_low", "v0": "v0_low"}[which]
    return ev.team_metrics(teams, rows, share, low, f"{which}_gini", f"{which}_level")


def bootstrap_ci(teams, key, n_boot=400, seed=0):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        sample = [teams[i] for i in rng.integers(0, len(teams), len(teams))]
        try:
            vals.append(metrics(sample)[key])
        except Exception:  # noqa: BLE001
            continue
    return float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))


def fmt_row(label, m, count):
    return (f"| {label} | {count} | {m['mae_pp']:.2f} | "
            + (f"{m['spearman_uneven']:.3f}" if m["n_uneven"] else "—")
            + (f" | {m['low_precision']:.2f} | {m['low_recall']:.2f}" if m["tp"] + m["fn"]
               else f" | —（誤報 {m['fp']} 人） | —")
            + f" | {m['level_acc']:.2f} |")


def breakdown(teams, key, label_map=None):
    out = []
    groups = sorted({t[key] for t in teams}, key=str)
    for g in groups:
        sub = [t for t in teams if t[key] == g]
        m = metrics(sub)
        n_members = sum(len(t["rows"]) for t in sub)
        out.append(fmt_row((label_map or {}).get(g, str(g)), m, f"{len(sub)} 隊 / {n_members} 人"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--teams", type=int, default=100, help="每個種子 / 雜訊等級的隊數")
    ap.add_argument("--noise", type=float, nargs="*", default=[0.5, 1.5, 2.0])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--report-only", action="store_true", help="使用上次的快取結果，只重新產生報告")
    args = ap.parse_args()

    cache = ROOT / "data" / "large_results.pkl"
    if args.report_only:
        with open(cache, "rb") as fh:
            saved = pickle.load(fh)
        results, args.seeds, args.teams, elapsed = saved["results"], saved["seeds"], saved["teams"], saved["elapsed"]
        args.noise = sorted({t["noise"] for t in results} - {1.0})
        main_seeds = sorted({t["seed"] for t in results if t["noise"] == 1.0})
        return write_report(results, args, main_seeds, elapsed)
    rmtree(OUT)
    jobs = []
    main_seeds = [101 + i for i in range(args.seeds)]
    for s in main_seeds:
        d = OUT / f"seed_{s}"
        d.mkdir(parents=True, exist_ok=True)
        jobs += [(d, s, i, 1.0) for i in range(1, args.teams + 1)]
    for k, nz in enumerate(args.noise):
        s = 301 + k
        d = OUT / f"noise_{nz}"
        d.mkdir(parents=True, exist_ok=True)
        jobs += [(d, s, i, nz) for i in range(1, args.teams + 1)]

    t0 = time.time()
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, r in enumerate(ex.map(_build_one, jobs, chunksize=4), 1):
            results.append(r)
            if i % 50 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} 隊完成（{time.time() - t0:.0f}s）", flush=True)

    elapsed = time.time() - t0
    with open(cache, "wb") as fh:
        pickle.dump({"results": results, "seeds": args.seeds, "teams": args.teams, "elapsed": elapsed}, fh)
    write_report(results, args, main_seeds, elapsed)


def write_report(results, args, main_seeds, elapsed):
    main_teams = [t for t in results if t["noise"] == 1.0]
    n_members = sum(len(t["rows"]) for t in main_teams)
    v1 = metrics(main_teams)
    v0 = metrics(main_teams, "v0")
    per_seed = {s: metrics([t for t in main_teams if t["seed"] == s]) for s in main_seeds}
    print("計算 Bootstrap 信賴區間...", flush=True)
    cis = {k: bootstrap_ci(main_teams, k) for k, *_ in METRICS}

    L = ["# FairTeam AI 大規模驗證報告（自動產生）\n",
         "> 由 `python scripts/large_scale_eval.py` 產生。所有資料都是合成資料，亂數種子與校準集（seed 7）不同，未參與調參。\n",
         f"- 主要測試：{len(main_seeds)} 組獨立種子 × {args.teams} 隊 = **{len(main_teams)} 隊、{n_members} 位成員**",
         f"- 雜訊壓力測試：{len(args.noise)} 個雜訊等級 × {args.teams} 隊",
         f"- 總計 {len(results)} 個合成 Git repository，聊天紀錄解析完整率 "
         f"{np.mean([t['parse_rate'] for t in results]):.1%}，未對應身分 {sum(t['unmatched'] for t in results)} 個",
         f"- 執行時間 {elapsed:.0f} 秒\n",
         "## 一、整體結果（雜訊 = 1.0，95% 信賴區間為以團隊為單位的 Bootstrap）\n",
         "| 指標 | 目標 | v1 新版 | 95% 信賴區間 | v0 原始版 | 達標 |",
         "|---|---|---|---|---|---|"]
    met = 0
    for k, label, op, f in METRICS:
        target = ev.TARGETS[k]
        ok = v1[k] >= target if op == "≥" else v1[k] <= target
        met += ok
        lo, hi = cis[k]
        L.append(f"| {label} | {op} {target} | **{f.format(v1[k])}** | {f.format(lo)} ~ {f.format(hi)} "
                 f"| {f.format(v0[k])} | {'✅' if ok else '❌'} |")
    L += [f"| 公平指數 Pearson r | — | {v1['pearson']:.3f} | — | {v0['pearson']:.3f} | — |",
          f"| Gini 相關係數 | — | {v1['gini_corr']:.3f} | — | {v0['gini_corr']:.3f} | — |",
          f"| 低貢獻 F1（TP/FP/FN） | — | {v1['low_f1']:.2f} ({v1['tp']}/{v1['fp']}/{v1['fn']}) | — "
          f"| {v0['low_f1']:.2f} ({v0['tp']}/{v0['fp']}/{v0['fn']}) | — |",
          f"| 嚴重誤判（真實公平指數 ≥ 0.75 卻被標低貢獻） | — | {v1['severe_fp']} 人 "
          f"({v1['severe_fp'] / n_members:.1%}) | — | {v0['severe_fp']} 人 | — |",
          f"\n**達成 {met} / {len(METRICS)} 項目標。**\n",
          "## 二、各種子之間的穩定度\n",
          "| 種子 | 隊數 | MAE | Spearman ρ | Precision | Recall | 等級準確率 |",
          "|---|---|---|---|---|---|---|"]
    for s, m in per_seed.items():
        L.append(fmt_row(str(s), m, args.teams))
    for k, label, _, f in METRICS:
        vals = [m[k] for m in per_seed.values()]
        L.append(f"\n- {label}：平均 {f.format(np.mean(vals))}，標準差 {np.std(vals):.3f}，"
                 f"範圍 {f.format(min(vals))} ~ {f.format(max(vals))}")
    L.append("")

    head = ["| 類別 | 樣本 | MAE | Spearman ρ | Precision | Recall | 等級準確率 |", "|---|---|---|---|---|---|---|"]
    L += ["## 三、分類別分析（找出系統在哪些情況下比較不準）\n", "### 團隊類型\n"] + head + breakdown(
        main_teams, "archetype", {"balanced": "平均分工", "free_rider": "有搭便車者", "carry": "一人扛全場",
                                  "mixed": "隨機混合"})
    L += ["\n### 團隊人數\n"] + head + breakdown(main_teams, "n", {k: f"{k} 人" for k in range(3, 7)})
    L += ["\n### 聊天紀錄格式\n"] + head + breakdown(main_teams, "chat_format")
    special = []
    for key, label in [("has_lockfile", "含 lock 檔 / 貼上函式庫"), ("has_alias", "有成員使用多個 Git 身分"),
                       ("has_offline", "有成員做線下工作"), ("has_last_minute", "有成員最後一週才趕工")]:
        for val in (True, False):
            sub = [t for t in main_teams if t[key] == val]
            if sub:
                special.append(fmt_row(f"{label}：{'是' if val else '否'}", metrics(sub),
                                       f"{len(sub)} 隊 / {sum(len(t['rows']) for t in sub)} 人"))
    L += ["\n### 特殊情況\n"] + head + special

    L += ["\n## 四、雜訊壓力測試\n",
          "雜訊倍率越高，代表成員之間「每小時寫幾行」「多久 commit 一次」「多愛聊天」「會不會回報」的個人差異越大，"
          "也就是越難從表面數據推回真實付出。\n"] + head
    for nz in sorted({t["noise"] for t in results}):
        sub = [t for t in results if t["noise"] == nz]
        L.append(fmt_row(f"雜訊 × {nz}", metrics(sub), f"{len(sub)} 隊"))

    # 自動產生的觀察
    arch = {g: metrics([t for t in main_teams if t["archetype"] == g]) for g in {t["archetype"] for t in main_teams}}
    off_y = metrics([t for t in main_teams if t["has_offline"]])
    off_n = metrics([t for t in main_teams if not t["has_offline"]])
    noise_m = {nz: metrics([t for t in results if t["noise"] == nz]) for nz in sorted({t["noise"] for t in results})}
    arch_label = {"balanced": "平均分工", "free_rider": "有搭便車者", "carry": "一人扛全場", "mixed": "隨機混合"}
    worst_arch = max(arch, key=lambda g: arch[g]["mae_pp"])
    better = [label for k, label, op, _ in METRICS
              if (v1[k] > v0[k] if op == "≥" else v1[k] < v0[k])]
    mae_std = float(np.std([m["mae_pp"] for m in per_seed.values()]))
    L += ["\n## 五、結論與觀察\n",
          f"1. 在 {len(main_teams)} 隊、{n_members} 人的資料上，新版在 {len(better)} / {len(METRICS)} 項主要指標優於原始版本"
          f"（MAE {v0['mae_pp']:.2f} → {v1['mae_pp']:.2f} 百分點；低貢獻 F1 {v0['low_f1']:.2f} → {v1['low_f1']:.2f}）。",
          f"2. 各種子之間 MAE 的標準差為 {mae_std:.2f} 百分點"
          + ("，波動小，結果穩定、並非偶然。" if mae_std < 0.5 else "，有一定波動，單一小樣本的結果需謹慎解讀。"),
          f"3. 誤差最大的團隊類型是「{arch_label.get(worst_arch, worst_arch)}」（MAE {arch[worst_arch]['mae_pp']:.2f}）。",
          f"4. 有線下工作成員的團隊 MAE {off_y['mae_pp']:.2f}，沒有的 {off_n['mae_pp']:.2f}"
          + ("：Git 看不到的工作會增加誤差。" if off_y["mae_pp"] > off_n["mae_pp"] else "：在此資料中差異不明顯。"),
          "5. 雜訊壓力測試：" + "、".join(f"×{nz} MAE {m['mae_pp']:.2f} / Recall {m['low_recall']:.2f} / "
                                       f"Precision {m['low_precision']:.2f}" for nz, m in noise_m.items())
          + "。成員之間個人風格差異越大，準確度越低。",
          "6. 限制：合成資料假設「工時與程式碼行數、回報次數大致成正比」，真實資料的準確度預期會低於本報告數字；"
          "建議未來收集少量真實小組資料（含組員互評）做外部驗證。"]
    report = "\n".join(L) + "\n"
    (ROOT / "docs" / "大規模驗證報告.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
