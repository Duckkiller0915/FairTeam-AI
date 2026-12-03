"""
權重校準（只使用「校準集」，避免在測試集上調參造成過度樂觀）

    python scripts/generate_synthetic_data.py --seed 7 --random 60 --out data/calibration
    python scripts/calibrate.py --data data/calibration

方法：對 5 個維度的權重做網格搜尋（間距 0.05、總和 = 1），
目標函數 = 公平指數與真實值的 Pearson 相關（整體準確度）+ 低貢獻偵測 F1（實務用途），
並限制「溝通發言」權重 ≥ 0.05、「程式碼」權重 ≥ 0.20，保留可解釋性。
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fairness_engine.calculator import DIMENSIONS, gini_coefficient  # noqa: E402
from git_analyzer.analyzer import analyze_repo  # noqa: E402
from text_analyzer.analyzer import analyze_text  # noqa: E402
from utils.identity import IdentityResolver  # noqa: E402

KEYS = [k for k, *_ in DIMENSIONS]


def load(data_dir: Path):
    teams = []
    for d in sorted(data_dir.iterdir()):
        if not (d / "ground_truth.json").exists() or not d.name.startswith("r"):
            continue
        gt = json.loads((d / "ground_truth.json").read_text(encoding="utf-8"))
        members = gt["members"]
        res = IdentityResolver(members, gt["aliases"])
        g = analyze_repo(str(d / "repo"), resolver=res)["dataframe"].set_index("author")
        t = analyze_text(d / "chat.txt", resolver=res)["dataframe"].set_index("speaker")
        X = np.zeros((len(members), len(KEYS)))
        for i, m in enumerate(members):
            for j, k in enumerate(KEYS):
                src = g if k in g.columns else t
                X[i, j] = float(src.loc[m, k]) if m in src.index else 0.0
        col = X.sum(axis=0)
        S = np.divide(X, col, out=np.zeros_like(X), where=col > 0) * len(members)   # 各維度公平指數
        truth = np.array([gt["true_share"][m] for m in members]) * len(members)
        teams.append((S, truth))
    return teams


def score(teams, w, th):
    est = np.concatenate([S @ w for S, _ in teams])
    truth = np.concatenate([t for _, t in teams])
    r = np.corrcoef(est, truth)[0, 1]
    pred, real = est < th, truth < 0.5
    tp, fp, fn = (pred & real).sum(), (pred & ~real).sum(), (~pred & real).sum()
    p = tp / (tp + fp) if tp + fp else 1.0
    rc = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * p * rc / (p + rc) if p + rc else 0.0
    return r, f1, p, rc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "calibration")
    args = ap.parse_args()
    teams = load(args.data)
    print(f"校準集：{len(teams)} 隊")
    steps = np.round(np.arange(0, 1.0001, 0.05), 2)
    results = []
    for combo in itertools.product(steps, repeat=len(KEYS) - 1):
        last = round(1 - sum(combo), 2)
        if last < 0:
            continue
        w = np.array(list(combo) + [last])
        wd = dict(zip(KEYS, w))
        if wd["messages"] < 0.05 or wd["lines_changed"] < 0.20:
            continue
        for th in (0.5, 0.55, 0.6):
            r, f1, p, rc = score(teams, w, th)
            results.append((r + f1, r, f1, p, rc, th, wd))
    results.sort(key=lambda x: -x[0])
    print("前 5 名：")
    for obj, r, f1, p, rc, th, wd in results[:5]:
        print(f"  obj={obj:.3f} r={r:.3f} F1={f1:.3f} (P={p:.2f} R={rc:.2f}) 門檻={th}  "
              + " ".join(f"{k}={v:.2f}" for k, v in wd.items()))
    default = np.array([w for _, _, w, _ in DIMENSIONS])
    for th in (0.5, 0.55, 0.6):
        r, f1, p, rc = score(teams, default, th)
        print(f"目前預設權重 門檻={th}: r={r:.3f} F1={f1:.3f} (P={p:.2f} R={rc:.2f})")

    # ---- 公平等級門檻校準：多維度加權會讓估計值往平均靠攏（Gini 偏低），
    #      因此找出系統 Gini 的門檻，使其等級最接近「真實 Gini 0.2 / 0.4」的等級
    def lvl(g, t1, t2):
        return 0 if g < t1 else 1 if g < t2 else 2
    est_g = [gini_coefficient(list(S @ default / len(S))) for S, _ in teams]
    true_g = [gini_coefficient(list(t / len(t))) for _, t in teams]
    true_l = [lvl(g, 0.2, 0.4) for g in true_g]
    best = None
    for t1 in np.round(np.arange(0.10, 0.26, 0.01), 2):
        for t2 in np.round(np.arange(0.25, 0.46, 0.01), 2):
            if t2 <= t1:
                continue
            acc = np.mean([lvl(g, t1, t2) == tl for g, tl in zip(est_g, true_l)])
            # 同分時選最接近 0.2 / 0.4 的門檻（較好解釋）
            key = (acc, -abs(t1 - 0.2) - abs(t2 - 0.4))
            if best is None or key > best[0]:
                best = (key, t1, t2)
    base = np.mean([lvl(g, 0.2, 0.4) == tl for g, tl in zip(est_g, true_l)])
    slope = float(np.polyfit(true_g, est_g, 1)[0])
    print(f"系統 Gini ≈ {slope:.2f} × 真實 Gini（迴歸斜率）")
    print(f"等級門檻 0.20/0.40 準確率 {base:.2f}；校準後門檻 {best[1]:.2f}/{best[2]:.2f} 準確率 {best[0][0]:.2f}")


if __name__ == "__main__":
    main()
