# FairTeam AI
學生小組專題公平貢獻分析與衝突調解助手

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.50+-red.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## 專案簡介
FairTeam AI 是一套專為學生小組專題設計的智慧工具。
透過分析 Git 貢獻紀錄與聊天/會議文字，自動計算每位成員的實際貢獻，並生成可解釋的公平報告與調解建議。

## 解決痛點
- 組員貢獻難以客觀量化
- 聊天活躍 ≠ 實際做事
- 衝突發生時缺少客觀依據
- 老師評分時資訊不足

## 主要功能
- **Git 分析**：Commit、有效程式碼行數、活躍天數、檔案類型；自動排除 lock 檔 / `node_modules` / `vendor` / 壓縮檔 / 資料檔，單一 commit 最多計 800 行
- **身分對應**：把英文 Git 帳號、多台電腦的不同身分、聊天暱稱合併到同一位組員
- **聊天分析**：支援一般格式、全形冒號、日期時間前綴、LINE 匯出、WhatsApp 匯出；辨識「完成回報」「認領工作」「延遲訊號」並處理否定句（「還沒寫完」不算完成）
- **公平計算**：佔比法多維度加權 + 小樣本修正 Gini 係數，權重可在介面調整
- **行為標記**：低貢獻、負擔過重、溝通活躍但實作偏少、默默做事型、口頭回報多但無程式紀錄
- **報告**：規則式報告（離線）＋ 可選 LLM 進階分析（只送去識別化統計），可下載 Markdown
- **視覺化**：貢獻組成堆疊圖、各維度雷達圖、每週程式碼時間軸
- **示範模式**：內建 8 個合成情境，直接與標準答案比較

## 快速開始

```bash
git clone https://github.com/Duckkiller0915/FairTeam-AI.git
cd FairTeam-AI
python -m venv venv
venv\Scripts\activate            # macOS / Linux：source venv/bin/activate
pip install -r requirements.txt

python scripts/generate_synthetic_data.py   # 產生示範 / 測試資料（約 30 秒）
streamlit run src/app.py
```
> 需要電腦已安裝 `git`。

## 準確度驗證

以合成資料（每位成員有已知的「真實投入工時」作為標準答案）驗證，並與原始 v0 演算法比較。
權重在**獨立的校準集**上決定，測試集未參與調參。

```bash
python scripts/generate_synthetic_data.py --seed 7 --random 60 --out data/calibration
python scripts/calibrate.py          # 權重校準（選用）
python scripts/generate_synthetic_data.py   # 測試集
python scripts/evaluate.py           # 產生 docs/驗證報告.md
python -m pytest                     # 32 個單元 / 端到端測試
```

| 指標（40 支隨機團隊、178 人） | 目標 | v1 新版 | v0 原始版 |
|---|---|---|---|
| 排名 Spearman ρ（真實有落差的團隊） | ≥ 0.80 | **0.858** ✅ | 0.677 |
| 貢獻佔比誤差 MAE | ≤ 6 百分點 | **3.86** ✅ | 8.25 |
| 低貢獻偵測 Recall | ≥ 0.80 | **0.90** ✅ | 0.72 |
| 低貢獻偵測 Precision | ≥ 0.80 | 0.78 ❌（10 位誤判中 8 位是邊界成員） | 0.52 |
| 公平等級準確率 | ≥ 0.75 | **0.78** ✅ | 0.62 |
| 固定情境（搭便車、lock 檔灌水、雙身分…） | 100% | **7/7** ✅ | — |

完整結果與限制說明見 [docs/驗證報告.md](docs/驗證報告.md)。

### 大規模驗證（500 隊 + 雜訊壓力測試）

```bash
python scripts/large_scale_eval.py --workers 8   # 5 個獨立種子 × 100 隊 + 3 個雜訊等級 × 100 隊，約 8 分鐘
```

| 指標（500 隊、2189 人） | 目標 | v1 新版（95% 信賴區間） | v0 原始版 |
|---|---|---|---|
| 排名 Spearman ρ（有落差團隊） | ≥ 0.80 | **0.851**（0.830 ~ 0.871）✅ | 0.649 |
| 貢獻佔比誤差 MAE | ≤ 6 百分點 | **3.67**（3.50 ~ 3.85）✅ | 8.69 |
| 低貢獻偵測 Precision | ≥ 0.80 | **0.81**（0.77 ~ 0.85）✅ | 0.45 |
| 低貢獻偵測 Recall | ≥ 0.80 | **0.90**（0.87 ~ 0.93）✅ | 0.72 |
| 公平等級準確率 | ≥ 0.75 | **0.79**（0.76 ~ 0.83）✅ | 0.47 |
| 嚴重誤判（真實公平指數 ≥ 0.75 卻被標低貢獻） | — | 18 人（0.8%） | 204 人 |

雜訊壓力測試（成員個人風格差異倍率）：×0.5 MAE 2.67 → ×1.0 3.67 → ×1.5 4.94 → ×2.0 5.91。
差異越大準確度越低；3 人小組、有線下工作成員的團隊誤差較大。詳見 [docs/大規模驗證報告.md](docs/大規模驗證報告.md)。

## 系統架構
```
Git repo ──► git_analyzer（numstat、排除規則、行數上限）─┐
                                                        ├─► utils.identity（身分對應）─► fairness_engine（佔比法 + Gini）─► llm_report ─► Streamlit
聊天紀錄 ─► text_analyzer（多格式解析、關鍵字分類）───────┘
```

## 專案結構
```
FairTeam-AI/
├── src/
│   ├── app.py                 Streamlit 介面
│   ├── git_analyzer/          Git 分析
│   ├── text_analyzer/         聊天紀錄分析
│   ├── fairness_engine/       公平計算引擎
│   ├── llm_report/            報告生成（規則式 + LLM）
│   └── utils/identity.py      身分對應
├── scripts/
│   ├── generate_synthetic_data.py   合成資料（含標準答案）
│   ├── calibrate.py                 權重校準
│   └── evaluate.py                  準確度驗證
├── tests/                     pytest
├── docs/                      作品說明書、使用手冊、倫理與隱私、驗證報告
└── data/sample_chat.txt
```

## 開發團隊
- 隊員A：專案規劃、前端、報告生成
- 隊員B：Git 分析、公平計算引擎
- 隊員C：文字分析、文件撰寫

## 授權
MIT License
