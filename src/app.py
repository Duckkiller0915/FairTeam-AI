import json
import subprocess
import sys
from pathlib import Path

# 讓 Python 能正確找到同層的模組
SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
sys.path.insert(0, str(SRC))

import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from fairness_engine.calculator import DIM_LABELS, DIMENSIONS, calculate_fairness  # noqa: E402
from git_analyzer.analyzer import analyze_repo  # noqa: E402
from llm_report.generator import generate_report  # noqa: E402
from text_analyzer.analyzer import analyze_text  # noqa: E402
from utils.identity import IdentityResolver, parse_alias_text  # noqa: E402

DEMO_DIR = ROOT / "data" / "synthetic"

st.set_page_config(page_title="FairTeam AI", page_icon="⚖️", layout="wide", initial_sidebar_state="expanded")


# ---------------------------------------------------------------- 示範資料
def demo_scenarios():
    if not DEMO_DIR.exists():
        return []
    return sorted(p.name for p in DEMO_DIR.iterdir() if (p / "ground_truth.json").exists()
                  and not p.name.startswith("r"))


def ensure_demo_data():
    if not demo_scenarios():
        subprocess.run([sys.executable, str(ROOT / "scripts" / "generate_synthetic_data.py"), "--only-fixed"],
                       check=True, capture_output=True)


def load_demo(name):
    d = DEMO_DIR / name
    gt = json.loads((d / "ground_truth.json").read_text(encoding="utf-8"))
    return d, gt


# ---------------------------------------------------------------- 側邊欄
st.title("⚖️ FairTeam AI")
st.markdown("### 學生小組專題公平貢獻分析與衝突調解助手")

with st.sidebar:
    st.header("資料輸入")
    mode = st.radio("資料來源", ["示範資料（合成）", "自行輸入"], horizontal=True)
    gt = None
    if mode == "示範資料（合成）":
        if not demo_scenarios():
            if st.button("產生示範資料", width="stretch"):
                with st.spinner("正在產生合成 Git repo 與聊天紀錄..."):
                    ensure_demo_data()
                st.rerun()
            st.info("尚未產生示範資料，請點上方按鈕。")
            scenario = None
        else:
            scenario = st.selectbox("情境", demo_scenarios(),
                                    format_func=lambda n: f"{n}｜{load_demo(n)[1]['description']}")
        if scenario:
            d, gt = load_demo(scenario)
            repo_path = str(d / "repo")
            chat_source = d / "chat.txt"
            members_input = "\n".join(gt["members"])
            alias_input = (d / "aliases.txt").read_text(encoding="utf-8")
            st.caption(f"Repo：`data/synthetic/{scenario}/repo`")
            with st.expander("組員與別名（自動帶入）"):
                st.code(alias_input, language="text")
        else:
            repo_path, chat_source, members_input, alias_input = "", None, "", ""
    else:
        repo_path = st.text_input("GitHub Repo 路徑", placeholder="https://github.com/xxx/yyy.git 或本地路徑")
        chat_source = st.file_uploader("上傳聊天/會議紀錄 (txt)", type=["txt"])
        members_input = st.text_area("組員名單（每行一個）", height=110, placeholder="王小明\n陳小華\n林小美")
        alias_input = st.text_area(
            "別名對應（選填）", height=110,
            placeholder="王小明 = Xiaoming Wang, xm.wang@gmail.com\n陳小華 = chenxh",
            help="Git 帳號、Email 或聊天暱稱與本名不同時填寫，每行一位：本名 = 別名1, 別名2")

    with st.expander("⚙️ 權重設定"):
        weights = {}
        for key, label, default, _ in DIMENSIONS:
            weights[key] = st.slider(label, 0.0, 1.0, float(default), 0.05, key=f"w_{key}")
        st.caption("預設權重由校準集決定（scripts/calibrate.py）。權重會自動正規化，總和不必為 1。")
    use_llm = st.checkbox("使用 LLM 產生進階分析（需 .env 金鑰）", value=False,
                          help="僅傳送去識別化的統計數字，不傳送聊天原文")
    st.markdown("---")
    analyze_btn = st.button("開始分析", type="primary", width="stretch")


# ---------------------------------------------------------------- 分析
if analyze_btn:
    aliases = parse_alias_text(alias_input)
    members = [m.strip() for m in members_input.splitlines() if m.strip()]
    for k in aliases:
        if k not in members:
            members.append(k)
    if not members:
        st.error("請至少輸入一位組員名字")
        st.stop()
    resolver = IdentityResolver(members, aliases)
    with st.spinner("正在分析中，請稍候..."):
        git_result = analyze_repo(repo_path, resolver=resolver) if repo_path else {"dataframe": pd.DataFrame(), "error": None}
        text_result = analyze_text(chat_source, resolver=resolver) if chat_source else {"dataframe": pd.DataFrame(), "error": None}
        fairness = calculate_fairness(git_result, text_result, members, weights)
        report = generate_report(fairness, use_llm=use_llm)
    st.session_state["result"] = dict(git=git_result, text=text_result, fair=fairness, report=report, gt=gt,
                                      members=members)

res = st.session_state.get("result")
if not res:
    st.info("請在左側選擇示範資料或輸入自己的資料，然後點擊「開始分析」。")
    with st.expander("使用說明", expanded=True):
        st.markdown("""
1. **GitHub 路徑**：可填公開 Repo 網址或本地資料夾路徑（需安裝 git）
2. **聊天紀錄**：支援 `姓名: 內容`、全形冒號、`2024/03/01 10:30 姓名: 內容`、LINE 匯出 txt、WhatsApp 匯出
3. **組員名單**：每行一位成員
4. **別名對應**：Git 帳號通常是英文，請填 `王小明 = wangxm, xm@gmail.com`，系統才能正確合併
5. 系統會自動排除 lock 檔、`node_modules/`、`vendor/`、壓縮檔與資料檔，並限制單一 commit 最多計 800 行
""")
    st.stop()

git_result, text_result, fairness, report, gt = res["git"], res["text"], res["fair"], res["report"], res["gt"]
for name, r in (("Git", git_result), ("聊天紀錄", text_result)):
    if r.get("error"):
        st.warning(f"{name} 分析警告：{r['error']}")
unmatched = (git_result.get("unmatched") or []) + (text_result.get("unmatched") or [])
if unmatched:
    st.warning("以下身分無法對應到任何組員，未計入分數，請在「別名對應」補上：\n\n- " + "\n- ".join(unmatched))

summary = fairness["summary"]
frame = fairness.get("frame")
if summary.empty:
    st.error("沒有可分析的資料")
    st.stop()

# ---- 指標列
gini = fairness["gini"]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Gini 不公平係數", gini)
c2.metric("公平等級", fairness["level"])
c3.metric("團隊人數", len(summary))
c4.metric("已排除非人工行數", f"{git_result.get('excluded_lines', 0):,}")
if gini < 0.2:
    st.success("整體分工相當公平")
elif gini < 0.4:
    st.warning("分工輕微不均，建議調整")
else:
    st.error("分工明顯不公平，建議介入調解")

tab_overview, tab_charts, tab_report, tab_raw = st.tabs(["📊 貢獻總覽", "📈 視覺化", "📝 AI 報告與調解建議", "🔍 原始資料"])

with tab_overview:
    show = summary.rename(columns={
        "member": "成員", "total_score": "貢獻佔比(%)", "fair_ratio": "公平指數", "lines_changed": "有效行數",
        "commits": "Commit", "active_days": "活躍天數", "task_mentions": "完成回報", "messages": "發言數",
        "flags": "提醒"})
    st.dataframe(show, width="stretch", hide_index=True,
                 column_config={"公平指數": st.column_config.ProgressColumn(
                     "公平指數", help="1.0 = 剛好平均分攤", min_value=0.0, max_value=2.0, format="%.2f")})
    st.caption("公平指數 = 貢獻佔比 ÷ 平均分攤。< 0.55 標記為低貢獻，> 1.6 標記為負擔過重。"
               "使用權重：" + "、".join(f"{DIM_LABELS[k]} {w:.0%}" for k, w in fairness["weights_used"].items()))

    if gt:
        st.subheader("🎯 與標準答案比較（僅示範資料）")
        cmp = pd.DataFrame({
            "成員": summary["member"],
            "系統佔比(%)": summary["total_score"],
            "真實佔比(%)": [round(gt["true_share"][m] * 100, 1) for m in summary["member"]],
        })
        cmp["誤差(百分點)"] = (cmp["系統佔比(%)"] - cmp["真實佔比(%)"]).round(1)
        st.dataframe(cmp, width="stretch", hide_index=True)
        st.caption(f"情境說明：{gt['description']}。真實佔比為合成資料中每位成員的實際投入工時比例。")

with tab_charts:
    left, right = st.columns(2)
    with left:
        contrib_cols = [c for c in frame.columns if c.endswith("_contrib")]
        long = frame.melt(id_vars="member", value_vars=contrib_cols, var_name="維度", value_name="分數")
        long["維度"] = long["維度"].str.replace("_contrib", "").map(DIM_LABELS)
        fig = px.bar(long, x="member", y="分數", color="維度", title="貢獻佔比組成（各維度加權）",
                     labels={"member": "成員", "分數": "貢獻佔比 (%)"})
        fig.add_hline(y=100 / len(frame), line_dash="dash", annotation_text="平均分攤")
        st.plotly_chart(fig, width="stretch")
    with right:
        fig = go.Figure()
        dims = [k for k in fairness["weights_used"]]
        for _, r in frame.iterrows():
            vals = [r[f"{k}_share"] * len(frame) for k in dims]
            fig.add_trace(go.Scatterpolar(r=vals + vals[:1], theta=[DIM_LABELS[k] for k in dims] + [DIM_LABELS[dims[0]]],
                                          fill="toself", name=r["member"], opacity=0.55))
        fig.update_layout(title="各維度公平指數（1.0 = 平均）", polar=dict(radialaxis=dict(visible=True)))
        st.plotly_chart(fig, width="stretch")

    tl = git_result.get("timeline")
    if tl is not None and not tl.empty:
        tl = tl[tl["author"].isin(res["members"])].copy()
        tl["週"] = tl["date"].dt.tz_convert(None).dt.to_period("W").dt.start_time
        weekly = tl.groupby(["週", "author"], as_index=False)["lines"].sum()
        fig = px.bar(weekly, x="週", y="lines", color="author", title="每週有效程式碼行數（看出是否最後一刻爆肝）",
                     labels={"lines": "有效行數", "author": "成員"})
        st.plotly_chart(fig, width="stretch")

with tab_report:
    st.markdown(report)
    st.download_button("下載報告 (Markdown)", data=report, file_name="FairTeam_Report.md", mime="text/markdown")

with tab_raw:
    st.markdown("**Git 作者統計**（`raw_lines` = 排除後、未設上限；`all_lines` = 完全未過濾）")
    st.dataframe(git_result.get("dataframe", pd.DataFrame()), width="stretch", hide_index=True)
    st.markdown("**聊天統計**")
    st.dataframe(text_result.get("dataframe", pd.DataFrame()), width="stretch", hide_index=True)
    msgs = text_result.get("messages")
    if msgs is not None and not msgs.empty:
        st.markdown("**訊息分類明細**（可檢查關鍵字判斷是否合理）")
        st.dataframe(msgs, width="stretch", hide_index=True)
