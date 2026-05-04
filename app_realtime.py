"""
app_realtime.py
===============
MCA Final Project  ─  Automated Information Extraction and Summarization
                       using BERT & T5
"""

import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import joblib
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from scraper_engine import run_full_pipeline

MODEL_PATH   = Path("ensemble_impact_model.pkl")
ENCODER_PATH = Path("encoder.pkl")
SCALER_PATH  = Path("scaler.pkl")

LABEL_HIGH = "🔥 HIGH IMPACT"
LABEL_LOW  = "❄️ Low Impact"

VIRALITY_COLOURS = {LABEL_HIGH: "#FF4B4B", LABEL_LOW: "#4B9DFF"}
SENTIMENT_COLOURS = {"Positive": "#2ECC71", "Neutral": "#F39C12", "Negative": "#E74C3C"}

st.set_page_config(page_title="NewsIntel AI — Real-Time News Analytics", page_icon="📡", layout="wide", initial_sidebar_state="collapsed")

st.markdown(
    """
    <style>
    .main .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    [data-testid="metric-container"] {
        background: linear-gradient(135deg, #1e2130, #252d40);
        border: 1px solid #2e3a55; border-radius: 12px;
        padding: 1rem 1.25rem; box-shadow: 0 2px 8px rgba(0,0,0,0.35);
    }
    [data-testid="metric-container"] label { color: #9aafc7 !important; font-size: 0.78rem !important; letter-spacing: 0.06em; text-transform: uppercase; }
    [data-testid="metric-container"] [data-testid="metric-value"] { color: #e8eaf6 !important; font-size: 2rem !important; font-weight: 700; }
    .section-title { font-size: 1.05rem; font-weight: 600; color: #9aafc7; letter-spacing: 0.08em; text-transform: uppercase; border-bottom: 1px solid #2e3a55; padding-bottom: 0.4rem; margin-bottom: 0.9rem; }
    .badge-high { display: inline-block; background-color: rgba(255,75,75,0.18); color: #ff6b6b; border: 1px solid rgba(255,75,75,0.45); border-radius: 20px; padding: 0.18rem 0.75rem; font-size: 0.82rem; font-weight: 600; }
    .badge-low { display: inline-block; background-color: rgba(75,157,255,0.18); color: #6baeff; border: 1px solid rgba(75,157,255,0.45); border-radius: 20px; padding: 0.18rem 0.75rem; font-size: 0.82rem; font-weight: 600; }
    [data-testid="stExpander"] { border: 1px solid #2e3a55; border-radius: 10px; background: #1a1e2e; margin-bottom: 0.6rem; }
    [data-testid="stTextInput"] input { background: #1a1e2e; border: 1px solid #2e3a55; border-radius: 8px; color: #e8eaf6; font-size: 1rem; }
    #MainMenu, footer, header { visibility: hidden; }
    </style>
    """, unsafe_allow_html=True,
)

@st.cache_resource(show_spinner=False)
def load_ml_artefacts():
    for p in [MODEL_PATH, ENCODER_PATH, SCALER_PATH]:
        if not p.exists(): return None, None, None
    return joblib.load(MODEL_PATH), joblib.load(ENCODER_PATH), joblib.load(SCALER_PATH)

def add_virality_predictions(df: pd.DataFrame, model, encoder, scaler) -> pd.DataFrame:
    if model is None:
        df["Virality_Prediction"], df["Virality_Probability"] = "⚠️ Model Not Loaded", 0.0
        return df
    try:
        sentiments = df["Dominant_Sentiment"].astype(str).tolist()
        volumes = df["Total_Social_Volume"].values.reshape(-1, 1)
        safe_sentiments = [s if s in set(encoder.classes_) else "Neutral" for s in sentiments]
        X = np.hstack([encoder.transform(safe_sentiments).reshape(-1, 1), scaler.transform(volumes)])
        
        raw_preds, raw_probas = model.predict(X), model.predict_proba(X)
        df["Virality_Prediction"] = [LABEL_HIGH if p == 1 else LABEL_LOW for p in raw_preds]
        df["Virality_Probability"] = [round(float(prob[pred]), 4) for pred, prob in zip(raw_preds, raw_probas)]
    except Exception as exc:
        df["Virality_Prediction"], df["Virality_Probability"] = "⚠️ Prediction Error", 0.0
    return df

def _dominant_sentiment_overall(df: pd.DataFrame) -> str:
    if df.empty: return "N/A"
    top = df["Dominant_Sentiment"].value_counts().idxmax()
    return f"{ {'Positive': '😊', 'Neutral': '😐', 'Negative': '😟'}.get(top, '')} {top}"

def render_kpi_row(df: pd.DataFrame) -> None:
    st.markdown('<p class="section-title">📊 Key Performance Indicators</p>', unsafe_allow_html=True)
    col1, col2, col3, col4 = st.columns(4)
    with col1: st.metric("📰 Articles Analyzed", len(df))
    with col2: st.metric("📣 Total Social Volume", f'{int(df["Total_Social_Volume"].sum()):,}')
    with col3:
        high_count = int((df["Virality_Prediction"] == LABEL_HIGH).sum())
        st.metric("🔥 High Impact Articles", f"{high_count} / {len(df)}", delta=f"{high_count/len(df)*100:.0f}% of results")
    with col4: st.metric("🌡️ Dominant Sentiment", _dominant_sentiment_overall(df))

def render_charts_row(df: pd.DataFrame) -> None:
    st.markdown('<p class="section-title">📈 Analytics Charts</p>', unsafe_allow_html=True)
    col_left, col_right = st.columns(2)

    with col_left:
        sentiment_counts = df["Dominant_Sentiment"].value_counts().reset_index()
        sentiment_counts.columns = ["Sentiment", "Count"]
        fig_pie = px.pie(sentiment_counts, names="Sentiment", values="Count", title="Sentiment Distribution", color="Sentiment", color_discrete_map=SENTIMENT_COLOURS, hole=0.42)
        fig_pie.update_traces(textposition="outside", textinfo="percent+label")
        fig_pie.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#c9d1e3", legend=dict(orientation="h", yanchor="bottom", y=-0.25), margin=dict(t=50, b=20, l=10, r=10), height=380)
        st.plotly_chart(fig_pie, use_container_width=True)

    with col_right:
        bar_df = df[["Title", "Total_Social_Volume", "Virality_Prediction"]].copy()
        bar_df["Short_Title"] = bar_df["Title"].str[:55] + "…"
        fig_bar = px.bar(bar_df.sort_values("Total_Social_Volume", ascending=True), x="Total_Social_Volume", y="Short_Title", color="Virality_Prediction", color_discrete_map=VIRALITY_COLOURS, orientation="h", title="Social Volume per Article")
        fig_bar.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#c9d1e3", xaxis=dict(gridcolor="#2e3a55"), yaxis=dict(gridcolor="#2e3a55"), legend=dict(orientation="h", yanchor="bottom", y=-0.28), margin=dict(t=50, b=20, l=30, r=30), height=380)
        st.plotly_chart(fig_bar, use_container_width=True)

def render_summary_cards(df: pd.DataFrame) -> None:
    st.markdown('<p class="section-title">🤖 AI Intelligence Report</p>', unsafe_allow_html=True)
    for _, row in df.iterrows():
        is_high = row["Virality_Prediction"] == LABEL_HIGH
        label = f"{'🔥' if is_high else '❄️'}  {row['Title']}"
        with st.expander(label, expanded=False):
            meta_col1, meta_col2, meta_col3 = st.columns([2, 2, 1])
            with meta_col1:
                st.markdown(f'<span class="{"badge-high" if is_high else "badge-low"}">{row["Virality_Prediction"]}</span>', unsafe_allow_html=True)
                st.markdown(f"**Confidence:** {row['Virality_Probability']*100:.1f}%")
            with meta_col2:
                emoji = {"Positive": "😊", "Neutral": "😐", "Negative": "😟"}.get(row["Dominant_Sentiment"], "")
                st.markdown(f"**Sentiment:** {emoji} {row['Dominant_Sentiment']}  `polarity = {row['Polarity_Score']:+.3f}`")
                st.markdown(f"**Topic:** `{row['Topic']}`")
            with meta_col3:
                st.markdown(f"🎬 **YouTube:** {row['YouTube_Comments']:,}  \n👽 **Reddit:** {row['Reddit_Score']:,}")

            st.divider()
            
            # --- Abstractive UI Fix ---
            st.markdown("**🔍 Abstractive AI Summary**")
            st.info(row["AI_Summary"] if row["AI_Summary"] else "_No summary available._")

            link_col1, link_col2 = st.columns(2)
            with link_col1:
                if row.get("YouTube_Links"):
                    st.markdown("**🎬 Top YouTube Sources:**")
                    for i, link in enumerate(str(row["YouTube_Links"]).split(", ")):
                        if link and link != "nan": st.markdown(f"- [Watch Video {i+1}]({link})")
            
            with link_col2:
                if row.get("Reddit_Links"):
                    st.markdown("**👽 Top Reddit Threads:**")
                    for i, link in enumerate(str(row["Reddit_Links"]).split(", ")):
                        if link and link != "nan": st.markdown(f"- [View Discussion {i+1}]({link})")

            st.divider()
            
            # --- Always Show Keywords Fix ---
            kw_text = row.get("Keywords", "")
            if pd.isna(kw_text) or not str(kw_text).strip():
                st.markdown("**🏷️ Keywords:** _None extracted_")
            else:
                st.markdown("**🏷️ Keywords:** " + "  ".join(f"`{kw.strip()}`" for kw in str(kw_text).split(",") if kw.strip()))
                
            st.markdown(f"**🔗 Source:** [Read Full Article]({row['URL']})")

def render_sidebar(model_loaded: bool) -> int:
    with st.sidebar:
        st.markdown("## ⚙️ Configuration")
        max_articles = st.slider("Max articles to analyse", 1, 10, 5, 1)
        st.divider()
        if model_loaded: st.success("✅ Ensemble model loaded")
        else: st.error("❌ Model not found")
        st.divider()
        st.markdown("### 📘 About\n**NewsIntel AI** is an end-to-end SaaS pipeline for real-time news intelligence.\n\n**Student:** Rishi Ranjan\n**Batch:** 2024-2026\n**Guide:** Dr. Leonard Tapas Das\n**Institute:** Amity University Jharkhand")
    return max_articles

def main() -> None:
    model, encoder, scaler = load_ml_artefacts()
    model_loaded = model is not None
    max_articles = render_sidebar(model_loaded)

    st.markdown(
        """
        <div style="text-align:center; padding: 1rem 0 0.5rem 0;">
            <span style="font-size:2.8rem;">📡</span>
            <h1 style="font-size:2.2rem; font-weight:800; margin:0.2rem 0 0 0; background: linear-gradient(90deg, #4B9DFF, #FF4B4B); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">NewsIntel AI</h1>
            <p style="color:#9aafc7; font-size:1rem; margin-top:0.3rem;">Real-Time News Extraction · BERT Keywords · Abstractive Summarisation · Ensemble Virality Prediction</p>
        </div>
        """, unsafe_allow_html=True,
    )
    st.divider()

    search_col, button_col = st.columns([5, 1])
    with search_col:
        query = st.text_input("search_bar", label_visibility="collapsed", placeholder="🔎  Enter a breaking news topic (e.g. 'SpaceX Starship', 'FTX Crypto Fraud')")
    with button_col:
        run_button = st.button("🚀 Run AI Analysis", type="primary", use_container_width=True)

    if not model_loaded:
        st.warning("⚠️ ML model artefacts not found. Run `python train_ensemble.py` and refresh.")

    if run_button:
        query_clean = (query or "").strip()
        if not query_clean: st.stop()
        with st.spinner(f"🔄  Running full AI pipeline for **'{query_clean}'** ({max_articles} articles) …"):
            try:
                df_raw = run_full_pipeline(query=query_clean, max_articles=max_articles)
                if df_raw.empty:
                    st.error("The pipeline returned no results. Check your internet connection or try a different query.")
                    st.stop()
                st.session_state["df_results"] = add_virality_predictions(df_raw.copy(), model, encoder, scaler)
                st.session_state["last_query"] = query_clean
            except Exception as exc:
                st.error(f"Pipeline error: {exc}")
                st.stop()

    if "df_results" in st.session_state:
        df, last_q = st.session_state["df_results"], st.session_state.get("last_query", "")
        st.success(f"✅  Analysis complete for **'{last_q}'** — **{len(df)} article(s)** processed.")
        render_kpi_row(df)
        render_charts_row(df)
        render_summary_cards(df)
        with st.expander("🗃️  View Raw DataFrame"):
            st.dataframe(df, use_container_width=True, hide_index=True)
    else:
        st.markdown("<br><br>", unsafe_allow_html=True)
        st.markdown(
            """<div style="text-align:center; color:#9aafc7; padding: 2rem;"><span style="font-size:3rem;">🗞️</span><p style="font-size:1.15rem; margin-top:0.8rem;">Enter a news topic above and click <strong style="color:#4B9DFF;">Run AI Analysis</strong> to extract and analyse real-time news intelligence.</p></div>""",
            unsafe_allow_html=True,
        )

if __name__ == "__main__":
    main()