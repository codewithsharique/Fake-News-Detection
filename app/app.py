import re
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

import sys


_ROOT = Path(__file__).resolve().parent.parent
for _match in _ROOT.rglob("preprocessing.py"):
    if not any(skip in str(_match) for skip in ("venv", "site-packages", ".git")):
        sys.path.insert(0, str(_match.parent))
        break


import preprocessing  # noqa: E402,F401




BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "logistic_regression.pkl"
VECTORIZER_PATH = BASE_DIR / "models" / "tfidf_vectorizer.pkl"
DATASET_PATH = BASE_DIR / "data" / "processed" / "news_dataset.csv"

FAKE_LABEL = 1  # training labels: 1 = Fake, 0 = Real
REAL_LABEL = 0
MIN_WORDS = 30

INK = "#0F1B2D"
HIGHLIGHT = "#FFC53D"
REAL_COLOR = "#1E8E6E"
FAKE_COLOR = "#D64550"




st.set_page_config(
    page_title="Fake News Detector",
    page_icon="🔍",
    layout="wide",
)


def html(markup):
    """Render HTML on one line so Markdown never treats it as a code block."""
    st.markdown(re.sub(r"\s*\n\s*", " ", markup), unsafe_allow_html=True)


LOGO_SVG = f"""
<svg width="__SIZE__" height="__SIZE__" viewBox="0 0 64 64" xmlns="http://www.w3.org/2000/svg">
<rect width="64" height="64" rx="16" fill="{HIGHLIGHT}"/>
<path d="M14 16h26a2 2 0 0 1 2 2v26a4 4 0 0 1-4 4H18a4 4 0 0 1-4-4V16z" fill="{INK}"/>
<path d="M20 24h16M20 30h16M20 36h9" stroke="{HIGHLIGHT}" stroke-width="3" stroke-linecap="round"/>
<circle cx="42" cy="42" r="11" fill="#FFFFFF" stroke="{INK}" stroke-width="4"/>
<path d="M37 42l4 4 7-8" stroke="{REAL_COLOR}" stroke-width="3.5" fill="none" stroke-linecap="round" stroke-linejoin="round"/>
<path d="M50 50l8 8" stroke="{INK}" stroke-width="5" stroke-linecap="round"/>
</svg>
"""


def logo(size):
    return LOGO_SVG.replace("__SIZE__", str(size))


ICON_PASTE = f"""
<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="{HIGHLIGHT}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="5" y="4" width="14" height="17" rx="2"/><path d="M9 4h6v3H9z"/><path d="M8.5 12h7M8.5 16h5"/></svg>
"""
ICON_SCAN = f"""
<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="{HIGHLIGHT}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 8V5a1 1 0 0 1 1-1h3M16 4h3a1 1 0 0 1 1 1v3M20 16v3a1 1 0 0 1-1 1h-3M8 20H5a1 1 0 0 1-1-1v-3"/><path d="M8 12h8"/></svg>
"""
ICON_SHIELD = f"""
<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="{HIGHLIGHT}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3l7 3v5c0 4.5-3 8-7 10-4-2-7-5.5-7-10V6z"/><path d="M9 12l2 2 4-4"/></svg>
"""
ICON_TRIANGLE = f"""
<svg width="34" height="34" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3.5l9.5 16.5h-19z"/><path d="M12 10v4.5M12 17.5v.01"/></svg>
"""
ICON_CHECK = f"""
<svg width="34" height="34" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3l7 3v5c0 4.5-3 8-7 10-4-2-7-5.5-7-10V6z"/><path d="M9 12l2 2 4-4"/></svg>
"""

html(f"""
<link rel="preconnect" href="https://fonts.googleapis.com">
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@600;700;800&family=IBM+Plex+Sans:wght@400;500;600&display=swap');

html, body, .stApp {{ font-family: 'IBM Plex Sans', sans-serif; }}
.stApp {{ background: #F1F4F8; }}
#MainMenu, footer {{ visibility: hidden; }}
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 1.6rem; max-width: 1180px; }}

h1, h2, h3, .display {{ font-family: 'Bricolage Grotesque', sans-serif; color: {INK}; letter-spacing: -0.01em; }}

[data-testid="stSidebar"] {{ background: {INK}; }}
[data-testid="stSidebar"] * {{ color: #D5DDEA; }}
[data-testid="stSidebar"] .display {{ color: #FFFFFF; }}

.brand {{ display: flex; align-items: center; gap: 14px; margin-bottom: 4px; }}
.brand .name {{ font-family: 'Bricolage Grotesque', sans-serif; font-size: 2rem; font-weight: 800; color: {INK}; line-height: 1.05; }}
.brand .tag {{ color: #5B6B82; font-size: 0.98rem; margin-top: 2px; }}

.card {{ background: #FFFFFF; border: 1px solid #DFE5EE; border-radius: 18px; padding: 22px 24px; }}
.card-title {{ font-family: 'Bricolage Grotesque', sans-serif; font-weight: 700; font-size: 1.15rem; color: {INK}; margin-bottom: 4px; }}
.muted {{ color: #5B6B82; font-size: 0.93rem; }}

.stTextInput input, .stTextArea textarea {{
  border-radius: 12px; border: 1.5px solid #CFD7E3; background: #FFFFFF; color: {INK};
}}
.stTextInput input:focus, .stTextArea textarea:focus {{ border-color: {INK}; box-shadow: 0 0 0 3px rgba(255,197,61,0.45); }}

.stButton > button {{ border-radius: 12px; font-weight: 600; border: 1.5px solid #CFD7E3; background: #FFFFFF; color: {INK}; }}
.stButton > button:hover {{ border-color: {INK}; color: {INK}; }}
.stButton > button[kind="primary"] {{ background: {HIGHLIGHT}; border: none; color: {INK}; font-weight: 700; padding: 0.6rem 1rem; }}
.stButton > button[kind="primary"]:hover {{ background: #FFB400; color: {INK}; }}

.verdict {{ display: flex; align-items: center; gap: 16px; border-radius: 16px; padding: 18px 20px; color: #FFFFFF; }}
.verdict.fake {{ background: {FAKE_COLOR}; }}
.verdict.real {{ background: {REAL_COLOR}; }}
.verdict .v-title {{ font-family: 'Bricolage Grotesque', sans-serif; font-weight: 800; font-size: 1.55rem; line-height: 1.1; }}
.verdict .v-sub {{ opacity: 0.92; font-size: 0.95rem; margin-top: 2px; }}

.split {{ display: flex; height: 16px; border-radius: 999px; overflow: hidden; background: #E6EBF2; margin-top: 18px; }}
.split .seg-real {{ background: {REAL_COLOR}; }}
.split .seg-fake {{ background: {FAKE_COLOR}; }}
.split-labels {{ display: flex; justify-content: space-between; margin-top: 8px; font-weight: 600; font-size: 0.95rem; }}
.split-labels .l-real {{ color: {REAL_COLOR}; }}
.split-labels .l-fake {{ color: {FAKE_COLOR}; }}

.chips-title {{ font-weight: 600; color: {INK}; margin: 18px 0 8px 0; font-size: 0.95rem; }}
.chip {{ display: inline-block; padding: 4px 11px; margin: 0 6px 6px 0; border-radius: 999px; font-size: 0.86rem; font-weight: 500; }}
.chip.fake {{ background: #FBE4E6; color: #9E2B35; }}
.chip.real {{ background: #DDF3EC; color: #146A52; }}

.empty {{ text-align: center; padding: 36px 10px; }}
.empty .muted {{ max-width: 320px; margin: 8px auto 0 auto; }}

.step {{ display: flex; gap: 12px; align-items: flex-start; margin: 14px 0; }}
.step .s-title {{ font-weight: 600; color: #FFFFFF; }}
.step .s-text {{ font-size: 0.88rem; color: #A9B6C9; }}
.sb-note {{ font-size: 0.82rem; color: #8FA0B8; border-top: 1px solid #25344D; padding-top: 14px; margin-top: 18px; }}
</style>
""")




@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    feature_names = vectorizer.get_feature_names_out()
    return model, vectorizer, feature_names


@st.cache_data
def load_sample_pool():
    """Optional: lets the demo load real rows from the processed dataset."""
    if not DATASET_PATH.exists():
        return None
    return pd.read_csv(DATASET_PATH, usecols=["title", "text", "label"])


def analyse(model, vectorizer, feature_names, title, text):
    # Training used: title + " " + text, so the app does the same
    content = f"{title.strip()} {text.strip()}".strip()
    features = vectorizer.transform([content])

    fake_index = list(model.classes_).index(FAKE_LABEL)
    fake_prob = float(model.predict_proba(features)[0][fake_index])

    
    coo = features.tocoo()
    direction = 1 if fake_index == 1 else -1
    contributions = {}
    for idx, value in zip(coo.col, coo.data):
        contributions[feature_names[idx]] = value * model.coef_[0][idx] * direction

    ranked = sorted(contributions.items(), key=lambda item: item[1])
    fake_words = [w for w, c in reversed(ranked) if c > 0][:6]
    real_words = [w for w, c in ranked if c < 0][:6]

    return {"fake_prob": fake_prob, "fake_words": fake_words, "real_words": real_words}


def load_sample(label):
    pool = load_sample_pool()
    row = pool[pool["label"] == label].sample(1).iloc[0]
    st.session_state["title_input"] = str(row["title"])
    st.session_state["text_input"] = str(row["text"])
    st.session_state["result"] = None
    st.session_state["sample_label"] = "Fake" if label == FAKE_LABEL else "Real"


def clear_inputs():
    st.session_state["title_input"] = ""
    st.session_state["text_input"] = ""
    st.session_state["result"] = None
    st.session_state["sample_label"] = None


for key, default in [("title_input", ""), ("text_input", ""), ("result", None), ("sample_label", None)]:
    st.session_state.setdefault(key, default)




with st.sidebar:
    html(f"""
    <div class="brand">{logo(40)}<div class="display" style="font-size:1.3rem;font-weight:800;">Fake News<br>Detector</div></div>
    <div class="step">{ICON_PASTE}<div><div class="s-title">Paste an article</div><div class="s-text">Add the headline and the full text.</div></div></div>
    <div class="step">{ICON_SCAN}<div><div class="s-title">Model reads it</div><div class="s-text">TF-IDF word features go into a Logistic Regression model.</div></div></div>
    <div class="step">{ICON_SHIELD}<div><div class="s-title">Get a verdict</div><div class="s-text">You see the likelihood and the words that drove it.</div></div></div>
    <div class="sb-note">Learning project. The result is a statistical estimate, not proof that an article is true or false.</div>
    """)




html(f"""
<div class="brand">{logo(58)}
<div><div class="name">Fake News Detector</div>
<div class="tag">Check whether a news article reads like real reporting or like fake news.</div></div></div>
<div style="height:14px"></div>
""")

try:
    model, vectorizer, feature_names = load_artifacts()
except FileNotFoundError:
    st.error(
        "Model files not found. Run `python train.py` first, so that "
        "`models/logistic_regression.pkl` and `models/tfidf_vectorizer.pkl` exist."
    )
    st.stop()



left, right = st.columns([1.15, 1], gap="large")

with left:
    html('<div class="card-title">Article</div><div class="muted">Paste the news you want to check.</div><div style="height:10px"></div>')

    st.text_input("Headline", key="title_input", placeholder="Enter the headline")
    st.text_area("Article text", key="text_input", height=260, placeholder="Paste the full article text here")

    if load_sample_pool() is not None:
        c1, c2, c3 = st.columns(3)
        c1.button("Try a real sample", on_click=load_sample, args=(REAL_LABEL,), use_container_width=True)
        c2.button("Try a fake sample", on_click=load_sample, args=(FAKE_LABEL,), use_container_width=True)
        c3.button("Clear", on_click=clear_inputs, use_container_width=True)
    else:
        st.button("Clear", on_click=clear_inputs)

    if st.button("Check article", type="primary", use_container_width=True):
        title = st.session_state["title_input"]
        text = st.session_state["text_input"]
        word_count = len(f"{title} {text}".split())

        if word_count == 0:
            st.warning("Enter a headline or article text first.")
        else:
            st.session_state["result"] = analyse(model, vectorizer, feature_names, title, text)
            st.session_state["word_count"] = word_count

with right:
    result = st.session_state["result"]

    if result is None:
        html(f"""
        <div class="card empty">{logo(64)}
        <div class="card-title" style="margin-top:14px;">Your result will appear here</div>
        <div class="muted">Paste an article and press Check article, or try one of the samples.</div></div>
        """)
    else:
        fake_prob = result["fake_prob"]
        real_prob = 1 - fake_prob
        is_fake = fake_prob >= 0.5

        if is_fake:
            verdict = f'<div class="verdict fake">{ICON_TRIANGLE}<div><div class="v-title">Likely fake news</div><div class="v-sub">{fake_prob:.1%} confidence</div></div></div>'
        else:
            verdict = f'<div class="verdict real">{ICON_CHECK}<div><div class="v-title">Likely real news</div><div class="v-sub">{real_prob:.1%} confidence</div></div></div>'

        fake_chips = "".join(f'<span class="chip fake">{w}</span>' for w in result["fake_words"]) or '<span class="muted">None found</span>'
        real_chips = "".join(f'<span class="chip real">{w}</span>' for w in result["real_words"]) or '<span class="muted">None found</span>'

        html(f"""
        <div class="card">
        {verdict}
        <div class="split"><div class="seg-real" style="width:{real_prob * 100:.1f}%"></div><div class="seg-fake" style="width:{fake_prob * 100:.1f}%"></div></div>
        <div class="split-labels"><span class="l-real">Real {real_prob:.1%}</span><span class="l-fake">Fake {fake_prob:.1%}</span></div>
        <div class="chips-title">Words pushing towards fake</div>{fake_chips}
        <div class="chips-title">Words pushing towards real</div>{real_chips}
        </div>
        """)

        if st.session_state.get("word_count", MIN_WORDS) < MIN_WORDS:
            st.info("Very short text gives a less reliable result. Paste the full article if you can.")

        if st.session_state["sample_label"]:
            st.caption(f"Label of this sample in the dataset: {st.session_state['sample_label']}")