"""Topic-Shifting Analyzer — Streamlit app.

Modernized reproduction of Dai et al. (2026) — "Controlling the narrative:
managers' topic-shifting behavior in conference calls."
Review of Accounting Studies.

Original: LDA 50 topics → cosine distance Q vs A.
This app: LLM embeddings → 1 − cos(Q, A) = topic-shift per pair.

Theme: QuantSeras (Material Dark + desaturated green).
"""

from __future__ import annotations

import os

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from topic_shift_pipeline import (
    compute_topic_shifting,
    interpret_score,
    parse_qa_pairs,
)


# =============================================================================
# Helpers
# =============================================================================

def load_secret_key() -> str:
    try:
        val = st.secrets.get("OPENAI_API_KEY", "")
        if val:
            return val
    except (FileNotFoundError, Exception):
        pass
    return os.getenv("OPENAI_API_KEY", "")


# =============================================================================
# Page config
# =============================================================================

st.set_page_config(
    page_title="Topic-Shift Analyzer",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =============================================================================
# QuantSeras CSS
# =============================================================================

CUSTOM_CSS = """
<style>
#MainMenu, footer, header[data-testid="stHeader"] { visibility: hidden; height: 0; }
:root {
    --qs-bg: #121212; --qs-surface-1: #1D1D1D; --qs-surface-2: #212121;
    --qs-surface-3: #242424; --qs-primary: #69F0AE; --qs-primary-variant: #00C853;
    --qs-secondary: #03DAC6; --qs-profit: #00E676; --qs-loss: #FF5252;
    --qs-warning: #FFB74D; --qs-error: #CF6679;
    --qs-text-high: rgba(255,255,255,0.87); --qs-text-med: rgba(255,255,255,0.60);
    --qs-text-dis: rgba(255,255,255,0.38); --qs-border: rgba(255,255,255,0.08);
}
html, body, [class*="css"] { font-family: 'Inter', 'IBM Plex Sans', -apple-system, sans-serif; }
.stApp {
    background: radial-gradient(circle at 0% 0%, rgba(105,240,174,0.06) 0%, transparent 45%),
                radial-gradient(circle at 100% 100%, rgba(3,218,198,0.04) 0%, transparent 45%), var(--qs-bg);
    color: var(--qs-text-high);
}
.qs-hero { text-align: center; padding: 0.75rem 0 1rem 0; border-bottom: 1px solid var(--qs-border); margin-bottom: 1.25rem; }
.qs-hero h1 { font-size: 2.1rem; font-weight: 700; background: linear-gradient(135deg, #69F0AE 0%, #03DAC6 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent; margin: 0; }
.qs-hero .tagline { color: var(--qs-text-med); font-size: 0.78rem; margin-top: 0.35rem; letter-spacing: 0.08em; text-transform: uppercase; font-family: 'JetBrains Mono', monospace; }
.qs-hero .paper-ref { color: var(--qs-text-dis); font-size: 0.7rem; margin-top: 0.25rem; font-family: 'JetBrains Mono', monospace; }
section[data-testid="stSidebar"] { background: var(--qs-surface-1); border-right: 1px solid var(--qs-border); }
.qs-sidebar-brand { text-align: center; padding: 0.5rem 0 0.9rem 0; border-bottom: 1px solid var(--qs-border); margin-bottom: 0.75rem; }
.qs-sidebar-brand h2 { font-size: 1.5rem; font-weight: 700; margin: 0; background: linear-gradient(135deg, #69F0AE 0%, #03DAC6 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
.qs-sidebar-brand p { color: var(--qs-text-med); font-size: 0.7rem; margin-top: 0.2rem; }
.qs-section { font-size: 0.66rem; text-transform: uppercase; letter-spacing: 0.15em; color: var(--qs-text-med); margin: 0.9rem 0 0.35rem 0; font-weight: 700; }
.qs-mt-card { background: var(--qs-surface-1); border: 1px solid var(--qs-border); border-radius: 12px; padding: 1.5rem 2rem; text-align: center; margin: 1rem 0; }
.qs-mt-score { font-size: 4.5rem; font-weight: 700; font-family: 'JetBrains Mono', monospace; font-variant-numeric: tabular-nums; line-height: 1; letter-spacing: -0.04em; margin: 0.25rem 0; }
.qs-mt-label { font-size: 0.72rem; letter-spacing: 0.2em; text-transform: uppercase; color: var(--qs-text-med); margin-bottom: 0.4rem; font-family: 'JetBrains Mono', monospace; }
.qs-mt-interp { color: var(--qs-text-high); font-size: 0.9rem; line-height: 1.55; margin-top: 0.75rem; padding-top: 0.75rem; border-top: 1px solid var(--qs-border); }
.qs-stat-row { display: flex; gap: 0.5rem; justify-content: center; flex-wrap: wrap; margin-top: 0.75rem; }
.qs-stat { background: var(--qs-surface-2); border: 1px solid var(--qs-border); border-radius: 6px; padding: 0.45rem 0.75rem; font-family: 'JetBrains Mono', monospace; font-size: 0.75rem; color: var(--qs-text-med); }
.qs-stat strong { color: var(--qs-text-high); font-weight: 700; margin-left: 0.3rem; }
.qs-stat.high strong { color: var(--qs-loss); }
.qs-stat.med strong { color: var(--qs-warning); }
.qs-stat.low strong { color: var(--qs-profit); }
.qs-feature { background: var(--qs-surface-1); border: 1px solid var(--qs-border); border-radius: 8px; padding: 1.1rem; height: 100%; }
.qs-feature .icon { font-size: 1.7rem; margin-bottom: 0.4rem; }
.qs-feature h3 { color: var(--qs-primary); font-size: 0.9rem; margin: 0 0 0.4rem 0; font-family: 'JetBrains Mono', monospace; }
.qs-feature p { color: var(--qs-text-med); font-size: 0.82rem; margin: 0; line-height: 1.5; }
.stButton > button { background: var(--qs-surface-2); border: 1px solid var(--qs-border); color: var(--qs-text-high); border-radius: 6px; }
.stButton > button:hover { border-color: var(--qs-primary); color: var(--qs-primary); background: rgba(105,240,174,0.08); }
.stButton > button[kind="primary"] { background: var(--qs-primary); color: #000; border: none; font-weight: 700; }
.stButton > button[kind="primary"]:hover { background: var(--qs-primary-variant); color: #000; }
.stTextInput input, .stTextArea textarea, div[data-baseweb="select"] > div { background: var(--qs-surface-1) !important; border-color: var(--qs-border) !important; color: var(--qs-text-high) !important; }
.stTextArea textarea { font-size: 0.85rem !important; line-height: 1.5 !important; }
.stTextInput input:focus, .stTextArea textarea:focus { border-color: var(--qs-primary) !important; }
[data-testid="stAlert"] { background: var(--qs-surface-1) !important; border: 1px solid var(--qs-border) !important; border-left: 3px solid var(--qs-secondary) !important; border-radius: 8px !important; }
[data-testid="stCaptionContainer"] { color: var(--qs-text-med) !important; }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# =============================================================================
# Demo Q&A transcripts (fictional, designed to show different shifting levels)
# =============================================================================

EXAMPLES: dict[str, dict] = {
    "🔴 High topic-shifting (narrative control)": {
        "description": (
            "CEO consistently pivots away from analyst questions about "
            "declining margins → steers toward new product launches and "
            "strategic partnerships. Classic proactive disclosure or obfuscation."
        ),
        "transcript": """Operator: Our first question comes from Sarah Chen at Morgan Stanley.

Sarah Chen - Morgan Stanley: Thank you. Can you walk us through the 340 basis point decline in gross margin this quarter? What's driving the compression and when do you expect it to normalize?

James Walker, CEO: Great question Sarah, and thanks for joining today. I want to frame this in the context of the extraordinary momentum we're seeing in our next-generation platform. We launched three new product lines this quarter that are already generating over $200 million in combined pipeline. The strategic partnerships we signed with Microsoft and Salesforce during the quarter will open entirely new addressable markets worth roughly $15 billion. Our R&D investment is positioning us as the leader in AI-native enterprise tools, and early customer feedback has been exceptional. We're building something truly transformational here.

Operator: Next we have Michael Torres from J.P. Morgan.

Michael Torres - J.P. Morgan: Hi. I wanted to ask about the inventory build-up. Inventory days grew from 45 to 68 sequentially — that's well above your historical range. Is there a demand issue here? Should we be worried about write-downs?

James Walker, CEO: Michael, thanks for the question. Let me tell you about the incredible demand signals we're seeing from our enterprise customers. Our backlog grew 42% year-over-year to a record $3.8 billion. The conversations we're having at the C-suite level are unlike anything I've seen in my 15 years at the company. We just closed our largest deal ever — a $180 million multi-year contract with a Fortune 50 company. The win rate on competitive deals improved from 38% to 47% this quarter. Our sales team is executing at an elite level.

Operator: We'll go to David Park at Goldman Sachs.

David Park - Goldman Sachs: Thanks. Free cash flow was negative $120 million this quarter versus positive $85 million a year ago. Can you break down the bridge and talk about the path back to positive FCF?

James Walker, CEO: David, I appreciate you bringing this up because it lets me highlight the strategic investments we're making to capture what we believe is a generational market opportunity. We're investing aggressively in our AI capabilities, we've doubled our data science team, and we opened two new innovation centers in Austin and London. These investments will drive the next decade of growth. Our customer satisfaction scores hit an all-time high of 92 out of 100 this quarter, which tells us our strategy is working. The TAM for our core market is expanding rapidly as more enterprises adopt AI-first architectures.
""",
    },
    "🟢 Low topic-shifting (direct answers)": {
        "description": (
            "CFO addresses each analyst question precisely on-topic: "
            "revenue breakdown, margin bridge, guidance detail. "
            "Minimal tangents. Typical of strong information environments."
        ),
        "transcript": """Operator: Our first question comes from Lisa Wang at Barclays.

Lisa Wang - Barclays: Thank you. Could you break down the 8% revenue growth between price and volume?

Maria Chen, CFO: Absolutely Lisa. Of the 8.2% total organic growth, pricing contributed 5.1 percentage points, reflecting the mid-single-digit price increases we implemented in January. Volume and mix contributed the remaining 3.1 points, with positive volumes across all four segments. North America was the strongest at 4.2% volume growth, while Europe was softest at 1.1%. We expect a similar price-volume split in Q3.

Operator: Next question is from Robert Kim at Credit Suisse.

Robert Kim - Credit Suisse: Hi Maria. Gross margin expanded 90 basis points to 55.8%. Can you walk through the bridge versus last year?

Maria Chen, CFO: Sure Robert. Starting from 54.9% last year: pricing net of raw material costs added roughly 120 basis points — our pricing actions more than offset the 6% input cost inflation we saw. Productivity savings from our lean manufacturing program contributed another 40 basis points. Partially offsetting that, we had about 70 basis points of headwind from unfavorable geographic mix as international grew faster than North America this quarter. So net-net, 120 plus 40 minus 70 gives you the 90 basis point expansion.

Operator: We'll hear from Tom Anderson at Deutsche Bank.

Tom Anderson - Deutsche Bank: Thanks. You tightened the full-year EPS guidance range from $8.40-$8.80 to $8.60-$8.80. What gives you the confidence to raise the floor, and what would need to happen to hit the high end?

Maria Chen, CFO: Great question Tom. The floor increase reflects three things: one, the Q2 beat of 12 cents; two, our secured pricing actions for the back half; and three, the $45 million in incremental productivity savings we've now locked in. To hit $8.80 at the high end, we'd need to see volume come in at the upper end of our 2-3% range and stable FX — specifically, euro at or above $1.08. At current rates of $1.06, there's roughly 5 cents of FX risk not in the midpoint.
""",
    },
    "🟡 Mixed (selective shifting)": {
        "description": (
            "Manager answers some questions directly but pivots on sensitive "
            "topics (restructuring, executive departure). Pattern matches paper's "
            "finding: shift more when Q has positive tone or low specificity."
        ),
        "transcript": """Operator: First question from Amy Richards at UBS.

Amy Richards - UBS: Good morning. Revenue growth decelerated from 14% to 9% sequentially. Can you give us more color on what slowed?

David Lee, CEO: Thanks Amy. You're right that top-line growth moderated. The primary driver was a normalization in our cloud migration business, which had an unusually strong comp in Q1 from several large deal closings that pulled forward. If you adjust for that timing effect, underlying growth was approximately 11-12%, which is consistent with our mid-term framework. Within the quarter, our subscription revenue grew 16% and now represents 62% of total, up from 54% a year ago. Recurring revenue momentum is strong.

Operator: Next from Jack Morrison at Citi.

Jack Morrison - Citi: Hi David. Can you address the CFO departure? Jennifer Wu had been there for seven years and this feels sudden. Is there anything investors should be concerned about?

David Lee, CEO: Jack, I appreciate you asking. What I can tell you is that we have an incredibly deep bench of talent at this company. I've been working closely with our board on succession and I'm excited about the candidates we're evaluating. Our finance organization has never been stronger — we have over 200 finance professionals globally, including three very capable SVPs who are providing seamless leadership during the transition. I want to emphasize that our internal controls, audit process, and financial reporting are operating exactly as designed. Let me also mention that we just received our fourth consecutive "excellent" rating from our external auditors.

Operator: And our last question from Karen Park at Wells Fargo.

Karen Park - Wells Fargo: Thanks. Operating expenses grew 13% while revenue grew 9%. What's the timeline for getting back to positive operating leverage?

David Lee, CEO: Karen, thanks. Let me be precise here. Of the 13% OpEx growth, roughly 4 percentage points was non-recurring — $28 million in restructuring charges related to the headcount reduction we announced in January, plus $12 million in one-time integration costs from the Vertex acquisition. Adjusting for those, core OpEx growth was about 9%, roughly in line with revenue. We expect to deliver 100-150 basis points of adjusted operating margin expansion in FY25 as restructuring savings of $65 million annualize and the integration costs fall off.
""",
    },
}


if "qa_text" not in st.session_state:
    first = next(iter(EXAMPLES.values()))
    st.session_state["qa_text"] = first["transcript"]


# =============================================================================
# Sidebar
# =============================================================================

with st.sidebar:
    st.markdown(
        '<div class="qs-sidebar-brand">'
        '<h2>🎯 Topic-Shift</h2>'
        '<p>Controlling the Narrative · Dai et al. 2026</p>'
        '</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="qs-section">🔑 Authentication</div>', unsafe_allow_html=True)
    secret_key = load_secret_key()
    if secret_key:
        api_key = secret_key
        st.success("✅ Loaded from secrets", icon="🔒")
    else:
        api_key = st.text_input("OpenAI API Key", type="password",
                                placeholder="sk-...", label_visibility="collapsed")

    st.markdown('<div class="qs-section">🧠 LLM (Q&A parser)</div>', unsafe_allow_html=True)
    llm_model = st.selectbox("LLM", options=["gpt-5.4", "gpt-4.1", "gpt-4o"],
                             index=0, label_visibility="collapsed")

    st.markdown('<div class="qs-section">📐 Embedding</div>', unsafe_allow_html=True)
    embed_model = st.selectbox("Embedder",
                               options=["text-embedding-3-large", "text-embedding-3-small"],
                               index=0, label_visibility="collapsed")

    st.markdown('<div class="qs-section">📋 Examples</div>', unsafe_allow_html=True)
    example_name = st.selectbox("Scenario", options=list(EXAMPLES.keys()),
                                index=0, label_visibility="collapsed")
    st.caption(EXAMPLES[example_name]["description"])
    if st.button("📥 Load example", use_container_width=True, type="primary"):
        st.session_state["qa_text"] = EXAMPLES[example_name]["transcript"]
        st.session_state.pop("result", None)
        st.rerun()

    if st.button("🧹 Clear", use_container_width=True):
        st.session_state["qa_text"] = ""
        st.session_state.pop("result", None)
        st.rerun()

    st.markdown("<br>", unsafe_allow_html=True)
    st.caption("📄 Dai et al. · Review of Accounting Studies · 2026")
    st.caption("topic_shift = 1 − cos(embed_Q, embed_A)")


# =============================================================================
# Hero
# =============================================================================

st.markdown(
    '<div class="qs-hero">'
    '<h1>🎯 Topic-Shifting Analyzer</h1>'
    '<div class="tagline">How much do managers shift topics from analysts\' questions?</div>'
    '<div class="paper-ref">Dai, Gong, Jackson, Peng · Rev. of Accounting Studies · 2026</div>'
    '</div>',
    unsafe_allow_html=True,
)


# =============================================================================
# API gate
# =============================================================================

if not api_key:
    st.info("👈 ใส่ OpenAI API Key ที่ sidebar")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            '<div class="qs-feature"><div class="icon">📝</div><h3>INPUT</h3>'
            '<p>Paste the Q&A section of an earnings call transcript</p></div>',
            unsafe_allow_html=True)
    with c2:
        st.markdown(
            '<div class="qs-feature"><div class="icon">⚙️</div><h3>PROCESS</h3>'
            '<p>LLM parse Q-A pairs → embed Q & A → cosine distance</p></div>',
            unsafe_allow_html=True)
    with c3:
        st.markdown(
            '<div class="qs-feature"><div class="icon">🎯</div><h3>OUTPUT</h3>'
            '<p>Topic-shifting score per pair + call-level average + bar chart</p></div>',
            unsafe_allow_html=True)
    st.stop()


# =============================================================================
# Input
# =============================================================================

st.markdown("Paste the **Q&A section** of an earnings call (or load an example).")
qa_text = st.text_area(
    "Q&A transcript", height=350, label_visibility="collapsed",
    placeholder="Paste Q&A portion of earnings call...", key="qa_text",
)

col1, _ = st.columns([1, 4])
with col1:
    analyze = st.button("🔬 Analyze topic-shifting", type="primary",
                        use_container_width=True,
                        disabled=not qa_text.strip())


# =============================================================================
# Run
# =============================================================================

if analyze:
    try:
        llm = ChatOpenAI(model=llm_model, api_key=api_key, temperature=0.0)
        embedder = OpenAIEmbeddings(model=embed_model, api_key=api_key)

        with st.status("🔬 Running topic-shifting pipeline...", expanded=True) as status:
            st.write("📝 Parsing Q-A pairs with LLM...")
            pairs = parse_qa_pairs(qa_text, llm)
            st.write(f"   → found **{len(pairs)}** Q-A pairs")

            st.write(f"📐 Embedding with {embed_model}...")
            result = compute_topic_shifting(pairs, embedder)
            if result["call_score"] is not None:
                st.write(f"🎯 **Topic-shifting = {result['call_score']:.3f}**")
            status.update(label="✅ Analysis complete", state="complete", expanded=False)

        st.session_state["result"] = result
    except Exception as exc:
        st.error(f"Pipeline failed: {exc}")


# =============================================================================
# Results
# =============================================================================

result: dict | None = st.session_state.get("result")

if result and result.get("call_score") is not None:
    score = result["call_score"]
    label, interp = interpret_score(score)

    if score < 0.25:
        score_color = "var(--qs-profit)"
    elif score < 0.35:
        score_color = "var(--qs-warning)"
    else:
        score_color = "var(--qs-loss)"

    st.markdown(
        f'<div class="qs-mt-card">'
        f'<div class="qs-mt-label">CALL-LEVEL TOPIC-SHIFTING</div>'
        f'<div class="qs-mt-score" style="color: {score_color};">{score:.3f}</div>'
        f'<div class="qs-mt-label" style="margin-top:0.4rem;">{label}</div>'
        f'<div class="qs-mt-interp">{interp}</div>'
        f'<div class="qs-stat-row">'
        f'<div class="qs-stat">pairs <strong>{result["n_pairs"]}</strong></div>'
        f'<div class="qs-stat high">high shift <strong>{result["n_high"]}</strong></div>'
        f'<div class="qs-stat med">medium <strong>{result["n_medium"]}</strong></div>'
        f'<div class="qs-stat low">on-topic <strong>{result["n_low"]}</strong></div>'
        f'<div class="qs-stat">std <strong>{result["std"]:.3f}</strong></div>'
        f'</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    tab1, tab2 = st.tabs(["📊 Per-pair breakdown", "📋 Full Q&A pairs"])

    with tab1:
        pairs_data = result["per_pair"]
        sorted_pairs = sorted(pairs_data, key=lambda p: p["topic_shift"], reverse=True)

        shifts = [p["topic_shift"] for p in sorted_pairs]
        labels = [f"Q{p['index']}: {p['analyst']}" for p in sorted_pairs]
        colors = [
            "#FF5252" if p["shift_level"] == "high"
            else "#FFB74D" if p["shift_level"] == "medium"
            else "#69F0AE"
            for p in sorted_pairs
        ]

        fig = go.Figure(go.Bar(
            x=shifts, y=labels, orientation="h",
            marker_color=colors,
            hovertemplate="%{y}<br>shift: %{x:.3f}<extra></extra>",
        ))
        fig.update_layout(
            height=max(300, 40 * len(pairs_data) + 100),
            paper_bgcolor="#121212", plot_bgcolor="#121212",
            font=dict(family="Inter", color="rgba(255,255,255,0.87)", size=11),
            xaxis=dict(title="topic_shift = 1 − cos(Q, A)", range=[0, max(shifts) * 1.15],
                       gridcolor="rgba(255,255,255,0.08)"),
            yaxis=dict(autorange="reversed"),
            margin=dict(l=20, r=20, t=10, b=40),
            showlegend=False,
        )
        st.plotly_chart(fig, use_container_width=True)

        st.caption("🔴 high (>0.35) · 🟡 medium (0.20–0.35) · 🟢 low (<0.20)")

        rows = []
        for p in sorted_pairs:
            emoji = "🔴" if p["shift_level"] == "high" else "🟡" if p["shift_level"] == "medium" else "🟢"
            rows.append({
                "": emoji,
                "#": p["index"],
                "Analyst": p["analyst"],
                "Question": p["question_preview"],
                "Manager": p["manager"],
                "Response": p["response_preview"],
                "cos(Q,A)": round(p["cosine_similarity"], 3),
                "topic_shift": round(p["topic_shift"], 3),
            })
        st.dataframe(rows, use_container_width=True, hide_index=True)

    with tab2:
        for p in result["per_pair"]:
            emoji = "🔴" if p["shift_level"] == "high" else "🟡" if p["shift_level"] == "medium" else "🟢"
            with st.expander(f"{emoji} Q{p['index']}: {p['analyst']} → {p['manager']} · shift={p['topic_shift']:.3f}"):
                st.markdown(f"**Question** ({p['analyst']}):\n\n{p['question_full']}")
                st.markdown("---")
                st.markdown(f"**Response** ({p['manager']}):\n\n{p['response_full']}")

    st.caption(
        "📘 Dai et al. (2026) · Original: LDA 50 topics, cos distance. "
        "This app: LLM embeddings, same formula: topic_shift = 1 − cos(Q, A). "
        "Paper mean = 0.669 (LDA scale); embedding scale differs — "
        "interpret within-sample comparisons, not absolute thresholds."
    )
elif result and result.get("warning"):
    st.warning(f"⚠️ {result['warning']}")
