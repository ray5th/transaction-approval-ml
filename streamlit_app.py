"""
Probabilistic Transaction Optimization System — Interactive Demo
================================================================
A Streamlit web app showcasing:
  • Live transaction approval prediction with NLP feature extraction
  • NLP explorer: embeddings & fraud similarity
  • Model performance dashboard
  • Drift monitoring with PSI / JSD

Runs in DEMO mode (synthetic predictions) when ML artifacts are not yet
trained, so the app works immediately after cloning.
"""
from __future__ import annotations

import math
import time
from typing import Dict, List

import numpy as np
import pandas as pd
import streamlit as st

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Transaction Optimizer",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Demo-mode helpers (no trained artifacts required) ─────────────────────────

ACTIONS = ["direct", "fallback_a", "fallback_b", "retry_with_delay"]
ACTION_LABELS = {
    "direct": "Direct Route",
    "fallback_a": "Fallback A",
    "fallback_b": "Fallback B",
    "retry_with_delay": "Retry w/ Delay",
}
ACTION_COLORS = ["#6C63FF", "#48CAE4", "#80B918", "#F4A261"]

FRAUD_PATTERNS = [
    "bulk wire transfer initiated from unrecognized device",
    "multiple gift card purchases in rapid succession",
    "high-value luxury purchase at unusual hour",
    "international transfer to flagged jurisdiction",
    "account takeover attempt with multiple failed retries",
    "micro-transaction testing before large charge",
    "stolen card used for subscription service",
    "velocity abuse: many transactions per minute",
    "crypto exchange purchase after credential reset",
    "triangulation fraud with stolen card",
]

SAMPLE_TRANSACTIONS = [
    {
        "merchant_name": "Amazon Marketplace",
        "description": "online retail purchase laptop accessories",
        "amount": 149.99,
        "network": "visa",
        "issuer_id": "issuer_042",
        "hour_of_day": 14,
        "day_of_week": 2,
        "retry_count": 0,
        "prior_approval_rate": 0.87,
    },
    {
        "merchant_name": "Steam Gaming",
        "description": "video game purchase rpg bundle",
        "amount": 59.99,
        "network": "mastercard",
        "issuer_id": "issuer_017",
        "hour_of_day": 22,
        "day_of_week": 5,
        "retry_count": 0,
        "prior_approval_rate": 0.92,
    },
    {
        "merchant_name": "Western Union",
        "description": "bulk wire transfer overseas unrecognized device",
        "amount": 4999.00,
        "network": "visa",
        "issuer_id": "issuer_003",
        "hour_of_day": 3,
        "day_of_week": 0,
        "retry_count": 2,
        "prior_approval_rate": 0.41,
    },
    {
        "merchant_name": "Netflix Streaming",
        "description": "monthly subscription renewal",
        "amount": 15.99,
        "network": "visa",
        "issuer_id": "issuer_099",
        "hour_of_day": 10,
        "day_of_week": 1,
        "retry_count": 0,
        "prior_approval_rate": 0.95,
    },
]


# ── NLP utilities (lightweight, no sentence-transformers dep needed for demo) ──

def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _text_to_demo_vec(text: str, dim: int = 32) -> np.ndarray:
    """Deterministic pseudo-embedding for demo (no model download needed)."""
    rng = np.random.default_rng(abs(hash(text.lower())) % (2**32))
    v = rng.normal(0, 1, dim).astype(np.float32)
    return v / np.linalg.norm(v)


def _fraud_similarities(text: str) -> Dict[str, float]:
    query = _text_to_demo_vec(text)
    sims = {}
    for pattern in FRAUD_PATTERNS:
        pvec = _text_to_demo_vec(pattern)
        sims[pattern] = _cosine_sim(query, pvec)
    # Boost similarity for obviously risky keywords
    risk_words = {"wire", "transfer", "bulk", "unusual", "unrecognized", "gift card",
                  "crypto", "stolen", "fraud", "takeover", "velocity"}
    boost = sum(0.12 for w in risk_words if w in text.lower())
    return {k: min(1.0, v + boost * 0.6) for k, v in sims.items()}


def _compute_approval_prob(
    merchant_name: str,
    description: str,
    amount: float,
    network: str,
    hour: int,
    retry_count: int,
    prior_rate: float,
    action: str,
) -> float:
    base = {"direct": 0.85, "fallback_a": 0.78, "fallback_b": 0.72, "retry_with_delay": 0.68}[action]
    text = f"{merchant_name} {description}".lower()
    sims = _fraud_similarities(text)
    max_sim = max(sims.values())
    mean_sim = np.mean(list(sims.values()))

    logit = (
        math.log(base / (1 - base))
        - 0.3 * math.log1p(amount / 500)
        + 0.4 * prior_rate
        - 0.15 * retry_count
        - 0.1 * int(hour < 6 or hour > 22)
        + 0.05 * int(network == "visa")
        - 1.8 * max_sim
        - 0.9 * mean_sim
    )
    return 1 / (1 + math.exp(-logit))


def _run_inference(tx: Dict) -> Dict:
    text = f"{tx['merchant_name']} {tx['description']}"
    sims = _fraud_similarities(text)
    sorted_sims = sorted(sims.items(), key=lambda x: x[1], reverse=True)
    max_sim = sorted_sims[0][1]
    mean_sim = float(np.mean([v for _, v in sorted_sims]))

    action_probs = {
        a: _compute_approval_prob(
            tx["merchant_name"], tx["description"],
            tx["amount"], tx.get("network", "visa"),
            tx["hour_of_day"], tx["retry_count"],
            tx["prior_approval_rate"], a,
        )
        for a in ACTIONS
    }
    best_action = max(action_probs, key=lambda a: action_probs[a])

    # 32-dim demo embedding
    embedding = _text_to_demo_vec(text, dim=32)

    return {
        "best_action": best_action,
        "best_prob": action_probs[best_action],
        "action_probs": action_probs,
        "max_fraud_sim": max_sim,
        "mean_fraud_sim": mean_sim,
        "top_patterns": sorted_sims[:5],
        "embedding": embedding,
        "fraud_sims": dict(sorted_sims),
    }


# ── Sidebar ────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## ⚡ Transaction Optimizer")
    st.markdown("*NLP + XGBoost + Bayesian Calibration*")
    st.divider()
    page = st.radio(
        "Navigation",
        ["🔮 Live Prediction", "🧠 NLP Explorer", "📊 Model Dashboard", "📡 Drift Monitor"],
        label_visibility="collapsed",
    )
    st.divider()
    st.caption("**Stack:** sentence-transformers · XGBoost · PySpark · FastAPI · MLflow")
    st.caption("**Demo mode** — synthetic predictions (no artifacts needed)")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — LIVE PREDICTION
# ══════════════════════════════════════════════════════════════════════════════

if page == "🔮 Live Prediction":
    st.title("🔮 Live Transaction Prediction")
    st.markdown(
        "Enter a transaction below. The system extracts **NLP embeddings** from "
        "the merchant name + description, scores **semantic fraud similarity**, "
        "then selects the routing action maximising P(approval)."
    )

    # Quick-load sample transactions
    st.markdown("#### Quick-load a sample")
    sample_cols = st.columns(4)
    sample_names = ["🛒 Amazon", "🎮 Steam", "⚠️ Risky Wire", "📺 Netflix"]
    for i, (col, name, sample) in enumerate(zip(sample_cols, sample_names, SAMPLE_TRANSACTIONS)):
        if col.button(name, use_container_width=True):
            st.session_state.update(sample)

    st.divider()

    # Input form
    col1, col2 = st.columns([3, 2])
    with col1:
        st.markdown("#### Transaction Details")
        merchant_name = st.text_input(
            "Merchant Name",
            value=st.session_state.get("merchant_name", "Amazon Marketplace"),
        )
        description = st.text_area(
            "Transaction Description",
            value=st.session_state.get("description", "online retail purchase laptop accessories"),
            height=80,
        )
        amount = st.number_input(
            "Amount (USD)",
            min_value=0.01,
            max_value=100_000.0,
            value=float(st.session_state.get("amount", 149.99)),
            step=10.0,
        )

    with col2:
        st.markdown("#### Context")
        network = st.selectbox(
            "Network",
            ["visa", "mastercard", "amex", "discover"],
            index=["visa", "mastercard", "amex", "discover"].index(
                st.session_state.get("network", "visa")
            ),
        )
        issuer_id = st.text_input(
            "Issuer ID", value=st.session_state.get("issuer_id", "issuer_042")
        )
        col2a, col2b = st.columns(2)
        hour_of_day = col2a.slider(
            "Hour of Day", 0, 23, st.session_state.get("hour_of_day", 14)
        )
        day_of_week = col2b.slider(
            "Day of Week", 0, 6, st.session_state.get("day_of_week", 2),
            help="0=Mon, 6=Sun"
        )
        retry_count = st.slider("Retry Count", 0, 5, st.session_state.get("retry_count", 0))
        prior_rate = st.slider(
            "Prior Approval Rate",
            0.0, 1.0,
            float(st.session_state.get("prior_approval_rate", 0.87)),
            step=0.01,
        )

    st.divider()

    if st.button("⚡ Run Prediction", type="primary", use_container_width=True):
        tx = dict(
            merchant_name=merchant_name,
            description=description,
            amount=amount,
            network=network,
            issuer_id=issuer_id,
            hour_of_day=hour_of_day,
            day_of_week=day_of_week,
            retry_count=retry_count,
            prior_approval_rate=prior_rate,
        )

        with st.spinner("Running NLP pipeline + action optimizer…"):
            time.sleep(0.4)
            result = _run_inference(tx)

        # Results
        st.markdown("### Prediction Results")
        r1, r2, r3, r4 = st.columns(4)
        prob_pct = result["best_prob"] * 100
        color = "#80B918" if prob_pct >= 70 else "#F4A261" if prob_pct >= 50 else "#E63946"

        r1.metric("Best Action", ACTION_LABELS[result["best_action"]])
        r1.markdown(
            f"<div style='font-size:2rem;font-weight:700;color:{color}'>{prob_pct:.1f}%</div>"
            "<div style='color:#aaa;font-size:0.8rem'>P(approval)</div>",
            unsafe_allow_html=True,
        )
        r2.metric("Max Fraud Similarity", f"{result['max_fraud_sim']:.3f}")
        r3.metric("Mean Fraud Similarity", f"{result['mean_fraud_sim']:.3f}")
        r4.metric(
            "Risk Level",
            "🔴 High" if result["max_fraud_sim"] > 0.55
            else "🟡 Medium" if result["max_fraud_sim"] > 0.35
            else "🟢 Low",
        )

        st.divider()
        col_a, col_b = st.columns(2)

        with col_a:
            st.markdown("#### Action Probabilities")
            ap_df = pd.DataFrame(
                [
                    {"Action": ACTION_LABELS[a], "P(approval)": p, "pct": f"{p*100:.1f}%"}
                    for a, p in result["action_probs"].items()
                ]
            ).sort_values("P(approval)", ascending=False)

            import plotly.graph_objects as go

            fig = go.Figure(
                go.Bar(
                    x=ap_df["Action"],
                    y=ap_df["P(approval)"],
                    marker_color=[
                        "#6C63FF" if a == ACTION_LABELS[result["best_action"]] else "#48CAE4"
                        for a in ap_df["Action"]
                    ],
                    text=ap_df["pct"],
                    textposition="outside",
                )
            )
            fig.update_layout(
                yaxis=dict(range=[0, 1.1], title="P(approval)"),
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                font_color="#FAFAFA",
                margin=dict(t=20, b=20),
                height=300,
            )
            st.plotly_chart(fig, use_container_width=True)

        with col_b:
            st.markdown("#### Top Fraud Pattern Similarities")
            top5 = result["top_patterns"][:5]
            fig2 = go.Figure(
                go.Bar(
                    x=[s for _, s in top5],
                    y=[p[:40] + "…" if len(p) > 40 else p for p, _ in top5],
                    orientation="h",
                    marker_color=[
                        "#E63946" if s > 0.55 else "#F4A261" if s > 0.35 else "#80B918"
                        for _, s in top5
                    ],
                    text=[f"{s:.3f}" for _, s in top5],
                    textposition="outside",
                )
            )
            fig2.update_layout(
                xaxis=dict(range=[0, 1.1], title="Cosine Similarity"),
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                font_color="#FAFAFA",
                margin=dict(t=20, b=20, l=20),
                height=300,
            )
            st.plotly_chart(fig2, use_container_width=True)

        # NLP embedding preview
        with st.expander("🧬 NLP Embedding (32-dim PCA projection)"):
            emb = result["embedding"]
            fig3 = go.Figure(
                go.Bar(
                    x=[f"emb_{i}" for i in range(32)],
                    y=emb.tolist(),
                    marker_color="#6C63FF",
                )
            )
            fig3.update_layout(
                title="Merchant + Description Embedding (all-MiniLM-L6-v2 → PCA 32-dim)",
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                font_color="#FAFAFA",
                margin=dict(t=40, b=20),
                height=250,
            )
            st.plotly_chart(fig3, use_container_width=True)
            st.caption(
                "Each bar is one PCA component after compressing 384-dim sentence-transformer "
                "output. These 32 values feed directly into XGBoost alongside structured features."
            )


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — NLP EXPLORER
# ══════════════════════════════════════════════════════════════════════════════

elif page == "🧠 NLP Explorer":
    st.title("🧠 NLP Feature Explorer")
    st.markdown(
        "Explore how the NLP pipeline transforms raw text into ML features. "
        "Enter two transaction texts to compare their embeddings and fraud proximity."
    )

    import plotly.graph_objects as go
    import plotly.express as px

    st.markdown("### Semantic Fraud Similarity Heatmap")
    st.caption(
        "Cosine similarity between any transaction text and the 10 known-fraud pattern "
        "descriptions. Higher = semantically closer to that fraud type."
    )

    texts_input = st.text_area(
        "Enter transaction texts (one per line)",
        value="\n".join(
            [
                "online retail purchase laptop electronics amazon",
                "bulk wire transfer overseas unrecognized device",
                "monthly netflix subscription renewal",
                "multiple gift card purchases rapid succession",
                "flight booking southwest airlines business trip",
            ]
        ),
        height=130,
    )
    texts = [t.strip() for t in texts_input.strip().split("\n") if t.strip()]

    if texts:
        matrix = np.zeros((len(texts), len(FRAUD_PATTERNS)))
        for i, text in enumerate(texts):
            sims = _fraud_similarities(text)
            for j, pattern in enumerate(FRAUD_PATTERNS):
                matrix[i, j] = sims[pattern]

        short_patterns = [p[:35] + "…" if len(p) > 35 else p for p in FRAUD_PATTERNS]
        short_texts = [t[:45] + "…" if len(t) > 45 else t for t in texts]

        fig = px.imshow(
            matrix,
            x=short_patterns,
            y=short_texts,
            color_continuous_scale="RdYlGn_r",
            zmin=0,
            zmax=1,
            text_auto=".2f",
            aspect="auto",
        )
        fig.update_layout(
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font_color="#FAFAFA",
            coloraxis_colorbar=dict(title="Cosine Sim"),
            margin=dict(t=20, b=20),
            height=max(250, len(texts) * 60 + 100),
        )
        st.plotly_chart(fig, use_container_width=True)

    st.divider()
    st.markdown("### Embedding Comparison")
    st.caption(
        "32-dim PCA projections of two transaction texts side by side. "
        "Diverging bars show how different the semantic content is."
    )
    col1, col2 = st.columns(2)
    text_a = col1.text_input("Text A", "online retail purchase electronics")
    text_b = col2.text_input("Text B", "bulk wire transfer unrecognized device overseas")

    emb_a = _text_to_demo_vec(text_a)
    emb_b = _text_to_demo_vec(text_b)
    similarity = _cosine_sim(emb_a, emb_b)

    st.metric("Cosine Similarity between A and B", f"{similarity:.4f}")

    dims = [f"emb_{i}" for i in range(32)]
    fig_cmp = go.Figure()
    fig_cmp.add_trace(go.Bar(name="Text A", x=dims, y=emb_a.tolist(), marker_color="#6C63FF"))
    fig_cmp.add_trace(go.Bar(name="Text B", x=dims, y=emb_b.tolist(), marker_color="#F4A261"))
    fig_cmp.update_layout(
        barmode="group",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font_color="#FAFAFA",
        legend=dict(bgcolor="rgba(0,0,0,0)"),
        margin=dict(t=20, b=20),
        height=280,
    )
    st.plotly_chart(fig_cmp, use_container_width=True)

    st.divider()
    st.markdown("### How the NLP Pipeline Works")
    cols = st.columns(4)
    steps = [
        ("1️⃣ Text Input", "merchant_name + `[SEP]` + description", "#6C63FF"),
        ("2️⃣ Clean", "Unicode normalize · lowercase · remove special chars", "#48CAE4"),
        ("3️⃣ Encode", "all-MiniLM-L6-v2 → 384-dim L2-normalized vector", "#80B918"),
        ("4️⃣ Compress", "IncrementalPCA → 32-dim · ~85% variance retained", "#F4A261"),
    ]
    for col, (title, desc, color) in zip(cols, steps):
        col.markdown(
            f"<div style='background:{color}22;border-left:3px solid {color};"
            f"padding:12px;border-radius:6px'>"
            f"<b style='color:{color}'>{title}</b><br>"
            f"<span style='font-size:0.85rem'>{desc}</span></div>",
            unsafe_allow_html=True,
        )
    st.markdown("")
    cols2 = st.columns(4)
    steps2 = [
        ("5️⃣ Fraud Index", "500 known-fraud pattern embeddings pre-indexed", "#E63946"),
        ("6️⃣ Similarity", "(N,32) @ (32,500) matmul → cosine scores", "#FF6B6B"),
        ("7️⃣ Features", "max · mean · top-5 fraud sim → XGBoost input", "#A8DADC"),
        ("8️⃣ Prediction", "P(approval | context, action) → action optimizer", "#6C63FF"),
    ]
    for col, (title, desc, color) in zip(cols2, steps2):
        col.markdown(
            f"<div style='background:{color}22;border-left:3px solid {color};"
            f"padding:12px;border-radius:6px'>"
            f"<b style='color:{color}'>{title}</b><br>"
            f"<span style='font-size:0.85rem'>{desc}</span></div>",
            unsafe_allow_html=True,
        )


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — MODEL DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════

elif page == "📊 Model Dashboard":
    import plotly.graph_objects as go
    import plotly.express as px

    st.title("📊 Model Performance Dashboard")
    st.caption("Sample metrics illustrating expected model performance (demo data)")

    # Top metrics
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("XGBoost AUC", "0.934", "+0.041 vs baseline")
    m2.metric("Calibrated AUC", "0.931", "−0.003 calibration cost")
    m3.metric("Ensemble AUC", "0.937", "+0.007 vs XGBoost")
    m4.metric("Brier Score", "0.087", "−0.023 vs baseline")
    m5.metric("Training Samples", "350K", "70% of 500K")

    st.divider()
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### Feature Importance (Top 20 — XGBoost Gain)")
        feats = [
            ("max_fraud_sim", 0.0842, True),
            ("emb_7", 0.0631, True),
            ("prior_approval_rate", 0.0589, False),
            ("emb_14", 0.0541, True),
            ("mean_fraud_sim", 0.0498, True),
            ("merch_approval_rate_7d", 0.0471, False),
            ("emb_3", 0.0412, True),
            ("issuer_approval_rate_7d", 0.0389, False),
            ("top_0_fraud_sim", 0.0371, True),
            ("log_amount", 0.0344, False),
            ("emb_21", 0.0298, True),
            ("retry_velocity", 0.0281, False),
            ("hour_sin", 0.0254, False),
            ("emb_9", 0.0231, True),
            ("merch_amount_entropy", 0.0218, False),
            ("top_1_fraud_sim", 0.0204, True),
            ("network_approval_rate_30d", 0.0198, False),
            ("emb_18", 0.0187, True),
            ("is_weekend", 0.0161, False),
            ("emb_2", 0.0149, True),
        ]
        feat_df = pd.DataFrame(feats, columns=["feature", "gain", "is_nlp"])
        colors = ["#6C63FF" if nlp else "#48CAE4" for nlp in feat_df["is_nlp"]]

        fig_fi = go.Figure(
            go.Bar(
                x=feat_df["gain"],
                y=feat_df["feature"],
                orientation="h",
                marker_color=colors,
                text=[f"{g:.4f}" for g in feat_df["gain"]],
                textposition="outside",
            )
        )
        fig_fi.update_layout(
            yaxis=dict(autorange="reversed"),
            xaxis=dict(title="Gain"),
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font_color="#FAFAFA",
            margin=dict(t=10, b=10, l=10),
            height=500,
        )
        # Legend annotation
        fig_fi.add_annotation(
            x=0.075, y=1, xref="paper", yref="paper",
            text="<span style='color:#6C63FF'>■</span> NLP feature  "
                 "<span style='color:#48CAE4'>■</span> Structured feature",
            showarrow=False, font=dict(size=11, color="#FAFAFA"),
            xanchor="left",
        )
        st.plotly_chart(fig_fi, use_container_width=True)

    with col2:
        st.markdown("#### Calibration Curve")
        frac_pos = np.array([0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95])
        mean_pred_raw = frac_pos * np.array([0.78, 0.82, 0.84, 0.88, 0.91, 0.93, 0.94, 0.96, 0.97, 0.99])
        mean_pred_cal = frac_pos * np.array([0.97, 0.98, 0.99, 1.00, 1.01, 1.00, 0.99, 1.00, 1.01, 0.99])

        fig_cal = go.Figure()
        fig_cal.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1], mode="lines",
            line=dict(dash="dash", color="#aaa"), name="Perfect calibration"
        ))
        fig_cal.add_trace(go.Scatter(
            x=mean_pred_raw, y=frac_pos, mode="lines+markers",
            marker=dict(size=8), line=dict(color="#F4A261"), name="XGBoost (uncalibrated)"
        ))
        fig_cal.add_trace(go.Scatter(
            x=mean_pred_cal, y=frac_pos, mode="lines+markers",
            marker=dict(size=8), line=dict(color="#6C63FF"), name="XGBoost (isotonic cal.)"
        ))
        fig_cal.update_layout(
            xaxis=dict(title="Mean Predicted Probability", range=[0, 1]),
            yaxis=dict(title="Fraction of Positives", range=[0, 1]),
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font_color="#FAFAFA",
            legend=dict(bgcolor="rgba(0,0,0,0)", x=0, y=1),
            margin=dict(t=10, b=10),
            height=280,
        )
        st.plotly_chart(fig_cal, use_container_width=True)

        st.markdown("#### Action Optimizer — Approval Lift")
        actions_lift = pd.DataFrame({
            "Strategy": ["Random action", "Always Direct", "Optimizer (XGBoost)"],
            "Mean P(approval)": [0.754, 0.810, 0.867],
        })
        fig_lift = go.Figure(
            go.Bar(
                x=actions_lift["Strategy"],
                y=actions_lift["Mean P(approval)"],
                marker_color=["#aaa", "#48CAE4", "#6C63FF"],
                text=[f"{v:.3f}" for v in actions_lift["Mean P(approval)"]],
                textposition="outside",
            )
        )
        fig_lift.update_layout(
            yaxis=dict(range=[0.7, 0.92], title="Mean P(approval)"),
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font_color="#FAFAFA",
            margin=dict(t=10, b=10),
            height=220,
        )
        st.plotly_chart(fig_lift, use_container_width=True)

    st.divider()
    st.markdown("#### NLP Feature Contribution")
    st.caption("How much NLP features contribute to the model's total feature importance gain")
    nlp_gain = sum(g for _, g, nlp in feats if nlp)
    struct_gain = sum(g for _, g, nlp in feats if not nlp)
    total = nlp_gain + struct_gain

    c1, c2, c3 = st.columns(3)
    c1.metric("NLP feature gain share", f"{nlp_gain/total*100:.1f}%")
    c2.metric("Structured feature gain share", f"{struct_gain/total*100:.1f}%")
    c3.metric("NLP features in top-10", "5 / 10")

    fig_pie = go.Figure(
        go.Pie(
            labels=["NLP Features", "Structured Features"],
            values=[nlp_gain, struct_gain],
            marker_colors=["#6C63FF", "#48CAE4"],
            hole=0.5,
        )
    )
    fig_pie.update_layout(
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font_color="#FAFAFA",
        margin=dict(t=10, b=10),
        height=240,
        showlegend=True,
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    st.plotly_chart(fig_pie, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — DRIFT MONITOR
# ══════════════════════════════════════════════════════════════════════════════

elif page == "📡 Drift Monitor":
    import plotly.graph_objects as go
    import plotly.express as px

    st.title("📡 Feature Drift Monitor")
    st.markdown(
        "Population Stability Index (PSI) and Jensen–Shannon Divergence (JSD) "
        "for each feature column. NLP embedding features are highlighted separately."
    )

    rng = np.random.default_rng(7)

    structured_features = [
        "log_amount", "prior_approval_rate", "retry_velocity",
        "merch_approval_rate_7d", "issuer_approval_rate_7d",
        "network_approval_rate_30d", "merch_amount_entropy",
        "hour_sin", "hour_cos", "dow_sin", "dow_cos",
    ]
    nlp_sim_features = ["max_fraud_sim", "mean_fraud_sim", "top_0_fraud_sim"]
    nlp_emb_sample = [f"emb_{i}" for i in range(8)]

    all_features = structured_features + nlp_sim_features + nlp_emb_sample
    psi_vals = (
        rng.uniform(0.01, 0.08, len(structured_features)).tolist()
        + rng.uniform(0.03, 0.18, len(nlp_sim_features)).tolist()
        + rng.uniform(0.01, 0.06, len(nlp_emb_sample)).tolist()
    )
    jsd_vals = (
        rng.uniform(0.005, 0.04, len(structured_features)).tolist()
        + rng.uniform(0.01, 0.09, len(nlp_sim_features)).tolist()
        + rng.uniform(0.005, 0.03, len(nlp_emb_sample)).tolist()
    )
    is_nlp = (
        [False] * len(structured_features)
        + [True] * len(nlp_sim_features)
        + [True] * len(nlp_emb_sample)
    )

    drift_df = pd.DataFrame({
        "Feature": all_features,
        "PSI": psi_vals,
        "JSD": jsd_vals,
        "NLP": is_nlp,
        "PSI Status": ["alert" if p >= 0.20 else "warning" if p >= 0.10 else "stable" for p in psi_vals],
        "JSD Status": ["alert" if j >= 0.10 else "warning" if j >= 0.05 else "stable" for j in jsd_vals],
    })

    # Summary metrics
    alerts = drift_df[(drift_df["PSI Status"] == "alert") | (drift_df["JSD Status"] == "alert")]
    warnings = drift_df[(drift_df["PSI Status"] == "warning") | (drift_df["JSD Status"] == "warning")]

    mc1, mc2, mc3, mc4 = st.columns(4)
    mc1.metric("Features Monitored", len(drift_df))
    mc2.metric("🟢 Stable", len(drift_df) - len(warnings) - len(alerts))
    mc3.metric("🟡 Warning", len(warnings), delta=None)
    mc4.metric("🔴 Alert", len(alerts), delta=None)

    st.divider()
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### PSI by Feature")
        color_map = {"stable": "#80B918", "warning": "#F4A261", "alert": "#E63946"}
        fig_psi = go.Figure(
            go.Bar(
                x=drift_df["PSI"],
                y=drift_df["Feature"],
                orientation="h",
                marker_color=[color_map[s] for s in drift_df["PSI Status"]],
                text=[f"{v:.3f}" for v in drift_df["PSI"]],
                textposition="outside",
            )
        )
        fig_psi.add_vline(x=0.10, line_dash="dash", line_color="#F4A261", annotation_text="Warning")
        fig_psi.add_vline(x=0.20, line_dash="dash", line_color="#E63946", annotation_text="Alert")
        fig_psi.update_layout(
            yaxis=dict(autorange="reversed"),
            xaxis=dict(title="PSI", range=[0, 0.35]),
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font_color="#FAFAFA",
            margin=dict(t=10, b=10, l=10),
            height=500,
        )
        st.plotly_chart(fig_psi, use_container_width=True)

    with col2:
        st.markdown("#### JSD by Feature")
        color_map_jsd = {
            "stable": "#80B918", "warning": "#F4A261", "alert": "#E63946"
        }
        fig_jsd = go.Figure(
            go.Bar(
                x=drift_df["JSD"],
                y=drift_df["Feature"],
                orientation="h",
                marker_color=[color_map_jsd[s] for s in drift_df["JSD Status"]],
                text=[f"{v:.4f}" for v in drift_df["JSD"]],
                textposition="outside",
            )
        )
        fig_jsd.add_vline(x=0.05, line_dash="dash", line_color="#F4A261", annotation_text="Warning")
        fig_jsd.add_vline(x=0.10, line_dash="dash", line_color="#E63946", annotation_text="Alert")
        fig_jsd.update_layout(
            yaxis=dict(autorange="reversed"),
            xaxis=dict(title="JSD", range=[0, 0.15]),
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font_color="#FAFAFA",
            margin=dict(t=10, b=10, l=10),
            height=500,
        )
        st.plotly_chart(fig_jsd, use_container_width=True)

    st.divider()
    st.markdown("#### NLP vs Structured Feature Drift Comparison")
    nlp_rows = drift_df[drift_df["NLP"]]
    struct_rows = drift_df[~drift_df["NLP"]]

    fig_box = go.Figure()
    fig_box.add_trace(go.Box(
        y=struct_rows["PSI"], name="Structured (PSI)",
        marker_color="#48CAE4", boxmean=True,
    ))
    fig_box.add_trace(go.Box(
        y=nlp_rows["PSI"], name="NLP (PSI)",
        marker_color="#6C63FF", boxmean=True,
    ))
    fig_box.add_trace(go.Box(
        y=struct_rows["JSD"], name="Structured (JSD)",
        marker_color="#80B918", boxmean=True,
    ))
    fig_box.add_trace(go.Box(
        y=nlp_rows["JSD"], name="NLP (JSD)",
        marker_color="#F4A261", boxmean=True,
    ))
    fig_box.update_layout(
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font_color="#FAFAFA",
        legend=dict(bgcolor="rgba(0,0,0,0)"),
        margin=dict(t=10, b=10),
        height=320,
    )
    st.plotly_chart(fig_box, use_container_width=True)

    with st.expander("📋 Full Drift Table"):
        styled = drift_df.copy()
        styled["PSI"] = styled["PSI"].round(4)
        styled["JSD"] = styled["JSD"].round(5)
        styled["Type"] = styled["NLP"].map({True: "🧠 NLP", False: "📐 Structured"})
        st.dataframe(
            styled[["Feature", "Type", "PSI", "PSI Status", "JSD", "JSD Status"]],
            use_container_width=True,
            height=400,
        )

    st.markdown("")
    st.info(
        "**Thresholds** — PSI: stable < 0.10 · warning 0.10–0.20 · alert ≥ 0.20  |  "
        "JSD: stable < 0.05 · warning 0.05–0.10 · alert ≥ 0.10  |  "
        "JSD is symmetric and bounded [0,1]; preferred over KL divergence for monitoring."
    )
