from pathlib import Path
from datetime import datetime
import math
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix, accuracy_score

ROOT = Path(__file__).resolve().parent
FEED_PATH = ROOT / "data" / "live_feed.csv"
MODEL_PATH = ROOT / "models" / "isolation_forest_paysim.pkl"
CONFIG_PATH = ROOT / "models" / "paysim_config.pkl"

st.set_page_config(page_title="FraudGuard AI", page_icon="🛡️", layout="wide")

st.markdown("""
<style>
:root { --fg-accent: #38bdf8; --fg-purple: #a78bfa; --fg-bg: #0b1220; }
.stApp { background: radial-gradient(ellipse at top left, rgba(30,64,175,.18), transparent 38%), #0b1220; }
.block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1500px; }
h1 { color: #eaf2ff !important; letter-spacing: .4px; }
h2, h3 { color: #dbeafe !important; }
[data-testid="stMetric"] {
  background: linear-gradient(135deg, rgba(30,41,59,.96), rgba(15,23,42,.96));
  border: 1px solid rgba(125,211,252,.20); padding: 16px 18px; border-radius: 14px;
  box-shadow: 0 8px 24px rgba(0,0,0,.16);
}
[data-testid="stMetricLabel"] { color: #a5b4fc !important; }
[data-testid="stMetricValue"] { color: #f8fafc !important; }
.stButton > button, .stFormSubmitButton > button, .stDownloadButton > button {
  border-radius: 10px; border: 1px solid rgba(56,189,248,.45);
  background: linear-gradient(90deg, #2563eb, #7c3aed); color: white; font-weight: 650;
}
.stButton > button:hover, .stFormSubmitButton > button:hover, .stDownloadButton > button:hover {
  border-color: #7dd3fc; color: white; filter: brightness(1.12);
}
div[data-testid="stExpander"] { border: 1px solid rgba(148,163,184,.22); border-radius: 12px; }
div[data-testid="stAlert"] { border-radius: 12px; }
hr { border-color: rgba(148,163,184,.2); }

.fg-hero {display:flex;justify-content:space-between;align-items:center;gap:18px;padding:22px 26px;margin:4px 0 22px;border:1px solid rgba(96,165,250,.24);border-radius:18px;background:linear-gradient(115deg,rgba(30,64,175,.30),rgba(88,28,135,.22),rgba(15,23,42,.86));box-shadow:0 14px 38px rgba(0,0,0,.22);}
.fg-brand{display:flex;align-items:center;gap:16px}.fg-shield{font-size:42px}
.fg-title{color:#f8fafc;font-size:clamp(25px,3vw,38px);font-weight:850;letter-spacing:1.2px}
.fg-title span{color:#7dd3fc}.fg-subtitle{color:#cbd5e1;font-size:11px;letter-spacing:1.7px;margin-top:4px}
.fg-chip{color:#bfdbfe;border:1px solid rgba(125,211,252,.35);border-radius:999px;padding:8px 13px;font-size:11px;font-weight:700;letter-spacing:.7px;background:rgba(30,64,175,.18)}
.stTabs [data-baseweb="tab-list"]{gap:8px;background:rgba(15,23,42,.72);padding:8px;border:1px solid rgba(148,163,184,.18);border-radius:14px}
.stTabs [data-baseweb="tab"]{height:48px;border-radius:10px;color:#cbd5e1;padding:0 17px}
.stTabs [aria-selected="true"]{background:linear-gradient(90deg,#1d4ed8,#6d28d9)!important;color:white!important}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#111c34,#0b1220);border-right:1px solid rgba(125,211,252,.18)}
@media(max-width:800px){.fg-hero{flex-direction:column;align-items:flex-start}.fg-chip{align-self:flex-start}}

</style>
""", unsafe_allow_html=True)
st.markdown("""
<div class="fg-hero">
 <div class="fg-brand"><span class="fg-shield">🛡️</span><div>
  <div class="fg-title">FRAUDGUARD <span>AI</span></div>
  <div class="fg-subtitle">REAL-TIME INTELLIGENT FRAUD DETECTION &amp; BEHAVIOURAL ANALYSIS</div>
 </div></div>
 <div class="fg-chip">PAYSIM · INTELLIGENT MONITORING</div>
</div>
""", unsafe_allow_html=True)
st.caption("Monitor transaction activity, investigate anomalies and explore account behaviour from one workspace.")

@st.cache_resource
def load_model_and_threshold():
    model = joblib.load(MODEL_PATH)
    config = joblib.load(CONFIG_PATH)
    return model, float(config["threshold"])


def load_feed():
    if not FEED_PATH.exists():
        return pd.DataFrame()
    try:
        df = pd.read_csv(FEED_PATH)
        required = {"transaction_id", "timestamp", "name_orig", "name_dest", "amount", "type",
                    "dest_prior_txn_count", "dest_prior_amt_sum", "risk_score", "is_flagged", "actual_class"}
        if not required.issubset(df.columns) or df.empty:
            return pd.DataFrame()
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        for col in ["amount", "dest_prior_txn_count", "dest_prior_amt_sum", "risk_score", "actual_class"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df["is_flagged"] = df["is_flagged"].astype(str).str.strip().str.lower().isin(["true", "1", "yes"])
        df["actual_class"] = df["actual_class"].fillna(0).astype(int)
        return df.dropna(subset=["timestamp", "amount", "risk_score"])
    except (pd.errors.EmptyDataError, PermissionError, OSError, ValueError):
        return pd.DataFrame()


def assess_behaviour(amount, hour, dest_prior_count, dest_prior_sum, usual_amount, exact_drain=False):
    """Transparent behavioural context rules, separate from the trained model."""
    indicators = []
    score = 0

    if exact_drain:
        score += 40
        indicators.append(("Exact account-drain pattern", "High",
                           "Previous sender balance equals the transaction amount and the new balance is zero."))
    if usual_amount > 0 and amount / usual_amount >= 5:
        score += 20
        indicators.append(("Amount far above usual activity", "Medium",
                           f"{amount / usual_amount:.1f}x the stated usual amount."))
    if hour <= 5 or hour >= 23:
        score += 10
        indicators.append(("Unusual transaction hour", "Low",
                           f"Transaction occurred at {hour:02d}:00."))
    if dest_prior_count >= 5:
        score += 15
        indicators.append(("Frequent receiver activity", "Medium",
                           f"Receiver has {dest_prior_count} prior transactions."))
    if dest_prior_sum >= 30000:
        score += 15
        indicators.append(("High receiver cumulative amount", "Medium",
                           f"Receiver's prior cumulative amount is Rs. {dest_prior_sum:,.2f}."))

    score = min(score, 100)
    level = "HIGH" if score >= 60 else "MODERATE" if score >= 30 else "LOW"
    return {"score": score, "level": level, "indicators": indicators}


def score_manual_transaction(amount, txn_type, sender_old, sender_new, sender, receiver,
                             hour, dest_prior_count, dest_prior_sum, usual_amount):
    """Score using the exact same single feature used by the trained PaySim model."""
    model, threshold = load_model_and_threshold()
    exact_drain = int(sender_old == amount and sender_new == 0.0)
    score = float(-model.decision_function(np.array([[exact_drain]], dtype=float))[0])
    flagged = bool(score >= threshold)

    reasons = []
    if exact_drain:
        reasons.append("Sender balance was exactly drained by this transaction (old balance equals amount and new balance is zero). This is the feature used by the trained PaySim Isolation Forest.")
    else:
        reasons.append("The sender balance does not match the exact-drain pattern used by this model.")
    if usual_amount > 0 and amount / usual_amount >= 5:
        reasons.append(f"Amount is {amount / usual_amount:.1f}× the account's stated usual transaction amount (context only; not a model input).")
    if dest_prior_count >= 5:
        reasons.append(f"Receiver has {dest_prior_count} prior transactions (velocity context only; not a model input).")
    if dest_prior_sum >= 30000:
        reasons.append("Receiver's prior cumulative amount is high (context only; not a model input).")
    if hour <= 5 or hour >= 23:
        reasons.append("Transaction hour is outside the usual daytime range (context only; not a model input).")
    behaviour = assess_behaviour(amount, hour, dest_prior_count, dest_prior_sum, usual_amount, bool(exact_drain))
    return {
        "behaviour_score": behaviour["score"],
        "behaviour_level": behaviour["level"],
        "behaviour_indicators": behaviour["indicators"],
        "id": f"MAN-{datetime.now().strftime('%H%M%S')}-{len(st.session_state.manual_history)+1:03d}",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "sender": sender or "Not provided", "receiver": receiver or "Not provided",
        "amount": float(amount), "type": txn_type, "hour": int(hour),
        "sender_old_balance": float(sender_old), "sender_new_balance": float(sender_new),
        "dest_prior_txn_count": int(dest_prior_count), "dest_prior_amt_sum": float(dest_prior_sum),
        "usual_amount": float(usual_amount), "exact_drain": exact_drain,
        "risk_score": score, "threshold": threshold, "flagged": flagged,
        "classification": "HIGH ANOMALY — REVIEW" if flagged else "LOW ANOMALY",
        "reasons": reasons,
    }




def render_account_network(df):
    """Draw sender/receiver links for the highest-anomaly transactions."""
    required = {"name_orig", "name_dest"}
    if df.empty or not required.issubset(df.columns):
        st.info("Account relationship data is not available yet.")
        return

    subset = df.copy()
    if "risk_score" in subset.columns:
        subset = subset.sort_values("risk_score", ascending=False).head(50)
    else:
        subset = subset.head(50)

    edges = []
    nodes = set()
    for row in subset.itertuples(index=False):
        sender = str(getattr(row, "name_orig", ""))
        receiver = str(getattr(row, "name_dest", ""))
        if sender in ("", "nan") or receiver in ("", "nan") or sender == receiver:
            continue
        nodes.update((sender, receiver))
        edges.append((sender, receiver))

    nodes = list(nodes)[:45]
    if len(nodes) < 2 or not edges:
        st.info("Not enough sender–receiver relationships to draw the network.")
        return

    positions = {
        node: (math.cos(2 * math.pi * i / len(nodes)),
               math.sin(2 * math.pi * i / len(nodes)))
        for i, node in enumerate(nodes)
    }
    edge_x, edge_y = [], []
    degree = {node: 0 for node in nodes}
    for sender, receiver in edges:
        if sender not in positions or receiver not in positions:
            continue
        edge_x.extend([positions[sender][0], positions[receiver][0], None])
        edge_y.extend([positions[sender][1], positions[receiver][1], None])
        degree[sender] += 1
        degree[receiver] += 1

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=edge_x, y=edge_y, mode="lines",
        line=dict(width=1, color="rgba(125,211,252,0.35)"),
        hoverinfo="skip", name="Transaction links"
    ))
    fig.add_trace(go.Scatter(
        x=[positions[n][0] for n in nodes],
        y=[positions[n][1] for n in nodes],
        mode="markers+text",
        text=[n[:12] for n in nodes],
        textposition="top center",
        marker=dict(
            size=[12 + min(degree[n], 7) * 2 for n in nodes],
            color=[degree[n] for n in nodes],
            colorscale="Plasma",
            showscale=True,
            colorbar=dict(title="Connections"),
            line=dict(width=1, color="#CBD5E1")
        ),
        customdata=[[n, degree[n]] for n in nodes],
        hovertemplate="Account: %{customdata[0]}<br>Connections: %{customdata[1]}<extra></extra>",
        name="Accounts"
    ))
    fig.update_layout(
        height=520, showlegend=False,
        margin=dict(l=10, r=10, t=25, b=10),
        xaxis=dict(visible=False), yaxis=dict(visible=False),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#E2E8F0")
    )
    st.plotly_chart(fig, width="stretch")
    st.caption("Links represent transactions in the selected feed. A connection does not establish fraud.")


if "manual_history" not in st.session_state:
    st.session_state.manual_history = []

st.sidebar.markdown("## 🛡️ FRAUDGUARD AI")
st.sidebar.caption("Investigation workspace")
st.sidebar.markdown("---")
st.sidebar.markdown("**Dashboard sections**")
st.sidebar.markdown("Choose a workspace using the navigation tabs.")
st.sidebar.markdown("---")
st.sidebar.caption("PaySim · Local demonstration")

manual_tab, risk_tab, live_tab, behaviour_tab, history_tab = st.tabs([
    "🧾  Manual Entry",
    "🎯  AI Risk Assessment",
    "📡  Live Monitoring",
    "🧠  Behaviour Intelligence",
    "📁  Investigation History"
])

with manual_tab:
    # ---------------------- Manual transaction analysis ----------------------
    st.header("Manually analyse a transaction")
    st.write("Enter transaction details below. The system scores it with the same trained PaySim model used by the live simulator.")

    scenarios = {
        "Normal activity": {"amount": 1200.0, "type": "PAYMENT", "old": 5000.0, "new": 3800.0, "hour": 14, "count": 1, "sum": 1800.0, "usual": 1200.0},
        "Unusual high-value transfer": {"amount": 25000.0, "type": "TRANSFER", "old": 50000.0, "new": 25000.0, "hour": 14, "count": 1, "sum": 25000.0, "usual": 1200.0},
        "Rapid multiple transfers": {"amount": 4500.0, "type": "TRANSFER", "old": 10000.0, "new": 5500.0, "hour": 2, "count": 8, "sum": 42000.0, "usual": 1200.0},
        "Combined suspicious pattern": {"amount": 30000.0, "type": "CASH_OUT", "old": 30000.0, "new": 0.0, "hour": 2, "count": 9, "sum": 95000.0, "usual": 1200.0},
    }
    scenario_name = st.selectbox("Load an example scenario (optional)", ["Custom transaction"] + list(scenarios.keys()))
    preset = scenarios.get(scenario_name, {})

    with st.form("manual_transaction_form"):
        c1, c2, c3 = st.columns(3)
        amount = c1.number_input("Transaction amount (₹)", min_value=0.01, value=float(preset.get("amount", 1200.0)), step=500.0)
        txn_type = c2.selectbox("Transaction type", ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"], index=["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"].index(preset.get("type", "PAYMENT")))
        hour = c3.slider("Transaction hour (0–23)", 0, 23, int(preset.get("hour", 14)))

        st.markdown("**Sender account balance details**")
        c4, c5, c6 = st.columns(3)
        sender = c4.text_input("Sender account ID", placeholder="e.g. C123456789")
        sender_old = c5.number_input("Sender balance before transaction (₹)", min_value=0.0, value=float(preset.get("old", 5000.0)), step=500.0)
        sender_new = c6.number_input("Sender balance after transaction (₹)", min_value=0.0, value=float(preset.get("new", 3800.0)), step=500.0)

        st.markdown("**Receiver and behavioural context (for display only)**")
        c7, c8, c9 = st.columns(3)
        receiver = c7.text_input("Receiver account ID", placeholder="e.g. C987654321")
        dest_count = c8.number_input("Receiver's prior transaction count", min_value=0, max_value=1000000, value=int(preset.get("count", 1)), step=1)
        dest_sum = c9.number_input("Receiver's prior cumulative amount (₹)", min_value=0.0, value=float(preset.get("sum", 1800.0)), step=1000.0)
        usual = st.number_input("Account's usual transaction amount (₹) — context only", min_value=0.01, value=float(preset.get("usual", 1200.0)), step=100.0)
        analyse = st.form_submit_button("🔍 Analyse transaction", width="stretch")

    if analyse:
        try:
            result = score_manual_transaction(amount, txn_type, sender_old, sender_new, sender, receiver,
                                              hour, dest_count, dest_sum, usual)
            st.session_state.manual_history.insert(0, result)
            st.session_state.last_manual_result = result
        except Exception as exc:
            st.error(f"Could not score this transaction. Check that the trained model files exist in the models folder. Details: {exc}")



with risk_tab:
    st.header("🎯 AI Risk Assessment")
    st.caption("Review the latest manually analysed transaction, its Isolation Forest result and behavioural indicators.")
    if "last_manual_result" in st.session_state:
        r = st.session_state.last_manual_result
        st.subheader("AI risk assessment — latest manual transaction")
        a, b, c, d = st.columns(4)
        a.metric("Isolation Forest anomaly score", f"{r['risk_score']:.6f}")
        b.metric("Model threshold", f"{r['threshold']:.6f}")
        c.metric("Model feature: exact_drain", "YES" if r["exact_drain"] else "NO")
        d.metric("Model decision", "FLAGGED" if r["flagged"] else "NOT FLAGGED")
        if r["flagged"]:
            st.error(f"🚨 HIGH ANOMALY — REVIEW | {r['id']}")
        else:
            st.success(f"✅ LOW ANOMALY | {r['id']}")
        st.markdown("**Why did the system reach this result?**")
        for reason in r["reasons"]:
            st.write("• " + reason)
        st.caption("A flagged result means the transaction crossed the model's anomaly threshold. It is not a confirmed fraud verdict.")
        st.markdown("#### 🧠 Behavioural risk analysis")
        st.caption("This is a separate, transparent rule-based context assessment. It does not alter the Isolation Forest result.")
        bm1, bm2 = st.columns(2)
        bm1.metric("Behavioural risk index", f"{r['behaviour_score']}/100")
        bm2.metric("Behavioural indicator level", r["behaviour_level"])
        if r["behaviour_indicators"]:
            for label, severity, detail in r["behaviour_indicators"]:
                st.markdown(f"- **{label}** · `{severity}` — {detail}")
        else:
            st.success("No configured behavioural warning indicators were triggered.")

    else:
        st.info("No manual transaction has been analysed yet. Go to Manual Entry, submit a transaction, then return here to view its assessment.")


with live_tab:
    st.divider()

    # ----------------------------- Live monitoring ----------------------------
    st.header("📡 Live PaySim transaction monitoring")
    st.caption("This panel reads data/live_feed.csv written by stream_simulator_paysim.py. It re-reads the file so a simulator restart/reset is handled.")

    @st.fragment(run_every="1s")
    def live_dashboard():
        df = load_feed()
        if df.empty:
            st.warning("No live transactions found yet. Start the simulator in another terminal.")
            st.code("python backend\\stream_simulator_paysim.py --interval 0.5 --limit 600")
            return
        try:
            _, backend_threshold = load_model_and_threshold()
        except Exception:
            backend_threshold = float(df["risk_score"].quantile(0.95))
        low = min(float(df["risk_score"].min()), backend_threshold)
        high = max(float(df["risk_score"].max()), backend_threshold)
        if low == high:
            low -= 0.000001
            high += 0.000001
        step = max((high - low) / 1000, 0.000001)
        display_threshold = st.slider("Dashboard display threshold (does not change the backend model)", low, high, backend_threshold, step, format="%.6f", key="live_threshold")
        dashboard_flagged = df["risk_score"] >= display_threshold
        backend_flagged = df["is_flagged"]

        total = len(df)
        flagged_count = int(dashboard_flagged.sum())
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Transactions received", f"{total:,}")
        c2.metric("Dashboard alerts", f"{flagged_count:,}")
        c3.metric("Backend flagged", f"{int(backend_flagged.sum()):,}")
        c4.metric("Average anomaly score", f"{df['risk_score'].mean():.6f}")

        left, right = st.columns(2)
        with left:
            st.subheader("Transaction activity")
            activity = df.set_index("timestamp").resample("30s").size().reset_index(name="transactions")
            st.plotly_chart(px.bar(activity, x="timestamp", y="transactions", title="Transactions per 30-second interval"), width="stretch")
        with right:
            st.subheader("Risk score distribution")
            plot_df = df.copy()
            plot_df["Dashboard status"] = dashboard_flagged.map({True: "Flagged", False: "Below threshold"})
            fig = px.histogram(plot_df, x="risk_score", color="Dashboard status", nbins=30, title="Isolation Forest anomaly scores")
            fig.add_vline(x=display_threshold, line_dash="dash", annotation_text="Selected threshold")
            st.plotly_chart(fig, width="stretch")

        st.subheader("Live transaction monitor")
        view = df.copy()
        view["Dashboard status"] = dashboard_flagged.map({True: "FLAGGED", False: "NORMAL"})
        st.dataframe(view.sort_values("transaction_id", ascending=False).head(25)[
            ["transaction_id", "timestamp", "name_orig", "name_dest", "amount", "type", "risk_score", "is_flagged", "Dashboard status"]],
            width="stretch", hide_index=True)

        st.subheader("High-risk alerts")
        alerts = df.loc[dashboard_flagged].sort_values("risk_score", ascending=False).head(20)
        if alerts.empty:
            st.success("No transactions exceed the selected dashboard threshold.")
        else:
            st.dataframe(alerts[["transaction_id", "timestamp", "name_orig", "name_dest", "amount", "type", "risk_score"]], width="stretch", hide_index=True)

        st.subheader("Receiver account activity / velocity context")
        velocity = df.sort_values("dest_prior_txn_count", ascending=False).head(15)
        st.dataframe(velocity[["name_dest", "dest_prior_txn_count", "dest_prior_amt_sum", "transaction_id", "amount"]], width="stretch", hide_index=True)
        st.caption("Receiver prior-transaction count and cumulative amount are contextual analytics, not inputs to the trained Isolation Forest.")

        st.subheader("Model evaluation — ground-truth labels")
        st.caption("actual_class is used only for retrospective evaluation, never as a live prediction.")
        y_true, y_pred = df["actual_class"].astype(int), backend_flagged.astype(int)
        if y_true.nunique() > 1:
            e1, e2, e3, e4 = st.columns(4)
            e1.metric("Accuracy", f"{accuracy_score(y_true, y_pred):.3f}")
            e2.metric("Precision", f"{precision_score(y_true, y_pred, zero_division=0):.3f}")
            e3.metric("Recall", f"{recall_score(y_true, y_pred, zero_division=0):.3f}")
            e4.metric("F1 score", f"{f1_score(y_true, y_pred, zero_division=0):.3f}")
            cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
            st.dataframe(pd.DataFrame(cm, index=["Actual normal", "Actual fraud"], columns=["Predicted normal", "Predicted flagged"]), width="stretch")
        else:
            st.info("Evaluation metrics will appear when both ground-truth classes are present in the stream.")

        st.download_button("⬇ Download live transaction CSV", df.to_csv(index=False).encode("utf-8"), "fraudguard_live_transactions.csv", "text/csv", key="download_live_csv")
        if total >= 600:
            st.success("The 600-transaction demo stream has completed. Restart the simulator to replay it.")

    live_dashboard()


with behaviour_tab:
    # ------------------- Behavioural analysis and account network --------------
    st.divider()
    st.header("🧠 Behavioural intelligence & account network")
    st.caption("Investigative context from transaction amount and receiver activity. These indicators are separate from the trained Isolation Forest score.")

    behaviour_feed = load_feed()
    if not behaviour_feed.empty:
        amount_cutoff = float(behaviour_feed["amount"].quantile(0.95))
        count_cutoff = float(behaviour_feed["dest_prior_txn_count"].quantile(0.95))
        sum_cutoff = float(behaviour_feed["dest_prior_amt_sum"].quantile(0.95))
        behaviour_feed = behaviour_feed.copy()
        behaviour_feed["High amount"] = behaviour_feed["amount"] >= amount_cutoff
        behaviour_feed["High receiver frequency"] = behaviour_feed["dest_prior_txn_count"] >= count_cutoff
        behaviour_feed["High receiver cumulative amount"] = behaviour_feed["dest_prior_amt_sum"] >= sum_cutoff
        context_cols = ["High amount", "High receiver frequency", "High receiver cumulative amount"]
        behaviour_feed["Context indicators"] = behaviour_feed[context_cols].sum(axis=1)
        behaviour_feed["Behavioural explanation"] = np.select(
            [behaviour_feed["Context indicators"] >= 2, behaviour_feed["Context indicators"] == 1],
            ["Multiple behavioural indicators", "One behavioural indicator"],
            default="No configured behavioural indicators")

        st.subheader("📊 Behavioural pattern overview")
        st.caption("Cutoffs use the 95th percentile of the currently loaded demo stream. They are relative indicators, not universal fraud rules.")
        q1, q2, q3 = st.columns(3)
        q1.metric("High amount reference", f"₹{amount_cutoff:,.0f}")
        q2.metric("High receiver frequency", f"{count_cutoff:,.0f}")
        q3.metric("High receiver cumulative amount", f"₹{sum_cutoff:,.0f}")
        counts = behaviour_feed["Behavioural explanation"].value_counts().rename_axis("Pattern").reset_index(name="Transactions")
        st.plotly_chart(px.bar(counts, x="Pattern", y="Transactions", color="Pattern",
                               color_discrete_sequence=["#38bdf8", "#a78bfa", "#f59e0b"],
                               title="Transactions grouped by behavioural context"), width="stretch")

        st.subheader("🔎 Explainable transaction indicators")
        st.write("Each row explains which observable context indicators were triggered. Model alerts remain based on the backend Isolation Forest flag.")
        explain_df = behaviour_feed[behaviour_feed["Context indicators"] > 0].sort_values(
            ["Context indicators", "risk_score"], ascending=False)
        if explain_df.empty:
            st.info("No transactions crossed the current behavioural context cutoffs.")
        else:
            st.dataframe(explain_df[["transaction_id", "name_orig", "name_dest", "amount", "type",
                                     "dest_prior_txn_count", "dest_prior_amt_sum", "risk_score",
                                     "is_flagged", "Behavioural explanation"]].head(30),
                         width="stretch", hide_index=True)

        st.subheader("🕸️ Suspicious account relationship map")
        st.caption("The graph prioritises the highest anomaly-score transactions from the feed.")
        render_account_network(behaviour_feed)
    else:
        st.info("Start the PaySim simulator to populate behavioural analysis and the account relationship map.")


with history_tab:
    # -------------------------- Manual investigation log ----------------------
    st.header("📁 Manual transaction investigation history")
    if st.session_state.manual_history:
        history_rows = []
        for item in st.session_state.manual_history:
            history_rows.append({"ID": item["id"], "Time": item["timestamp"], "Sender": item["sender"],
                                 "Receiver": item["receiver"], "Amount (₹)": item["amount"], "Type": item["type"],
                                 "Exact drain": item["exact_drain"], "Anomaly score": item["risk_score"],
                                 "Threshold": item["threshold"], "Behaviour index": item.get("behaviour_score", 0),
                                 "Behaviour level": item.get("behaviour_level", "LOW"),
                                 "Decision": item["classification"]})
        history_df = pd.DataFrame(history_rows)
        st.dataframe(history_df, width="stretch", hide_index=True)
        c1, c2 = st.columns(2)
        with c1:
            st.download_button("⬇ Download manual analysis history", pd.DataFrame(st.session_state.manual_history).drop(columns=["reasons"], errors="ignore").to_csv(index=False).encode("utf-8"), "fraudguard_manual_history.csv", "text/csv")
        with c2:
            if st.button("↻ Reset manual demo history"):
                st.session_state.manual_history = []
                st.session_state.pop("last_manual_result", None)
                st.rerun()
    else:
        st.caption("No manually entered transactions have been analysed yet. Submit the form above to begin an investigation history.")
