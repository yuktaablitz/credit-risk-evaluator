import matplotlib.pyplot as plt
import numpy as np
import shap
import streamlit as st

from model_store import FEATURES, load_or_train

st.set_page_config(page_title="Credit Risk Evaluator", page_icon="💳", layout="wide")

READABLE = {
    "LIMIT_BAL": "Credit limit", "SEX": "Sex", "EDUCATION": "Education", "MARRIAGE": "Marital status", "AGE": "Age",
    "PAY_0": "Repayment status, last month", "PAY_2": "Repayment status, 2 months ago",
    "PAY_3": "Repayment status, 3 months ago", "PAY_4": "Repayment status, 4 months ago",
    "PAY_5": "Repayment status, 5 months ago", "PAY_6": "Repayment status, 6 months ago",
    **{f"BILL_AMT{i}": f"Bill amount, {i} month{'s' if i > 1 else ''} ago" for i in range(1, 7)},
    **{f"PAY_AMT{i}": f"Amount paid, {i} month{'s' if i > 1 else ''} ago" for i in range(1, 7)},
}
PAY_LABELS = {-2: "No consumption", -1: "Paid in full", 0: "Revolving credit, on time",
              **{k: f"{k} month{'s' if k > 1 else ''} late" for k in range(1, 9)}}

# Three ready-made customers so a visitor can see the model work in one click.
SAMPLES = {
    "Reliable payer": dict(LIMIT_BAL=300000, SEX=2, EDUCATION=1, MARRIAGE=1, AGE=38,
                           PAY=[-1, -1, -1, -1, -1, -1], BILL=[12000, 11500, 13000, 9000, 10000, 9500],
                           PAY_AMT=[12000, 11500, 13000, 9000, 10000, 9500]),
    "Slipping recently": dict(LIMIT_BAL=80000, SEX=1, EDUCATION=2, MARRIAGE=2, AGE=29,
                              PAY=[2, 1, 0, 0, 0, 0], BILL=[78000, 76000, 70000, 64000, 60000, 55000],
                              PAY_AMT=[0, 1500, 2500, 3000, 2500, 2400]),
    "Maxed out and behind": dict(LIMIT_BAL=20000, SEX=1, EDUCATION=3, MARRIAGE=2, AGE=24,
                                 PAY=[3, 2, 2, 2, 2, 2], BILL=[21500, 20800, 20100, 19500, 19000, 18200],
                                 PAY_AMT=[0, 0, 0, 500, 0, 0]),
}


@st.cache_resource(show_spinner="Training the model on 30,000 customers (first visit only, about 30 seconds)...")
def get_bundle():
    return load_or_train()


def apply_sample(name: str):
    s = SAMPLES[name]
    for k in ("LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE"):
        st.session_state[k] = s[k]
    for i in range(6):
        st.session_state[f"PAY_{i}"] = s["PAY"][i]
        st.session_state[f"BILL_{i}"] = s["BILL"][i]
        st.session_state[f"PAYAMT_{i}"] = s["PAY_AMT"][i]


if "LIMIT_BAL" not in st.session_state:
    apply_sample("Slipping recently")

st.title("💳 Credit Risk Evaluator")
st.write(
    "Predicts whether a credit-card customer will **default next month**, and shows which details drove that score. "
    "An XGBoost model trained on the UCI *Default of Credit Card Clients* data (30,000 customers, 23 features), "
    "explained with SHAP."
)

bundle = get_bundle()
if bundle["roc_auc"] is not None:
    c1, c2, c3 = st.columns(3)
    c1.metric("Test ROC-AUC", f"{bundle['roc_auc']:.3f}")
    c2.metric("Customers trained on", f"{bundle['n_train']:,}")
    c3.metric("Default rate in the data", f"{bundle['default_rate']:.1%}")

st.subheader("1. Pick a sample customer, or edit the details")
cols = st.columns(len(SAMPLES))
for col, name in zip(cols, SAMPLES):
    col.button(name, on_click=apply_sample, args=(name,), use_container_width=True)

st.subheader("2. Prediction")
row = ([st.session_state[k] for k in ("LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE")]
       + [st.session_state[f"PAY_{i}"] for i in range(6)]
       + [st.session_state[f"BILL_{i}"] for i in range(6)]
       + [st.session_state[f"PAYAMT_{i}"] for i in range(6)])
x = bundle["scaler"].transform(np.array(row, dtype=float).reshape(1, -1))
prob = float(bundle["model"].predict_proba(x)[0][1])

left, right = st.columns([1, 2])
with left:
    st.metric("Probability of default next month", f"{prob:.0%}")
    st.progress(prob)
    if prob >= 0.5:
        st.error("High risk: the model predicts a default.")
    elif prob >= 0.3:
        st.warning("Elevated risk: worth a closer look.")
    else:
        st.success("Low risk: the model predicts no default.")

with right:
    explainer = shap.TreeExplainer(bundle["model"])
    sv = explainer(x)
    sv.feature_names = [READABLE[f] for f in FEATURES]
    sv.data = np.array(row, dtype=float).reshape(1, -1)  # show the real values, not scaled ones
    fig = plt.figure(figsize=(8, 4.6))
    shap.plots.waterfall(sv[0], max_display=9, show=False)
    st.pyplot(fig, clear_figure=True)
    st.caption("Red bars push the risk up, blue bars pull it down. Values are on the model's log-odds scale.")

st.subheader("3. Change any detail and the prediction updates")
with st.expander("Customer details", expanded=False):
    a, b, c, d, e = st.columns(5)
    a.number_input("Credit limit (NT$)", min_value=10000, max_value=1000000, step=10000, key="LIMIT_BAL")
    b.selectbox("Sex", [1, 2], format_func=lambda x: "Male" if x == 1 else "Female", key="SEX")
    c.selectbox("Education", [1, 2, 3, 4], key="EDUCATION",
                format_func=lambda x: {1: "Graduate school", 2: "University", 3: "High school", 4: "Other"}[x])
    d.selectbox("Marital status", [1, 2, 3], key="MARRIAGE",
                format_func=lambda x: {1: "Married", 2: "Single", 3: "Other"}[x])
    e.slider("Age", 18, 75, key="AGE")

    st.markdown("**Last 6 months** (month 1 = most recent)")
    for i in range(6):
        p, bill, paid = st.columns([2, 1, 1])
        p.selectbox(f"Month {i + 1}: repayment status", list(range(-2, 9)), key=f"PAY_{i}",
                    format_func=lambda v: PAY_LABELS[v])
        bill.number_input(f"Month {i + 1}: bill (NT$)", key=f"BILL_{i}", step=1000)
        paid.number_input(f"Month {i + 1}: paid (NT$)", key=f"PAYAMT_{i}", step=1000, min_value=0)

st.divider()
st.caption(
    "Built by Yuktaa Sri Addanki · Python, scikit-learn, XGBoost, SHAP, Streamlit · "
    "[Source on GitHub](https://github.com/yuktaablitz/credit-risk-evaluator). "
    "A portfolio demo on public data, not a lending decision tool."
)
