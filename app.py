import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
from sklearn.metrics import roc_curve, auc

st.set_page_config(page_title="CAPAC Dashboard", layout="wide")

# ===============================
# CUSTOM UI STYLING
# ===============================
st.markdown("""
<style>
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 1rem;
}

h1, h2, h3 {
    font-weight: 600;
}

.section-card {
    background-color: #0e1117;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #1f2937;
    margin-bottom: 20px;
}
</style>
""", unsafe_allow_html=True)

# ===============================
# HEADER
# ===============================
st.title("CAPAC: Context-Aware Privileged Access Control")
st.caption("Dynamic Risk-Based IAM Decision Engine | Zero Trust Aligned")

# ===============================
# SIDEBAR
# ===============================
st.sidebar.header("Simulation Controls")

num_requests = st.sidebar.slider("Requests", 100, 2000, 500)
malicious_ratio = st.sidebar.slider("Malicious %", 0.01, 0.5, 0.1)
threshold = st.sidebar.slider("Risk Threshold (θ)", 0.1, 1.0, 0.4)

st.sidebar.markdown("### Risk Weights")
w_time = st.sidebar.slider("Time", 0.0, 1.0, 0.25)
w_location = st.sidebar.slider("Location", 0.0, 1.0, 0.25)
w_device = st.sidebar.slider("Device", 0.0, 1.0, 0.30)
w_behavior = st.sidebar.slider("Behavior", 0.0, 1.0, 0.20)

# Normalize weights
total = w_time + w_location + w_device + w_behavior
w_time /= total
w_location /= total
w_device /= total
w_behavior /= total

# ===============================
# DATA GENERATION
# ===============================
def generate_data(n, malicious_ratio):
    data = []
    for _ in range(n):
        is_malicious = np.random.rand() < malicious_ratio

        if is_malicious:
            t = np.random.choice([0,1], p=[0.3,0.7])
            d = np.random.choice([0,1], p=[0.4,0.6])
            l = np.random.choice([0,1], p=[0.3,0.7])
            b = np.random.choice([0,1], p=[0.4,0.6])
        else:
            t = np.random.choice([0,1], p=[0.8,0.2])
            d = np.random.choice([0,1], p=[0.9,0.1])
            l = np.random.choice([0,1], p=[0.85,0.15])
            b = np.random.choice([0,1], p=[0.9,0.1])

        risk = w_time*t + w_location*l + w_device*d + w_behavior*b
        decision = 1 if risk > threshold else 0

        data.append([t, l, d, b, risk, decision, is_malicious])

    return pd.DataFrame(data, columns=[
        "time", "location", "device", "behavior",
        "risk", "blocked", "malicious"
    ])

df = generate_data(num_requests, malicious_ratio)

# ===============================
# METRICS
# ===============================
tp = ((df["blocked"]==1) & (df["malicious"]==1)).sum()
tn = ((df["blocked"]==0) & (df["malicious"]==0)).sum()
fp = ((df["blocked"]==1) & (df["malicious"]==0)).sum()
fn = ((df["blocked"]==0) & (df["malicious"]==1)).sum()

accuracy = (tp + tn) / len(df)
fpr = fp / (fp + tn + 1e-6)

# ===============================
# EXECUTIVE METRICS
# ===============================
st.markdown("## Executive Metrics")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Accuracy", f"{accuracy:.3f}")
c2.metric("False Positive Rate", f"{fpr:.3f}")
c3.metric("Blocked Malicious", f"{tp}")
c4.metric("Missed Attacks", f"{fn}")

st.divider()

# ===============================
# LIVE STREAM
# ===============================
st.markdown("## Live Access Simulation")

placeholder = st.empty()

for i in range(min(40, len(df))):
    row = df.iloc[i]
    status = "🚫 BLOCKED" if row["blocked"] else "✅ ALLOWED"
    placeholder.write(
        f"Request {i+1} | Risk={round(row['risk'],2)} | {status} | Malicious={row['malicious']}"
    )
    time.sleep(0.04)

st.divider()

# ===============================
# CONFUSION MATRIX
# ===============================
st.markdown("## Confusion Matrix")

cm = np.array([[tn, fp],
               [fn, tp]])

fig, ax = plt.subplots(figsize=(5,3))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
plt.tight_layout()

col1, col2, col3 = st.columns([1,2,1])
with col2:
    st.pyplot(fig)

st.divider()

# ===============================
# ROC CURVE
# ===============================
st.markdown("## ROC Curve")

fpr_vals, tpr_vals, _ = roc_curve(df["malicious"], df["risk"])
roc_auc = auc(fpr_vals, tpr_vals)

fig2, ax2 = plt.subplots(figsize=(5,3))
ax2.plot(fpr_vals, tpr_vals)
ax2.set_title(f"AUC = {roc_auc:.3f}")
ax2.set_xlabel("FPR")
ax2.set_ylabel("TPR")
plt.tight_layout()

col1, col2, col3 = st.columns([1,2,1])
with col2:
    st.pyplot(fig2)

st.divider()

# ===============================
# THRESHOLD IMPACT
# ===============================
st.markdown("## Threshold vs Accuracy")

thresholds = np.linspace(0,1,50)
acc_list = []

for t in thresholds:
    preds = (df["risk"] > t).astype(int)
    acc = (preds == df["malicious"]).mean()
    acc_list.append(acc)

fig3, ax3 = plt.subplots(figsize=(5,3))
ax3.plot(thresholds, acc_list)
ax3.axvline(threshold, linestyle="--")
ax3.set_xlabel("Threshold")
ax3.set_ylabel("Accuracy")
plt.tight_layout()

col1, col2, col3 = st.columns([1,2,1])
with col2:
    st.pyplot(fig3)

st.divider()

# ===============================
# EXPOSURE
# ===============================
st.markdown("## Privilege Exposure")

rbac_exposure = num_requests
capac_exposure = df[df["blocked"]==0].shape[0]

fig4, ax4 = plt.subplots(figsize=(5,3))
ax4.bar(["RBAC", "CAPAC"], [rbac_exposure, capac_exposure])
ax4.set_ylabel("Exposure")
plt.tight_layout()

col1, col2, col3 = st.columns([1,2,1])
with col2:
    st.pyplot(fig4)

reduction = (rbac_exposure - capac_exposure)/rbac_exposure * 100
st.metric("Exposure Reduction", f"{reduction:.2f}%")

st.divider()

# ===============================
# FINAL SECTION (FIXED)
# ===============================
st.markdown("## Decision Intelligence Summary")

st.markdown("""
<div class="section-card">

<b>Operational Shift:</b><br>
Static role-based authorization is replaced with dynamic, risk-evaluated access decisions.

<br><br>

<b>Security Impact:</b><br>
Contextual signals (time, device, location, behavior) actively filter high-risk access attempts.

<br><br>

<b>Enterprise Alignment:</b><br>
Follows Zero Trust principles by enforcing continuous verification instead of implicit trust.

<br><br>

<b>Outcome:</b><br>
Reduced privilege exposure window with improved detection of malicious access patterns.

</div>
""", unsafe_allow_html=True)