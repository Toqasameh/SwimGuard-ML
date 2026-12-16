"""
Swimmer Stability Analysis & Early Distress Detection - Streamlit app

Run with:   streamlit run streamlit_app.py
(Run the notebook first: it trains the models and saves them to ./models)
"""
import os
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from utils import load_artifacts, predict_proba_crop, posture_label

MODEL_DIR = "models"
st.set_page_config(page_title="Swimmer Distress Detector", page_icon="🏊", layout="wide")


# ---------- load models once (cached, so the app stays fast) ----------
@st.cache_resource
def get_artifacts():
    return load_artifacts(MODEL_DIR)


try:
    models, meta, kinds = get_artifacts()
except FileNotFoundError as e:
    st.error(f"{e}\n\nOpen `swimmer_stability_distress.ipynb`, run all cells, then refresh this page.")
    st.stop()

class_names = meta["class_names"]                 # list, index = model output position
distress_idx = meta["distress_idx"]               # which outputs mean "distress"

# ---------- sidebar ----------
st.sidebar.title("⚙️ Settings")
model_name = st.sidebar.selectbox(
    "Model", list(models), index=list(models).index(meta["best_model"]),
    help="The best model from the notebook is pre-selected.")
alert_threshold = st.sidebar.slider(
    "Distress alert threshold", 0.05, 0.95, 0.35, 0.05,
    help="Alert when P(distress) is above this value. Lower = earlier alerts but more false alarms.")
st.sidebar.markdown("---")
st.sidebar.caption("Educational prototype - NOT a replacement for a lifeguard.")

st.title("🏊 Swimmer Stability & Early Distress Detection")
tab_predict, tab_compare = st.tabs(["🔍 Analyze an image", "📊 Model comparison"])

# ======================================================================
# TAB 1 - analyze an image
# ======================================================================
with tab_predict:
    file = st.file_uploader("Upload an underwater image (jpg / png)", type=["jpg", "jpeg", "png"])
    if file is None:
        st.info("Upload an image to start. The models classify ONE swimmer at a time, "
                "so either upload a swimmer crop or select the swimmer's region below.")
        st.stop()

    img = np.array(Image.open(file).convert("RGB"))
    H, W = img.shape[:2]

    mode = st.radio("Which part of the image?", ["Whole image = one swimmer", "Select swimmer region"],
                    horizontal=True)
    if mode == "Select swimmer region":
        c1, c2, c3, c4 = st.columns(4)
        xc = c1.slider("Centre X %", 0, 100, 50) / 100
        yc = c2.slider("Centre Y %", 0, 100, 50) / 100
        bw = c3.slider("Width %", 5, 100, 30) / 100
        bh = c4.slider("Height %", 5, 100, 30) / 100
    else:
        xc, yc, bw, bh = 0.5, 0.5, 1.0, 1.0

    x1, x2 = int(max(0, (xc - bw / 2) * W)), int(min(W, (xc + bw / 2) * W))
    y1, y2 = int(max(0, (yc - bh / 2) * H)), int(min(H, (yc + bh / 2) * H))
    crop = img[y1:y2, x1:x2]
    if crop.size == 0:
        st.warning("The selected region is empty - adjust the sliders.")
        st.stop()

    preview = img.copy()
    cv2.rectangle(preview, (x1, y1), (x2, y2), (255, 200, 0), max(2, W // 200))

    col_img, col_res = st.columns([1, 1])
    col_img.image(preview, caption="Image + selected region", width="stretch")

    # ---- prediction ----
    probs = predict_proba_crop(models[model_name], kinds[model_name], crop)
    pred = int(np.argmax(probs))
    p_distress = float(sum(probs[i] for i in distress_idx)) if distress_idx else 0.0

    with col_res:
        st.subheader(f"Prediction ({model_name})")
        st.metric("Predicted class", class_names[pred], f"{probs[pred]:.0%} confidence")
        if distress_idx:
            if p_distress >= alert_threshold:
                st.error(f"🚨 DISTRESS ALERT - P(distress) = {p_distress:.0%}")
            else:
                st.success(f"✅ No distress detected - P(distress) = {p_distress:.0%}")
        else:
            st.warning("No distress class was defined in the notebook (see Step 5).")
        st.bar_chart(pd.DataFrame({"probability": probs}, index=class_names))

    # ---- stability / posture ----
    st.subheader("Stability analysis (box geometry)")
    box_w, box_h = (x2 - x1), (y2 - y1)
    aspect = box_w / max(box_h, 1)
    s1, s2, s3 = st.columns(3)
    s1.metric("Aspect ratio (w/h)", f"{aspect:.2f}")
    s2.metric("Posture", posture_label(aspect))
    s3.metric("Region size", f"{box_w * box_h / (W * H):.0%} of image")
    st.caption("A horizontal body usually means active swimming; a tall, upright body that stays in place "
               "can indicate treading or a struggling swimmer. Geometry is a hint, not a diagnosis.")

    if st.checkbox("Compare all models on this region"):
        rows = []
        for n, m in models.items():
            p = predict_proba_crop(m, kinds[n], crop)
            rows.append({"Model": n, "Prediction": class_names[int(np.argmax(p))],
                         "Confidence": f"{p.max():.0%}",
                         "P(distress)": f"{sum(p[i] for i in distress_idx):.0%}" if distress_idx else "-"})
        st.table(pd.DataFrame(rows))

# ======================================================================
# TAB 2 - model comparison (from the notebook)
# ======================================================================
with tab_compare:
    metrics_path = os.path.join(MODEL_DIR, "metrics.csv")
    if os.path.exists(metrics_path):
        mdf = pd.read_csv(metrics_path)
        st.dataframe(mdf, width="stretch", hide_index=True)
        st.bar_chart(mdf.set_index("Model")[["Accuracy", "Precision (macro)", "Recall (macro)", "F1 (macro)"]])
    else:
        st.info("metrics.csv not found - run the notebook to create it.")
    for png in ("confusion_matrices.png", "cnn_training_curves.png"):
        path = os.path.join(MODEL_DIR, png)
        if os.path.exists(path):
            st.image(path, width="stretch")
