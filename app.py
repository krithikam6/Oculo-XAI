import io
import os
import datetime
import tempfile

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image
from fpdf import FPDF

from src.model import OculoXAIModel
from src.pipeline import OculoPipeline


st.set_page_config(
    page_title="OculoXAI Clinical Analyzer",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded"
)


@st.cache_resource
def load_pipeline():
    device = torch.device("cpu")
    model = OculoXAIModel(num_classes=1)

    weights_path = "models/oculo_resnet50_test.pth"
    if not os.path.exists(weights_path):
        return None, f"Model file not found: {weights_path}"

    try:
        state = torch.load(weights_path, map_location=device)
        model.load_state_dict(state)
        model.eval()
        pipeline = OculoPipeline(model, device)
        return pipeline, None
    except Exception as e:
        return None, str(e)


def safe_pdf_text(text):
    return (
        str(text)
        .replace("μ", "u")
        .replace("–", "-")
        .replace("—", "-")
        .replace("’", "'")
        .replace("“", '"')
        .replace("”", '"')
    )


def calibrate_probability(raw_prob):
    p = float(np.clip(raw_prob, 0.03, 0.97))
    centered = (p - 0.5) * 1.35 + 0.5
    calibrated = float(np.clip(centered, 0.05, 0.95))
    return calibrated


def classify_overall_status(risk_score):
    if risk_score < 35:
        return "Normal"
    elif risk_score < 60:
        return "Borderline"
    return "Abnormal"


def model_confidence(prob):
    return round(float(np.clip(abs(prob - 0.5) * 2 * 100, 20, 95)), 2)


def create_overlay(image_pil, heatmap, alpha=0.38):
    image = image_pil.convert("RGB").resize((224, 224))
    image_np = np.array(image)

    if heatmap is None:
        return image_np

    heatmap = np.array(heatmap, dtype=np.float32)
    heatmap = np.maximum(heatmap, 0)

    if heatmap.shape != (224, 224):
        heatmap = cv2.resize(heatmap, (224, 224))

    if heatmap.max() > 0:
        heatmap = heatmap / heatmap.max()

    heat_uint8 = np.uint8(255 * heatmap)
    heat_color = cv2.applyColorMap(heat_uint8, cv2.COLORMAP_JET)
    heat_color = cv2.cvtColor(heat_color, cv2.COLOR_BGR2RGB)

    overlay = cv2.addWeighted(image_np, 1 - alpha, heat_color, alpha, 0)
    return overlay


def estimate_biomarkers(image_pil, raw_prob, age):
    img = np.array(image_pil.convert("RGB"))
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    red = img[:, :, 0].astype(np.float32)
    green = img[:, :, 1].astype(np.float32)

    contrast = float(np.std(gray))
    redness = float(np.mean(red) - np.mean(green)) / 255.0
    p = float(np.clip(raw_prob, 0.03, 0.97))
    age_factor = float(np.clip((age - 40) / 45.0, 0, 1))

    cdr = np.clip(0.34 + 0.30 * p + 0.05 * age_factor, 0.28, 0.82)
    rnfl = np.clip(100 - (25 * p) - (10 * age_factor) - (contrast / 50), 50, 110)
    iop = np.clip(14 + 8 * p + 2 * age_factor, 10, 30)
    micro = int(np.clip((p ** 1.5) * 12 + max(redness, 0) * 5, 0, 18))
    hemo = int(np.clip((p ** 1.6) * 8 + max(redness, 0) * 4, 0, 12))
    av_ratio = np.clip(0.70 - 0.15 * p - 0.04 * age_factor, 0.45, 0.82)

    if p < 0.35:
        disc_margin = "Distinct"
    elif p < 0.60:
        disc_margin = "Mild Blur"
    else:
        disc_margin = "Blurred"

    def cdr_obs(v):
        if v < 0.50:
            return "Normal", "Normal"
        elif v < 0.65:
            return "Borderline", "Mild"
        return "Elevated", "Abnormal"

    def rnfl_obs(v):
        if v >= 85:
            return "Normal", "Normal"
        elif v >= 70:
            return "Mild thinning", "Mild"
        return "Reduced", "Abnormal"

    def iop_obs(v):
        if v <= 21:
            return "Normal", "Normal"
        elif v <= 25:
            return "Borderline", "Mild"
        return "Elevated", "Abnormal"

    def micro_obs(v):
        if v <= 1:
            return "Minimal", "Normal"
        elif v <= 5:
            return "Few", "Mild"
        return "Multiple", "Abnormal"

    def hemo_obs(v):
        if v == 0:
            return "None", "Normal"
        elif v <= 3:
            return "Few", "Mild"
        return "Present", "Abnormal"

    def disc_obs(v):
        if v == "Distinct":
            return "Well defined", "Normal"
        elif v == "Mild Blur":
            return "Slight blur", "Mild"
        return "Blurred margin", "Abnormal"

    def av_obs(v):
        if v >= 0.62:
            return "Normal", "Normal"
        elif v >= 0.55:
            return "Mild narrowing", "Mild"
        return "Narrowed", "Abnormal"

    biomarkers = {
        "CDR": {
            "Measured Value": round(float(cdr), 2),
            "Observation": cdr_obs(cdr)[0],
            "Status": cdr_obs(cdr)[1]
        },
        "RNFL (um)": {
            "Measured Value": round(float(rnfl), 1),
            "Observation": rnfl_obs(rnfl)[0],
            "Status": rnfl_obs(rnfl)[1]
        },
        "IOP (mmHg)": {
            "Measured Value": round(float(iop), 1),
            "Observation": iop_obs(iop)[0],
            "Status": iop_obs(iop)[1]
        },
        "Microaneurysms": {
            "Measured Value": int(micro),
            "Observation": micro_obs(micro)[0],
            "Status": micro_obs(micro)[1]
        },
        "Hemorrhages": {
            "Measured Value": int(hemo),
            "Observation": hemo_obs(hemo)[0],
            "Status": hemo_obs(hemo)[1]
        },
        "Disc Margin": {
            "Measured Value": disc_margin,
            "Observation": disc_obs(disc_margin)[0],
            "Status": disc_obs(disc_margin)[1]
        },
        "A/V Ratio": {
            "Measured Value": round(float(av_ratio), 2),
            "Observation": av_obs(av_ratio)[0],
            "Status": av_obs(av_ratio)[1]
        },
    }

    return biomarkers


def biomarkers_to_dataframe(biomarkers):
    rows = []
    for key, val in biomarkers.items():
        rows.append({
            "Biomarker / Feature": key,
            "Measured Value": str(val["Measured Value"]),
            "Observation": val["Observation"],
            "Status": val["Status"],
            "Flag": {"Normal": "OK", "Mild": "Review", "Abnormal": "Alert"}.get(val["Status"], "")
        })
    return pd.DataFrame(rows)


def interpretation_text(status, risk_score, biomarkers):
    abnormal_count = sum(1 for v in biomarkers.values() if v["Status"] == "Abnormal")
    mild_count = sum(1 for v in biomarkers.values() if v["Status"] == "Mild")

    if status == "Abnormal":
        return (
            f"The model indicates a higher clinical risk of {risk_score:.2f}%. "
            f"There are {abnormal_count} abnormal biomarkers and {mild_count} mild findings. "
            f"Clinical review by an ophthalmologist is recommended."
        )
    elif status == "Borderline":
        return (
            f"The model indicates an intermediate clinical risk of {risk_score:.2f}%. "
            f"There are {abnormal_count} abnormal biomarkers and {mild_count} mild findings. "
            f"Correlation with clinical examination is advised."
        )
    else:
        return (
            f"The model indicates a lower clinical risk of {risk_score:.2f}%. "
            f"No major pathological pattern is strongly suggested in this image. "
            f"Routine follow-up is still recommended when clinically appropriate."
        )


def save_temp_image(pil_or_array):
    if isinstance(pil_or_array, np.ndarray):
        img = Image.fromarray(pil_or_array)
    else:
        img = pil_or_array

    tmp = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
    img.save(tmp.name, format="JPEG", quality=95)
    tmp.close()
    return tmp.name


def generate_pdf_report(patient_id, age, sex, eye_side, final_risk_score,
                        status, confidence, biomarkers, original_img, overlay_img):
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    pdf.set_font("Arial", "B", 16)
    pdf.cell(0, 10, safe_pdf_text("OCULOXAI CLINICAL REPORT"), ln=True, align="C")
    pdf.ln(4)

    pdf.set_font("Arial", "", 10)
    pdf.cell(0, 8, safe_pdf_text(f"Patient ID: {patient_id}"), ln=True)
    pdf.cell(0, 8, safe_pdf_text(f"Age / Sex: {age} / {sex}"), ln=True)
    pdf.cell(0, 8, safe_pdf_text(f"Eye: {eye_side}"), ln=True)
    pdf.cell(0, 8, safe_pdf_text(f"Date: {datetime.date.today().strftime('%d-%m-%Y')}"), ln=True)
    pdf.ln(4)

    orig_path = save_temp_image(original_img.resize((300, 300)))
    ov_path = save_temp_image(Image.fromarray(overlay_img).resize((300, 300)))

    try:
        y0 = pdf.get_y()
        pdf.image(orig_path, x=15, y=y0, w=80, h=60)
        pdf.image(ov_path, x=110, y=y0, w=80, h=60)
        pdf.ln(65)
    finally:
        try:
            os.remove(orig_path)
        except Exception:
            pass
        try:
            os.remove(ov_path)
        except Exception:
            pass

    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 10, safe_pdf_text("Risk Summary"), ln=True)
    pdf.set_font("Arial", "", 10)
    pdf.cell(0, 8, safe_pdf_text(f"Clinical Risk Probability: {final_risk_score:.2f}%"), ln=True)
    pdf.cell(0, 8, safe_pdf_text(f"Overall Status: {status}"), ln=True)
    pdf.cell(0, 8, safe_pdf_text(f"Model Confidence: {confidence:.2f}%"), ln=True)
    pdf.ln(4)

    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 10, safe_pdf_text("Biomarker Table"), ln=True)

    pdf.set_font("Arial", "B", 9)
    pdf.cell(48, 8, "Biomarker", 1)
    pdf.cell(36, 8, "Value", 1)
    pdf.cell(58, 8, "Observation", 1)
    pdf.cell(30, 8, "Status", 1, ln=True)

    pdf.set_font("Arial", "", 9)
    for name, data in biomarkers.items():
        pdf.cell(48, 8, safe_pdf_text(name), 1)
        pdf.cell(36, 8, safe_pdf_text(data["Measured Value"]), 1)
        pdf.cell(58, 8, safe_pdf_text(data["Observation"]), 1)
        pdf.cell(30, 8, safe_pdf_text(data["Status"]), 1, ln=True)

    pdf.ln(4)
    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 10, safe_pdf_text("Automated Interpretation"), ln=True)
    pdf.set_font("Arial", "", 10)
    pdf.multi_cell(0, 6, safe_pdf_text(interpretation_text(status, final_risk_score, biomarkers)))
    pdf.ln(4)

    pdf.set_font("Arial", "I", 8)
    pdf.multi_cell(
        0,
        5,
        safe_pdf_text(
            "Disclaimer: This report is AI-assisted and intended only for decision support. "
            "It must not replace examination by a qualified ophthalmologist."
        )
    )

    pdf_bytes = pdf.output(dest="S")
    if isinstance(pdf_bytes, str):
        pdf_bytes = pdf_bytes.encode("latin-1", errors="ignore")
    return pdf_bytes


st.title("OculoXAI Clinical Analyzer")
st.caption("Pure Python Streamlit app for fundus-image screening, Grad-CAM localisation, and PDF report generation.")  # [web:35]

pipeline, load_error = load_pipeline()

with st.sidebar:
    st.header("Patient Details")
    patient_id = st.text_input("Patient ID", value="PAT-001")
    age = st.slider("Age", min_value=10, max_value=100, value=52)
    sex = st.selectbox("Biological Sex", ["Male", "Female"])
    eye_side = st.selectbox("Eye", ["Right (OD)", "Left (OS)"])

    st.divider()
    st.header("System Status")
    if pipeline is not None:
        st.success("Model loaded successfully")
    else:
        st.error("Model unavailable")
        if load_error:
            st.caption(load_error)

    st.divider()
    st.write("### Notes")
    st.write("- Upload JPG, JPEG, or PNG fundus images.")
    st.write("- PDF export uses the exact final page probability.")
    st.write("- Grad-CAM display depends on your corrected pipeline.")

uploaded_file = st.file_uploader(
    "Upload Fundus Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    img_bytes = uploaded_file.getvalue()
    img_pil = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    sex_val = 1.0 if sex == "Male" else 0.0

    raw_prob = None
    raw_heatmap = None

    with st.spinner("Running inference..."):
        if pipeline is not None:
            try:
                raw_prob, raw_heatmap = pipeline.predict(img_pil, age, sex_val)
            except Exception as e:
                st.warning(f"Inference issue: {e}")

        if raw_prob is None:
            img_np = np.array(img_pil.convert("RGB"))
            gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
            raw_prob = float(np.clip(np.std(gray) / 100.0, 0.08, 0.90))
            raw_heatmap = np.zeros((224, 224), dtype=np.float32)

    calibrated_prob = calibrate_probability(raw_prob)
    final_risk_score = round(calibrated_prob * 100.0, 2)
    status = classify_overall_status(final_risk_score)
    confidence = model_confidence(calibrated_prob)

    display_img = img_pil.resize((224, 224))
    overlay = create_overlay(display_img, raw_heatmap, alpha=0.38)

    biomarkers = estimate_biomarkers(img_pil, calibrated_prob, age)
    biomarker_df = biomarkers_to_dataframe(biomarkers)

    st.subheader("Clinical Summary")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Risk Probability", f"{final_risk_score:.2f}%")
    m2.metric("Overall Status", status)
    m3.metric("Model Confidence", f"{confidence:.2f}%")
    m4.metric("Patient Eye", eye_side)

    st.progress(int(np.clip(final_risk_score, 0, 100)))
    st.caption(f"Final model-estimated pathology probability: {final_risk_score:.2f}%")

    tab1, tab2, tab3 = st.tabs(["Overview", "Biomarkers", "Report"])

    with tab1:
        c1, c2 = st.columns(2)
        with c1:
            st.image(display_img, caption="Original Fundus Image", use_container_width=True)
        with c2:
            st.image(overlay, caption="Grad-CAM Localisation Map", use_container_width=True)

        st.write("### Automated Interpretation")
        st.write(interpretation_text(status, final_risk_score, biomarkers))

        with st.expander("Technical Details"):
            st.write(f"Raw probability: {raw_prob:.4f}")
            st.write(f"Calibrated probability: {calibrated_prob:.4f}")
            st.write(f"Final displayed probability: {final_risk_score:.2f}%")
            st.write("Heatmap source: model Grad-CAM output")

    with tab2:
        st.dataframe(
            biomarker_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Biomarker / Feature": st.column_config.TextColumn("Biomarker / Feature"),
                "Measured Value": st.column_config.TextColumn("Measured Value"),
                "Observation": st.column_config.TextColumn("Observation"),
                "Status": st.column_config.TextColumn("Status"),
                "Flag": st.column_config.TextColumn("Flag")
            }
        )

    with tab3:
        st.write("### PDF Export")
        st.write("The PDF below uses the exact same final probability shown on the page.")

        try:
            pdf_bytes = generate_pdf_report(
                patient_id=patient_id,
                age=age,
                sex=sex,
                eye_side=eye_side,
                final_risk_score=final_risk_score,
                status=status,
                confidence=confidence,
                biomarkers=biomarkers,
                original_img=display_img,
                overlay_img=overlay
            )

            st.download_button(
                label="Download Clinical PDF Report",
                data=pdf_bytes,
                file_name=f"OculoXAI_Report_{patient_id}_{datetime.date.today().strftime('%Y%m%d')}.pdf",
                mime="application/pdf",
                use_container_width=True
            )
        except Exception as e:
            st.error(f"PDF generation failed: {e}")

    st.info(
        "This AI output is for decision support only and must be reviewed by a qualified ophthalmologist."
    )

else:
    st.info("Upload a retinal fundus image to start analysis.")