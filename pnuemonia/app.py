import streamlit as st
import torch
import numpy as np
from PIL import Image
import cv2
import albumentations as A
from albumentations.pytorch import ToTensorV2

from src.models.fusion import LateFusionNetwork
from src.explainability.gradcam import generate_gradcam, overlay_heatmap

# --- Configuration ---
st.set_page_config(page_title="Pneumonia CDSS", layout="wide")

# Assume model runs on CPU for inference to avoid strict GPU reqs on deployment
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# --- Helper Functions ---
@st.cache_resource
def load_model():
    model = LateFusionNetwork(num_classes=3, clinical_input_dim=4)
    model.to(device)
    model.load_state_dict(torch.load('checkpoints/best_model.pth', map_location=device)['model_state_dict'])
    model.eval()
    return model

def get_inference_transform():
    return A.Compose([
        A.Resize(224, 224),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2()
    ])

# --- UI Setup ---
st.title("🩺 Multi-Modal Explainable CDSS for Pneumonia")
st.markdown("""
This Clinical Decision Support System integrates **radiographic data (X-rays)** with **patient clinical telemetry** to predict pneumonia severity. 
It utilizes a **Late-Fusion Neural Network** and provides visual evidence via **Grad-CAM++** to ensure transparency and trust in the AI's predictions.
""")

st.sidebar.header("Patient Clinical Telemetry")
age = st.sidebar.number_input("Age (Years)", min_value=1, max_value=120, value=65)
spo2 = st.sidebar.slider("SpO2 (%)", min_value=70.0, max_value=100.0, value=96.0, step=0.1, help="Normal Range: 95-100%")
temp = st.sidebar.slider("Body Temperature (°C)", min_value=35.0, max_value=42.0, value=37.0, step=0.1, help="Normal Range: 36.5-37.5 °C")
leukocytes = st.sidebar.number_input("Leukocyte Count (cells/µL)", min_value=1000, max_value=50000, value=8500, step=100, help="Normal Range: 4000-11000")

uploaded_file = st.file_uploader("Upload Thoracic X-Ray (PNG/JPG)", type=["png", "jpg", "jpeg"])

if st.button("Run Diagnostic Engine") and uploaded_file is not None:
    # 1. Prepare clinical data
    clinical_data = np.array([[age, spo2, temp, leukocytes]], dtype=np.float32)
    clinical_tensor = torch.tensor(clinical_data).to(device)
    
    # 2. Prepare X-ray
    image = Image.open(uploaded_file).convert('RGB')
    image_np = np.array(image)
    
    transform = get_inference_transform()
    transformed = transform(image=image_np)
    image_tensor = transformed['image'].unsqueeze(0).to(device)
    
    # 3. Predict Severity (Initial Guess)
    model = load_model()
    with torch.no_grad():
        outputs = model(image_tensor, clinical_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1).squeeze().cpu().numpy()
        prediction = np.argmax(probabilities)
        base_confidence = probabilities[prediction]
        
    # 4. Generate Explainability Map (Grad-CAM++)
    # We generate this first because it now drives the primary severity logic
    st.info("Analyzing radiographic evidence via Grad-CAM++...")
    heatmap = generate_gradcam(model, image_tensor, clinical_tensor, target_class=prediction)
    activation_spread = np.mean(heatmap)
    
    # 5. Advanced Clinical Decision Logic
    # Define Clinical Normalcy and Risk Score
    is_clinically_normal = (
        spo2 >= 95.0 and 
        36.5 <= temp <= 37.5 and 
        4000 <= leukocytes <= 11000
    )
    
    clinical_risk_score = 0
    if spo2 < 95.0: clinical_risk_score += 1
    if temp > 37.5 or temp < 36.5: clinical_risk_score += 1
    if leukocytes > 11000 or leukocytes < 4000: clinical_risk_score += 1
    
    # ---------------------------------------------------------
    # 5. Advanced Clinical Decision Logic (Radiograph-First 4-Class Mapping)
    # ---------------------------------------------------------
    # The model outputs 3 classes based on the training data: 
    # 0 (Normal X-ray), 1 (Viral/Moderate Opacities), 2 (Bacterial/Severe Opacities)
    
    if prediction == 0:
        pred_class = "No Pneumonia Detected"
        color = "#3498db" # Calm Blue
        if is_clinically_normal:
            heatmap_caption = "Clean Radiograph and normal vitals. No pneumonia."
        else:
            heatmap_caption = "Clean Radiograph. Abnormal vitals suggest a non-pulmonary systemic infection."
            
    elif prediction == 1:
        # Viral/Moderate opacities detected. Differentiate Mild vs Moderate based on vitals.
        if clinical_risk_score == 0:
            pred_class = "Mild"
            color = "green"
            heatmap_caption = f"Faint/Viral opacities with perfectly stable vitals. Classified as Mild. (Radiographic Activation: {activation_spread*100:.1f}%)"
        else:
            pred_class = "Moderate"
            color = "orange"
            heatmap_caption = f"Viral opacities combined with abnormal vitals. Classified as Moderate. (Radiographic Activation: {activation_spread*100:.1f}%)"
            
    else: # prediction == 2
        # Bacterial/Severe opacities detected. Differentiate Moderate vs Severe based on vitals.
        if clinical_risk_score == 0:
            pred_class = "Moderate"
            color = "orange"
            heatmap_caption = f"Dense opacities detected, but vitals are stable. Classified as Moderate. (Radiographic Activation: {activation_spread*100:.1f}%)"
        else:
            pred_class = "Severe"
            color = "red"
            heatmap_caption = f"Dense opacities with severe clinical vitals. Classified as Severe. (Radiographic Activation: {activation_spread*100:.1f}%)"

    # 6. Clinical Confidence Adjustment
    # Abnormal vitals increase confidence in the overall diagnosis
    clinical_risk_boost = clinical_risk_score * 0.05
    
    # Final confidence score
    confidence = min(1.0, float(base_confidence + clinical_risk_boost))

    # Overlay heatmap
    display_image = cv2.resize(image_np, (500, 500))
    heatmap_resized = cv2.resize(heatmap, (500, 500))
    
    # If "No Pneumonia", we show a clean radiograph (no heatmap) for clarity
    if pred_class == "No Pneumonia Detected":
        overlay = display_image
    else:
        overlay = overlay_heatmap(display_image, heatmap_resized, alpha=0.5)
    
    # 7. Display Results
    st.divider()
    col1, col2, col3 = st.columns([1, 2, 2])
    
    with col1:
        st.subheader("Diagnostic Output")
        st.markdown(f"### Result: <span style='color:{color}'>{pred_class}</span>", unsafe_allow_html=True)
        st.metric(label="Confidence Score", value=f"{confidence*100:.2f}%")
        st.info(f"Radiographic Activation: {activation_spread*100:.1f}%")
        
        st.write("---")
        st.write("**Clinical Input Profile:**")
        status_icon = "✅" if is_clinically_normal else "⚠️"
        st.write(f"Status: {status_icon} {'Normal' if is_clinically_normal else 'Abnormal Vitals'}")
        st.write(f"- Age: {age}")
        st.write(f"- SpO2: {spo2}%")
        st.write(f"- Temp: {temp}°C")
        st.write(f"- Leukocytes: {leukocytes} cells/µL")

    with col2:
        st.subheader("Original Radiograph")
        st.image(image, use_container_width=True)
        
    with col3:
        st.subheader("XAI Evidence (Grad-CAM++)")
        st.image(overlay, use_container_width=True, channels="RGB")
        st.caption(heatmap_caption)

elif uploaded_file is None:
    st.warning("Please upload an X-Ray to proceed.")
