import streamlit as st
import torch
from torchvision import transforms
import timm
from PIL import Image
import numpy as np
import pandas as pd
import os

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Diabetic Retinopathy Detection",
    page_icon="👁️",
    layout="wide"
)

# --- CONSTANTS & MAPPINGS ---
CLASSES = {
    0: "No DR",
    1: "Mild",
    2: "Moderate",
    3: "Severe",
    4: "Proliferative DR"
}

MODEL_PATH = "models/best_model.pth"
MODEL_NAME = "swin_tiny_patch4_window7_224"
NUM_CLASSES = 5
IMAGE_SIZE = 224

# --- FUNCTIONS ---
@st.cache_resource
def load_model():
    """Loads the PyTorch SWIN Transformer model."""
    # Automatically detect CPU/GPU
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    try:
        # Create model architecture matching training
        model = timm.create_model(MODEL_NAME, pretrained=False, num_classes=NUM_CLASSES)
        
        # Load weights if the file exists
        if os.path.exists(MODEL_PATH):
            model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        else:
            st.warning(f"Warning: Model weights not found at '{MODEL_PATH}'. "
                       f"Please ensure the file exists. The app will load an untrained architecture for demonstration.")
            
        model.to(device)
        model.eval()  # Set model to evaluation mode
        return model, device
        
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None, None

def preprocess_image(image: Image.Image):
    """Preprocesses the user uploaded image for the SWIN Transformer."""
    # Ensure image is in RGB mode for 3 channels
    image = image.convert('RGB')
    
    # Define transformations (matching standard ImageNet/Timm training configs)
    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        # Default TIMM normalization
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Apply transforms and add batch dimension (1, C, H, W)
    tensor_image = transform(image).unsqueeze(0)
    return tensor_image

def predict(model, image_tensor, device):
    """Performs inference to predict the severity class."""
    image_tensor = image_tensor.to(device)
    
    with torch.no_grad():
        outputs = model(image_tensor)
        # Apply softmax to get probabilities
        probabilities = torch.nn.functional.softmax(outputs, dim=1).squeeze().cpu().numpy()
        
    predicted_class_idx = np.argmax(probabilities)
    confidence = probabilities[predicted_class_idx]
    
    return predicted_class_idx, confidence, probabilities

# --- UI SETUP ---

# Medical Disclaimer Warning
st.warning("**MEDICAL DISCLAIMER:** This web application is for experimental and educational purposes only. "
           "It relies on an AI model to detect Diabetic Retinopathy from retinal fundus images and is "
           "NOT intended to be a substitute for professional medical advice, diagnosis, or treatment.")

# Sidebar
with st.sidebar:
    st.title("👁️ DR Detection Info")
    st.markdown("""
    This project uses a **Swin Transformer** (`swin_tiny_patch4_window7_224`) 
    trained on the APTOS 2019 dataset to classify the severity of Diabetic Retinopathy.
    
    **Severity Levels:**
    - 0: No DR
    - 1: Mild
    - 2: Moderate
    - 3: Severe
    - 4: Proliferative DR
    
    **How to use:**
    1. Upload a retina fundus image.
    2. Wait for the model to predict the class.
    3. View the prediction probabilities.
    """)
    # Display the current device compute (CPU vs GPU)
    st.info(f"Compute Device: **{'GPU 🚀' if torch.cuda.is_available() else 'CPU 🐢'}**")

st.title("Diabetic Retinopathy Detection Platform")
st.write("Upload a retina image to automatically identify the severity of diabetic retinopathy using Deep Learning.")

# Main app - load the model first
model, device = load_model()

# File uploader
uploaded_file = st.file_uploader("Choose a retina image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # 2 columns layout for cleaner UI
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Uploaded Image")
        # Load and display the image
        img = Image.open(uploaded_file)
        st.image(img, use_container_width=True, caption="Retina Examination Image")
        
    with col2:
        st.subheader("Analysis Results")
        
        if model is None:
            st.error("Model could not be loaded. Please check the error below.")
        else:
            with st.spinner('Analyzing the image...'):
                # 1. Preprocess image
                tensor_img = preprocess_image(img)
                
                # 2. Predict
                pred_idx, conf, probs = predict(model, tensor_img, device)
                
                # 3. Formatted display
                pred_label = CLASSES[pred_idx]
                
                # Color code the result based on severity: 
                # (0: Green, 1/2: Yellow, 3/4: Red)
                if pred_idx == 0:
                    st.success(f"### Diagnosis: {pred_label}")
                elif pred_idx in [1, 2]:
                    st.warning(f"### Diagnosis: {pred_label}")
                else:
                    st.error(f"### Diagnosis: {pred_label}")
                    
                st.write(f"**Confidence Score:** {conf:.2%}")
                
                st.markdown("---")
                st.write("**Probability Distribution:**")
                
                # Create a Bar chart for probabilities representing all 5 classes
                prob_data = pd.DataFrame(
                    {
                        "Severity Class": list(CLASSES.values()),
                        "Probability (%)": probs * 100
                    }
                )
                # Streamlit bar chart widget
                st.bar_chart(prob_data.set_index("Severity Class"))
