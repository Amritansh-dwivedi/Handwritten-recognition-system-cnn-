import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import load_model
import numpy as np
import cv2
from PIL import Image, ImageOps
import os
import json

st.set_page_config(
    page_title="Alphanumeric & Space Recognition",
    page_icon="✍️",
    layout="centered"
)

st.markdown("""
<style>
    .main-header { font-family: 'Helvetica Neue', sans-serif; color: #1F2937; text-align: center; margin-bottom: 0px; }
    .sub-header { font-family: 'Helvetica Neue', sans-serif; color: #6B7280; text-align: center; margin-bottom: 20px; }
    .prediction-box { background-color: #F3F4F6; border-radius: 10px; padding: 20px; text-align: center; box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1); margin-top: 20px; }
    .digit-text { font-size: 64px; font-weight: bold; color: #3B82F6; margin: 0; }
    .confidence-text { font-size: 18px; color: #4B5563; margin: 0; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_emnist_model():
    model_path = 'model/emnist_cnn_model.h5'
    if not os.path.exists(model_path): return None
    return load_model(model_path)

@st.cache_resource
def load_class_mapping():
    mapping_path = 'model/emnist_mapping.json'
    if not os.path.exists(mapping_path): return None
    with open(mapping_path, 'r') as f:
        return json.load(f)

def is_space_bar(img_array):
    """
    Checks if the canvas is practically empty (Space Bar).
    img_array is expected to be a (28, 28) numpy array normalized between 0-1,
    where 0 is black background and >0 is white ink.
    """
    # Count pixels that have significant "ink" on them
    ink_pixels = np.sum(img_array > 0.1) 
    # If fewer than 10 pixels have ink, we consider it a blank space
    return ink_pixels < 10

def preprocess_image(image):
    """
    Preprocesses the uploaded image to match EMNIST format.
    EMNIST images are 28x28, grayscale, centered, and normalized.
    """
    image = image.convert('L')
    image = ImageOps.invert(image) # light background -> dark background
    image = image.resize((28, 28))
    img_array = np.array(image)
    
    # Enhance contrast
    _, img_array = cv2.threshold(img_array, 100, 255, cv2.THRESH_BINARY)
    
    # Normalize
    img_array_norm = img_array.astype('float32') / 255.0
    
    return img_array_norm, img_array_norm.reshape(1, 28, 28, 1)

def main():
    st.markdown("<h1 class='main-header'>Alphanumeric Recognition ✍️</h1>", unsafe_allow_html=True)
    st.markdown("<h4 class='sub-header'>Upload an image of a handwritten letter (A-Z, a-z), digit (0-9), or a blank image for 'Space'.</h4>", unsafe_allow_html=True)
    
    model = load_emnist_model()
    mapping = load_class_mapping()
    
    if model is None or mapping is None:
        st.warning("⚠️ The trained model (`emnist_cnn_model.h5`) or mapping dictionary was not found. Please run `python train.py` first.")
        return

    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])
    if uploaded_file is not None:
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### Uploaded Image")
            image = Image.open(uploaded_file)
            st.image(image, caption='Original Image', use_container_width=True)
            
        with col2:
            st.markdown("### Prediction")
            with st.spinner('Analyzing...'):
                try:
                    raw_2d, processed_img = preprocess_image(image)
                    
                    # 1. Check for Space Bar (Blank Canvas)
                    if is_space_bar(raw_2d):
                        predicted_char = "[ Space ]"
                        confidence = 100.0
                    else:
                        # 2. Run through EMNIST CNN
                        predictions = model.predict(processed_img)
                        predicted_index = np.argmax(predictions[0])
                        
                        # We stored JSON keys as strings, so we convert index to string
                        predicted_char = mapping[str(predicted_index)]
                        confidence = np.max(predictions[0]) * 100
                    
                    st.markdown(f"""
                        <div class="prediction-box">
                            <p class="confidence-text">Predicted Character</p>
                            <p class="digit-text">{predicted_char}</p>
                            <p class="confidence-text">Confidence: {confidence:.2f}%</p>
                        </div>
                    """, unsafe_allow_html=True)
                    
                except Exception as e:
                    st.error(f"Error during prediction: {e}")

if __name__ == '__main__':
    main()
