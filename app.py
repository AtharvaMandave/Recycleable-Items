
import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np
import cv2


st.set_page_config(layout="wide")

# This is a placeholder model name. Make sure your actual model file is in the same directory.
MODEL_PATH = "garbage_classifier_finetuned.h5"

try:
    # Load the trained model only once to improve performance
    @st.cache_resource
    def load_model():
        model = tf.keras.models.load_model(MODEL_PATH)
        return model

    model = load_model()
    st.success("Model loaded successfully!")
except Exception as e:
    st.error(f"Error loading the model: {e}. Please ensure the model file is in the correct path.")
    st.stop()

# Class names should be defined consistently
class_names = [
    'battery', 'biological', 'brown-glass', 'cardboard', 'clothes',
    'green-glass', 'metal', 'paper', 'plastic', 'shoes', 'trash', 'white-glass'
]

# --- Prediction Function ---
def predict(image):
    """Predicts the class of a given image."""
    # Resize and normalize the image for the model
    img = image.resize((224, 224))
    img = np.array(img) / 255.0
    img = np.expand_dims(img, axis=0)
    
    # Get predictions
    predictions = model.predict(img, verbose=0)
    score = tf.nn.softmax(predictions[0])
    
    predicted_class = class_names[np.argmax(score)]
    confidence = np.max(score)

    return predicted_class, confidence

# --- Streamlit UI Components ---
st.title("♻️ Live and Uploaded Image Classifier")
st.markdown("### Classify garbage items as either recyclable or non-recyclable.")

# Use a selectbox to choose the input method
input_mode = st.selectbox(
    "Choose an input method:",
    ("Live Camera", "Upload an Image")
)

# Initialize a session state to store the prediction result
if 'prediction_result' not in st.session_state:
    st.session_state.prediction_result = None

# --- Live Camera Feed ---
if input_mode == "Live Camera":
    st.markdown("### Live Camera Feed")
    
    # Use st.camera_input to get the camera feed
    camera_image = st.camera_input("Take a photo to classify")

    if camera_image is not None:
        # Convert the uploaded camera image to a PIL Image
        pil_image = Image.open(camera_image)
        
        # Get and store the prediction result in session state
        st.session_state.prediction_result = predict(pil_image)

# --- Image Upload ---
elif input_mode == "Upload an Image":
    st.markdown("### Upload an Image")
    
    uploaded_file = st.file_uploader("Choose a JPG or PNG image file", type=["jpg", "jpeg", "png"])
    
    if uploaded_file is not None:
        # Display the uploaded image
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Image", use_column_width=True)
        
        # Get and store the prediction result in session state
        st.session_state.prediction_result = predict(image)

# --- Display Prediction Results ---
if st.session_state.prediction_result is not None:
    label, confidence = st.session_state.prediction_result
    st.markdown("---")
    st.markdown("### Prediction Result")
    
    # Check if the item is recyclable based on the class name
    recyclable_classes = ['paper', 'plastic', 'metal', 'cardboard', 'white-glass', 'green-glass', 'brown-glass']
    
    if label in recyclable_classes:
        st.success(f"Prediction: **{label.upper()}** - This item is likely **RECYCLABLE**! ♻️")
        st.info(f"Confidence: {confidence * 100:.2f}%")
    else:
        st.error(f"Prediction: **{label.upper()}** - This item is likely **NON-RECYCLABLE**! 🗑️")
        st.info(f"Confidence: {confidence * 100:.2f}%")
# To run : streamlit run app.py