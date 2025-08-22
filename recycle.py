import os
import shutil
import random
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Path where your unzipped dataset is located
dataset_dir = "./garbage_classification"
base_dir = "./garbage_train_test"
train_dir = os.path.join(base_dir, "train")
val_dir = os.path.join(base_dir, "val")
test_dir = os.path.join(base_dir, "test")
class_names = sorted(os.listdir(dataset_dir))

# Create directories if they don't exist
for dir_path in [train_dir, val_dir, test_dir]:
    os.makedirs(dir_path, exist_ok=True)
    for class_name in class_names:
        os.makedirs(os.path.join(dir_path, class_name), exist_ok=True)

# Split ratio: 70% train, 20% val, 10% test
split_ratio = (0.7, 0.2, 0.1)

# Loop through each class folder and distribute images
for class_name in class_names:
    class_path = os.path.join(dataset_dir, class_name)
    if not os.path.isdir(class_path):
        continue

    images = os.listdir(class_path)
    random.shuffle(images)

    train_split = int(split_ratio[0] * len(images))
    val_split = int((split_ratio[0] + split_ratio[1]) * len(images))

    for img in images[:train_split]:
        shutil.copy(os.path.join(class_path, img), os.path.join(train_dir, class_name))
    for img in images[train_split:val_split]:
        shutil.copy(os.path.join(class_path, img), os.path.join(val_dir, class_name))
    for img in images[val_split:]:
        shutil.copy(os.path.join(class_path, img), os.path.join(test_dir, class_name))

# Data generators with augmentation
IMG_SIZE = (224, 224)
BATCH_SIZE = 32

train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)

val_datagen = ImageDataGenerator(rescale=1./255)
test_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)

val_generator = val_datagen.flow_from_directory(
    val_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)

test_generator = test_datagen.flow_from_directory(
    test_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)

from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

base_model = MobileNetV2(
    input_shape=IMG_SIZE + (3,),
    include_top=False,
    weights='imagenet'
)

# Freeze the base model
base_model.trainable = False

# Build the new classification head
model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(len(class_names), activation='softmax')
])

# Compile the model for the first phase of training
model.compile(optimizer=Adam(learning_rate=0.001),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# Train only the top layers
history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=10
)

# Unfreeze some layers for fine-tuning
base_model.trainable = True
fine_tune_at = 100
for layer in base_model.layers[:fine_tune_at]:
    layer.trainable = False

# Re-compile the model with a very low learning rate
model.compile(optimizer=Adam(learning_rate=1e-5),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# Fine-tune the entire model
fine_tune_history = model.fit(
    train_generator,
    epochs=30,
    initial_epoch=history.epoch[-1],
    validation_data=val_generator,
    callbacks=[
        EarlyStopping(patience=5, restore_best_weights=True),
        ReduceLROnPlateau(factor=0.2, patience=3, min_lr=1e-7)
    ]
)

# Save the final model
model.save("garbage_classifier_finetuned.h5")
print("Model saved as garbage_classifier_finetuned.h5")

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os

# --- Define paths and parameters (consistent with training setup) ---
base_dir = "/garbage_train_test"
test_dir = os.path.join(base_dir, "test")
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
MODEL_PATH = "garbage_classifier_finetuned.h5"


try:
    model = tf.keras.models.load_model(MODEL_PATH)
    print("Model loaded successfully.")
except Exception as e:
    print(f"Error loading model: {e}")
    exit()

# --- Create the test data generator ---
test_datagen = ImageDataGenerator(rescale=1./255)
test_generator = test_datagen.flow_from_directory(
    test_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False 
)


print("\nEvaluating model on the test dataset...")
loss, accuracy = model.evaluate(test_generator)

# --- Print the results ---
print(f"\nTest Loss: {loss:.4f}")
print(f"Test Accuracy: {accuracy*100:.2f}%")


# Set up ngrok tunnel
# from pyngrok import ngrok
# public_url = ngrok.connect(8501)
# print("Public URL:", public_url)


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