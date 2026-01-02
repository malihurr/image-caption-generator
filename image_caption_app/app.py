import streamlit as st
import tensorflow as tf
import pickle
import numpy as np
from PIL import Image
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(
    page_title="Image Caption Generator",
    page_icon="📸",
    layout="centered"
)

st.title("🧠 Image Caption Generator")
st.write("CNN + LSTM based Image Captioning")

# =========================
# CONSTANTS
# =========================
MAX_LENGTH = 40

# =========================
# LOAD MODELS (WITH CACHING)
# =========================
@st.cache_resource
def load_models():
    """Load caption model and tokenizer"""
    model = tf.keras.models.load_model("flickr8k_caption_model.keras")
    with open("tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)
    return model, tokenizer

@st.cache_resource
def load_cnn():
    """Load ResNet50 CNN"""
    cnn = ResNet50(weights="imagenet", include_top=False, pooling="avg")
    cnn.trainable = False
    return cnn

try:
    caption_model, tokenizer = load_models()
    cnn = load_cnn()
    st.success("✅ Models loaded successfully")
except FileNotFoundError:
    st.error("❌ Model files not found. Ensure 'flickr8k_caption_model.keras' and 'tokenizer.pkl' are in the same directory.")
    st.stop()

# =========================
# FEATURE EXTRACTION
# =========================
def extract_features(pil_image):
    """Extract features from image using ResNet50"""
    # Step 1: Convert RGBA/CMYK to RGB
    if pil_image.mode != "RGB":
        pil_image = pil_image.convert("RGB")
    
    # Step 2: Resize to 224x224
    pil_image = pil_image.resize((224, 224))
    
    # Step 3: Convert PIL to numpy as float32
    img_array = np.array(pil_image, dtype=np.float32)
    
    # Step 4: Verify shape (should be 224, 224, 3)
    if img_array.shape != (224, 224, 3):
        raise ValueError(f"Wrong shape: {img_array.shape}, expected (224, 224, 3)")
    
    # Step 5: Add batch dimension
    img_array = np.expand_dims(img_array, axis=0)  # Now (1, 224, 224, 3)
    
    # Step 6: Preprocess
    img_array = preprocess_input(img_array)
    
    # Step 7: Predict
    return cnn.predict(img_array, verbose=0)

# =========================
# CAPTION GENERATION
# =========================
def generate_caption(photo):
    """Generate caption from image features"""
    in_text = "startseq"
    
    for _ in range(MAX_LENGTH):
        # Tokenize current text
        seq = tokenizer.texts_to_sequences([in_text])[0]
        
        # Pad sequence
        seq = pad_sequences([seq], maxlen=MAX_LENGTH, padding="post")
        
        # Predict next word
        yhat = caption_model.predict((photo, seq), verbose=0)
        yhat = np.argmax(yhat)
        
        # Get word
        word = tokenizer.index_word.get(yhat)
        
        if word is None:
            break
        
        in_text += " " + word
        
        if word == "endseq":
            break
    
    # Clean caption
    caption = in_text.replace("startseq", "").replace("endseq", "").strip()
    return caption

# =========================
# STREAMLIT UI
# =========================
st.markdown("### 📤 Upload an Image")

uploaded_file = st.file_uploader(
    "Select image (JPG, JPEG, PNG)",
    type=["jpg", "jpeg", "png"],
    label_visibility="collapsed"
)

if uploaded_file is not None:
    # Display image
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_container_width=True)
    
    # Generate caption button
    if st.button("📝 Generate Caption", use_container_width=True, type="primary"):
        with st.spinner("🔄 Processing image..."):
            try:
                # Extract features
                features = extract_features(image)
                
                # Generate caption
                caption = generate_caption(features)
                
                # Display results
                st.success("✅ Caption Generated!")
                st.markdown("### 📖 Generated Caption:")
                st.info(caption, icon="📝")
                
            except Exception as e:
                st.error(f"❌ Error: {str(e)}")
                st.write("Please try another image.")

st.markdown("---")
st.caption("🎓 Final Year Project | CNN + LSTM Image Captioning")