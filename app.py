import streamlit as st
import numpy as np
import cv2
from PIL import Image
from ultralytics import YOLO

st.set_page_config(page_title="Foot Segmentation", layout="centered")
st.title("Foot Segmentation using YOLOv8")

@st.cache_resource
def load_model():
    return YOLO("yolov8n-seg.pt")

model = load_model()

uploaded = st.file_uploader("Upload image", type=["jpg", "jpeg", "png"])

if uploaded:
    image = Image.open(uploaded).convert("RGB")
    img = np.array(image)

    st.image(image, caption="Input Image", use_container_width=True)

    results = model.predict(img, conf=0.3)

    if results[0].masks is not None:
        mask = results[0].masks.data[0].cpu().numpy()
        mask = (mask * 255).astype(np.uint8)

        segmented = cv2.bitwise_and(img, img, mask=mask)

        st.subheader("Segmented Output")
        st.image(segmented, use_container_width=True)
    else:
        st.warning("No foot detected")
