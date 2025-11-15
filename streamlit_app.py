import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

model = tf.keras.models.load_model('mnist_model.h5')

st.title("MNIST Digit Classifier")

uploaded_file = st.file_uploader("Upload an image of a digit", type=["png", "jpg", "jpeg"])
if uploaded_file is not None:
    image = Image.open(uploaded_file).convert('L').resize((28, 28))
    st.image(image, caption='Uploaded Image', use_column_width=True)

    img_array = np.array(image)
    img_array = img_array / 255.0
    img_array = img_array.reshape(1, 28, 28)

    prediction = model.predict(img_array)
    st.write(f"Predicted Digit: {np.argmax(prediction)}")
