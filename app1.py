import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np
# @=> anotations
@st.cache_resource
def load_model(): 
    return tf.keras.models.load_model("brain_tumar_model.h5")
model=load_model()

def preprocessed_image(image):
    image=image.resize((150,150)) #model represntation
    img_array=np.array(image)
    #Handle grayscale (1 channel) or RGB (4 channel)
    if img_array.ndim==2: #ndlm used for find the gracyscale
        img_array=np.stack((img_array,)*3,axis=-1)
        #it will convert gracyscale into RGB
    elif img_array.shape[-1]==4:
        img_array=img_array[:,:,:3]
        #drop unwanted pixcels
    img_array=img_array/255.0 #convert to pixel 
    #calling the model
    img_array=np.expand_dims(img_array,axis=0) #diemnsions
    return img_array


st.set_page_config(page_title="pneumonia detector",layout="centered")
st.title("Pneoumonia detection/chest x-ray")
st.write("upload a chest x-ray image to detect")
uploaded_file=st.file_uploader("upload x-ray image",type=["jpg","png","jpeg"])
if uploaded_file:
    st.success("file uploaded success")
    image=Image.open(uploaded_file)
    st.image(image,caption='uploaded Image')
    with st.spinner("Analysis X-ray"):
        preprocessed=preprocessed_image(image)
        prediction = model.predict(preprocessed)[0][0]
        if prediction>0.5:
            st.error(f"brain tumor affected(confidence:{prediction:.2f})")
        else:
            st.success(f"normal (confidence:{prediction:.2f})")