import streamlit as st
from src.app_utils import validate_upload, append_history
from src.inference import load_mobilenet_checkpoint, predict_classification

st.set_page_config(page_title='Image Classification',page_icon='🖼️',layout='wide')
st.title('🖼️ Image Classification')
st.write('Upload one aerial image. MobileNetV2 uses the same ImageNet resize, center-crop, and normalization used during evaluation.')
@st.cache_resource(show_spinner='Loading MobileNetV2 on CPU…')
def get_model(): return load_mobilenet_checkpoint()
file=st.file_uploader('Choose an image',type=['jpg','jpeg','png'],key='classification_upload')
if file:
 try:
  image=validate_upload(file)
  col1,col2=st.columns([1,1])
  with col1: st.image(image,caption=file.name,use_container_width=True)
  with st.spinner('Classifying image…'):
   result=predict_classification(image,get_model())
  with col2:
   st.metric('Prediction',result['predicted_class'])
   st.metric('Confidence',f"{result['confidence']:.1%}")
   st.subheader('Class probabilities')
   st.bar_chart(result['probabilities'],horizontal=True)
   st.caption(f"The model assigns the highest probability to **{result['predicted_class']}**.")
  append_history(st.session_state,file.name,'MobileNetV2',[result['predicted_class']],{result['predicted_class']:result['confidence']})
 except Exception as exc: st.error(f'Could not classify this image: {exc}')
else: st.info('Choose an image above to begin.')
