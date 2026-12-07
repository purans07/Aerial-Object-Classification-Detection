import streamlit as st
from src.app_utils import run_detection_workflow, png_bytes, history_rows
from src.inference import load_yolo_model
from src.utils import PROJECT_ROOT

st.set_page_config(page_title='Object Detection',page_icon='🎯',layout='wide')
st.title('🎯 YOLO26n Object Detection')
st.write('Detects Bird and Drone objects with bounding boxes, class names, and confidence scores.')
@st.cache_resource(show_spinner='Loading YOLO26n on CPU…')
def get_model(): return load_yolo_model(PROJECT_ROOT/'models/yolo/phase5_yolo26n_cpu/weights/best.pt')
file=st.file_uploader('Choose an aerial image',type=['jpg','jpeg','png'],key='detection_upload')
confidence=st.slider('Confidence threshold',0.05,0.95,0.25,0.05)
if file:
 try:
  with st.spinner('Detecting objects…'):
   image,result=run_detection_workflow(file,get_model(),confidence,st.session_state)
  left,right=st.columns(2)
  with left: st.image(image,caption='Original image',use_container_width=True)
  with right: st.image(result['annotated_image'],caption='YOLO26n detections',use_container_width=True)
  detections=result['detections']; birds=sum(x['class_name'].lower()=='bird' for x in detections); drones=sum(x['class_name'].lower()=='drone' for x in detections)
  c1,c2,c3=st.columns(3)
  c1.metric('Total detections',len(detections));c2.metric('Birds',birds);c3.metric('Drones',drones)
  if detections:
   st.subheader('Detection details')
   st.dataframe([{'Class':d['class_name'],'Confidence':f"{d['confidence']:.1%}",'Box (x1,y1,x2,y2)':', '.join(f'{v:.0f}' for v in d['xyxy'])} for d in detections],use_container_width=True,hide_index=True)
  else: st.info('No detections met this confidence threshold. Try a lower threshold.')
  st.download_button('Download annotated image',png_bytes(result['annotated_image']),file_name='aerial_detections.png',mime='image/png')
  st.caption('Detection performance is provisional because 81 empty labels remain under review.')
 except Exception as exc: st.error(f'Could not process this image: {exc}')
else: st.info('Choose an image above to begin.')

history=st.session_state.get('prediction_history',[])
if history:
 with st.expander('Session prediction history'):
  st.dataframe(history_rows(history),use_container_width=True,hide_index=True)
