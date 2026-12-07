from pathlib import Path
import json
import streamlit as st
from src.utils import PROJECT_ROOT

st.set_page_config(page_title='Aerial Vision Studio',page_icon='🛰️',layout='wide',initial_sidebar_state='expanded')
st.markdown('''<style>
:root{--navy:#10243a;--teal:#0d9488;--sky:#e9f4f5}
[data-testid="stAppViewContainer"]{background:linear-gradient(150deg,#f5f9fc 0%,#edf5f5 100%)}
[data-testid="stSidebar"]{background:#10243a;color:white}
.hero{padding:2.2rem;border-radius:20px;background:linear-gradient(120deg,#10243a,#176b73);color:white;margin:.5rem 0 1.5rem}
.hero h1{font-size:2.5rem;margin:0}.hero p{font-size:1.08rem;opacity:.9}
.card{background:white;border:1px solid #dce7ed;border-radius:16px;padding:1.2rem;height:100%;box-shadow:0 5px 18px #15314a0d}
.badge{display:inline-block;background:#d9f2ef;color:#086a63;padding:.25rem .7rem;border-radius:99px;font-size:.85rem;font-weight:600}
</style>''',unsafe_allow_html=True)
st.sidebar.markdown('## 🛰️ Aerial Vision')
st.sidebar.caption('Bird and drone analysis • CPU inference')
st.markdown('<div class="hero"><span class="badge">COMPUTER VISION DASHBOARD</span><h1>Aerial Object Classification & Detection</h1><p>Classify aerial images and locate birds or drones with trained deep-learning models.</p></div>',unsafe_allow_html=True)
st.subheader('Choose a workspace')
a,b,c=st.columns(3)
for col,icon,title,desc,path in [
 (a,'🖼️','Image classification','MobileNetV2 predicts Bird or Drone with class probabilities.','pages/1_Image_Classification.py'),
 (b,'🎯','Object detection','YOLO26n draws boxes and scores each detected object.','pages/2_Object_Detection.py'),
 (c,'📊','Model comparison','Review measured results from the three project models.','pages/3_Model_Comparison.py')]:
 with col:
  st.markdown(f'<div class="card"><h2>{icon} {title}</h2><p>{desc}</p></div>',unsafe_allow_html=True)
  st.page_link(path,label=f'Open {title}',icon=icon)
st.divider()
x,y=st.columns([1.5,1])
with x:
 st.subheader('How to use')
 st.markdown('1. Choose **Image Classification** or **Object Detection** in the sidebar.\n2. Upload a JPG, JPEG, or PNG image.\n3. Review the result, confidence, and (for detection) annotated image.\n4. Use **Model Comparison** to review held-out evaluation results.')
 st.info('Images are processed locally by the models. They are not sent to an external service.')
with y:
 st.subheader('Available models')
 st.markdown('- **MobileNetV2** — binary classification\n- **YOLO26n** — Bird/Drone object detection\n- **Custom CNN** — classification benchmark')
 st.caption('Detection metrics are provisional while 81 empty labels remain under review.')
