from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from src.app_utils import append_history, history_rows, image_preview_bytes, png_bytes, validate_upload, run_detection_workflow
from src.inference import load_mobilenet_checkpoint, load_yolo_model, predict_classification, predict_detection
from src.utils import PROJECT_ROOT


def image():
    return Image.new('RGB',(96,64),(30,120,180))


def test_streamlit_app_and_pages_import():
    import app
    assert app is not None
    for filename in (
        '0_Overview.py', '1_Image_Classification.py', '2_Object_Detection.py',
        '3_Model_Comparison.py', '4_YOLO_Annotation_Review.py', '5_Dataset_Explorer.py',
        '6_Prediction_History.py', '7_Reports.py', '8_Settings.py',
    ):
        assert (PROJECT_ROOT/'pages'/filename).is_file()


def test_all_navigation_routes_render_without_streamlit_exceptions():
    from streamlit.testing.v1 import AppTest
    routes = [
        'pages/0_Overview.py', 'pages/1_Image_Classification.py',
        'pages/2_Object_Detection.py', 'pages/3_Model_Comparison.py',
        'pages/4_YOLO_Annotation_Review.py', 'pages/5_Dataset_Explorer.py',
        'pages/6_Prediction_History.py', 'pages/7_Reports.py', 'pages/8_Settings.py',
    ]
    app = AppTest.from_file('app.py', default_timeout=30).run()
    assert len(app.exception) == 0
    for route in routes[1:]:
        app.switch_page(route).run()
        assert len(app.exception) == 0, f'{route}: {[exc.message for exc in app.exception]}'


def test_public_demo_overview_renders_local_review_notice(monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv('AERIALVISION_MODE', 'public_demo')
    app = AppTest.from_file('app.py', default_timeout=30).run()
    assert len(app.exception) == 0, [exc.message for exc in app.exception]
    assert any('Human Annotation Review is available only in the local application' in info.value for info in app.sidebar.info)
    assert any('Public demo mode is active' in info.value for info in app.info)


def test_checkpoint_loading_and_classification_inference():
    model=load_mobilenet_checkpoint()
    result=predict_classification(image(),model)
    assert result['predicted_class'] in ('Bird','Drone')
    assert 0 <= result['confidence'] <= 1
    assert set(result['probabilities']) == {'Bird','Drone'}
    assert sum(result['probabilities'].values()) == pytest.approx(1,abs=1e-5)


def test_yolo_load_and_prediction_records():
    model=load_yolo_model(PROJECT_ROOT/'models/yolo/phase5_yolo26n_cpu/weights/best.pt')
    result=predict_detection(image(),model,.25)
    assert isinstance(result['annotated_image'],Image.Image)
    assert all(d['class_name'] in ('Bird','drone') and 0 <= d['confidence'] <= 1 for d in result['detections'])


def test_invalid_upload_empty_detections_history_and_download():
    bad=SimpleNamespace(getvalue=lambda:b'not an image')
    with pytest.raises(ValueError): validate_upload(bad)
    state={}; append_history(state,'x.png','YOLO26n',[],[])
    assert state['prediction_history'][0]['classes']==[]
    output=png_bytes(image())
    with Image.open(BytesIO(output)) as im: assert im.format=='PNG'


def test_history_table_handles_classification_and_detection_shapes():
    state={}
    append_history(state,'bird.jpg','MobileNetV2',['Bird'],{'Bird':.97})
    append_history(state,'drone.jpg','YOLO26n',['drone'],[.88])
    rows=history_rows(state['prediction_history'])
    assert rows[0]['Confidence']=='88.0%'
    assert rows[1]['Confidence']=='97.0%'


def test_session_history_stores_a_compact_image_preview():
    image_bytes=image_preview_bytes(image())
    with Image.open(BytesIO(image_bytes)) as preview:
        assert preview.format=='JPEG'
        assert preview.size==(96,64)
    state={}
    append_history(state,'bird.jpg','MobileNetV2',['Bird'],{'Bird':.97},event_id='one',preview_image=image())
    append_history(state,'bird.jpg','MobileNetV2',['Bird'],{'Bird':.97},event_id='one',preview_image=image())
    assert len(state['prediction_history'])==1
    assert state['prediction_history'][0]['preview_jpeg']


def test_real_detection_upload_render_download_and_history():
    path=PROJECT_ROOT/'object_detection_Dataset/test/images/pic_653_jpg.rf.285709934373ca3da9c5567337a53804.jpg'
    from types import SimpleNamespace
    upload=SimpleNamespace(name=path.name,getvalue=path.read_bytes)
    model=load_yolo_model(PROJECT_ROOT/'models/yolo/phase5_yolo26n_cpu/weights/best.pt')
    state={}
    original,result=run_detection_workflow(upload,model,.25,state)
    assert original.mode=='RGB' and result['annotated_image'].size==(416,416)
    assert result['detections']
    assert all(d['class_name'] in ('Bird','drone') and 0<=d['confidence']<=1 and len(d['xyxy'])==4 for d in result['detections'])
    png=png_bytes(result['annotated_image'])
    with Image.open(BytesIO(png)) as decoded: assert decoded.format=='PNG' and decoded.size==(416,416)
    history=state['prediction_history']; assert len(history)==1 and history[0]['model']=='YOLO26n'
    run_detection_workflow(upload,model,.25,state)
    assert len(state['prediction_history'])==1  # same upload/rerun does not duplicate history


def test_detection_upload_rejects_unsupported_extension():
    from types import SimpleNamespace
    payload=BytesIO();image().save(payload,format='PNG')
    upload=SimpleNamespace(name='image.gif',getvalue=lambda:payload.getvalue())
    with pytest.raises(ValueError,match='Only JPG, JPEG, and PNG'):
        validate_upload(upload)


def test_empty_detection_renders_downloadable_png_and_history():
    import numpy as np
    from types import SimpleNamespace
    class EmptyModel:
        def predict(self,source,conf,device,verbose):
            return [SimpleNamespace(boxes=None,names={},path='blank.png',plot=lambda:np.zeros((64,96,3),dtype=np.uint8))]
    payload=BytesIO();image().save(payload,format='PNG')
    upload=SimpleNamespace(name='blank.png',getvalue=lambda:payload.getvalue())
    state={};original,result=run_detection_workflow(upload,EmptyModel(),.25,state)
    assert result['detections']==[]
    assert Image.open(BytesIO(png_bytes(result['annotated_image']))).size==(96,64)
    assert state['prediction_history'][0]['classes']==[]
