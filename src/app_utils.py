"""Reusable Streamlit UI helpers, history, and safe image handling."""
from datetime import datetime, timezone
from io import BytesIO
from PIL import Image
import hashlib

MAX_UPLOAD_BYTES=15*1024*1024

def validate_upload(uploaded_file):
    name=getattr(uploaded_file,'name','')
    if name and name.rsplit('.',1)[-1].lower() not in {'jpg','jpeg','png'}:
        raise ValueError('Only JPG, JPEG, and PNG images are supported.')
    data=uploaded_file.getvalue()
    if len(data)>MAX_UPLOAD_BYTES: raise ValueError('Please upload an image smaller than 15 MB.')
    from src.inference import upload_to_pil
    return upload_to_pil(data)

def image_preview_bytes(image, max_dimension=480):
    """Return a compact local session thumbnail without retaining upload bytes."""
    preview = image.convert('RGB').copy()
    preview.thumbnail((max_dimension, max_dimension))
    buffer = BytesIO()
    preview.save(buffer, format='JPEG', quality=76, optimize=True)
    return buffer.getvalue()

def append_history(state, filename, model, classes, confidences, event_id=None, preview_image=None):
    history=state.setdefault('prediction_history',[])
    if event_id is not None and state.get('_last_prediction_event') == event_id:
        if preview_image is not None and history:
            history[0]['preview_jpeg'] = image_preview_bytes(preview_image)
        return history
    history.insert(0,{'timestamp':datetime.now(timezone.utc).astimezone().strftime('%Y-%m-%d %H:%M:%S %Z'),
                      'filename':filename,'model':model,'classes':classes,'confidence':confidences,
                      'event_id':event_id})
    if preview_image is not None:
        history[0]['preview_jpeg'] = image_preview_bytes(preview_image)
    if event_id is not None: state['_last_prediction_event']=event_id
    del history[50:]
    return history

def history_rows(history):
    """Format mixed classification/detection events for the Streamlit table."""
    rows=[]
    for item in history:
        confidences=item.get('confidence') or []
        if isinstance(confidences,dict): confidences=confidences.values()
        elif isinstance(confidences,(int,float)): confidences=[confidences]
        rows.append({'Time':item.get('timestamp',''),'Image':item.get('filename',''),
                     'Model':item.get('model',''),'Classes':', '.join(item.get('classes',[])) or 'No detections',
                     'Confidence':', '.join(f'{float(score):.1%}' for score in confidences)})
    return rows

def uploaded_image_event_id(uploaded_file, model, confidence=None):
    digest=hashlib.sha256(uploaded_file.getvalue()).hexdigest()
    return f'{model}:{getattr(uploaded_file,"name","")}:{digest}:{confidence}'

def run_detection_workflow(uploaded_file, model, confidence, session_state):
    """Validate an upload, detect objects, and append one session history event."""
    image=validate_upload(uploaded_file)
    from src.inference import predict_detection
    result=predict_detection(image,model,confidence)
    detections=result['detections']
    classes=[d['class_name'] for d in detections]
    scores=[float(d['confidence']) for d in detections]
    event_id=uploaded_image_event_id(uploaded_file,'YOLO26n',float(confidence))
    append_history(session_state,uploaded_file.name,'YOLO26n',classes,scores,event_id=event_id,
                   preview_image=result['annotated_image'])
    return image,result

def png_bytes(image: Image.Image) -> bytes:
    buffer=BytesIO(); image.convert('RGB').save(buffer,format='PNG'); return buffer.getvalue()
