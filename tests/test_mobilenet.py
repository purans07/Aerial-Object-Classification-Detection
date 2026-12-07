from pathlib import Path
import pytest

def test_mobilenet_forward_cpu_and_mapping():
    torch=pytest.importorskip('torch'); pytest.importorskip('torchvision')
    from src.mobilenet_model import MobileNetV2Classifier,CLASS_TO_INDEX
    model=MobileNetV2Classifier(pretrained=False,freeze_features=True).cpu().eval()
    with torch.inference_mode(): out=model(torch.rand(1,3,224,224))
    assert out.shape==(1,2) and CLASS_TO_INDEX=={'bird':0,'drone':1}

def test_prediction_and_invalid_image(tmp_path):
    torch=pytest.importorskip('torch'); pytest.importorskip('torchvision')
    from PIL import Image
    from src.mobilenet_model import MobileNetV2Classifier,predict_mobilenet
    model=MobileNetV2Classifier(pretrained=False)
    p=tmp_path/'m.pth';torch.save({'state_dict':model.state_dict()},p)
    im=tmp_path/'i.jpg';Image.new('RGB',(32,32)).save(im)
    result=predict_mobilenet(im,p)
    assert result['predicted_class'] in ('Bird','Drone')
    assert 0<=result['confidence_percent']<=100
    assert abs(sum(result['probabilities_percent'].values())-100)<1e-4
    with pytest.raises(ValueError):predict_mobilenet(tmp_path/'broken.jpg',p)
