from train import ArmorFCN,ROOT,BASE,torch
from torchvision import models
import onnx
f=ArmorFCN()
f.load_state_dict(torch.load(ROOT/'best.pt',map_location='cpu',weights_only=True)['model'])
d=models.mobilenet_v3_small(num_classes=4)
d.load_state_dict(torch.load(BASE/'digits_best.pth',map_location='cpu',weights_only=True))
for name,m,shape in [('armor',f,(1,3,416,960)),('digit',d,(2,3,96,96))]:
    axes={'x':{0:'n'},'y':{0:'n'}} if name=='digit' else None
    torch.onnx.export(m.eval(),torch.randn(shape),name+'.onnx',input_names=['x'],output_names=['y'],dynamic_axes=axes,opset_version=17,dynamo=False)
    onnx.checker.check_model(name+'.onnx')
