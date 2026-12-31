from sim import *
sys.path[:0]=[str(d/'deps'),str(root/'liteov/pkg')]
os.environ['NNCF_DISABLE_TELEMETRY']='1'
os.environ['OPENVINO_TELEMETRY_DISABLED']='1'
import openvino as ov,nncf
from collections import Counter
cv2.setNumThreads(2)
c=ov.Core()
l=link(True)
def det(p):
    a=simulate(load(p));x=np.empty((1,3,432,576),'f')
    l.prep(a.ctypes.data,1440,1080,4320,x.ctypes.data)
    return x
def digit(p):
    return cv2.resize(load(p,0),(48,48),interpolation=cv2.INTER_AREA).astype('f')[None,None]
for name,glob,op in [('Lite','images/train/*.jpg',det),('tiny','digits/train/*/*.jpg',digit)]:
    files=sorted((root.parent/'dual/v1').glob(glob))
    assert files and all(int(p.name[:2]) not in ids for p in files)
    print(name,len(files),nncf.__version__,ov.__version__,flush=True)
    target=d/(name+'.xml')
    if not target.exists():
        model=c.read_model(str(models/(name+'.onnx')))
        if name=='tiny':model.reshape([1,1,48,48])
        q=nncf.quantize(model,nncf.Dataset(files,op),subset_size=len(files),preset=nncf.QuantizationPreset.MIXED,target_device=nncf.TargetDevice.CPU,fast_bias_correction=True)
        ov.save_model(q,target,compress_to_fp16=False)
    comp=c.compile_model(str(target),'CPU',{'INFERENCE_PRECISION_HINT':'f32','INFERENCE_NUM_THREADS':4})
    comp([op(files[0])])
    count=Counter()
    for node in comp.get_runtime_model().get_ops():
        info=node.get_rt_info()
        if 'layerType' in info and 'runtimePrecision' in info:
            count[info['layerType'].value,info['runtimePrecision'].value]+=1
    print(name,count,flush=True)
    assert any('Convolution' in a and b in ['u8','i8'] for a,b in count)
    del node,info,comp
    if 'q' in globals():del q,model
del c
import gc
gc.collect()
print('verified')
