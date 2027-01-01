"""Video entry point shipped in every CPU package. Paths are relative to the caller."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import cv2

ROOT = Path(__file__).resolve().parent
NAME = (ROOT / "model.txt").read_text().strip()


def native(video, dest, mode):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise OSError(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 60
    if os.name == 'nt':
        exe = ROOT / 'win64/lite_cli.exe'
        if NAME == 'Lite120' and mode != 'fp32':
            # Keep quantized CPU kernels on the x64 AVX2 baseline.
            os.environ['ONEDNN_MAX_CPU_ISA'] = 'AVX2'
            os.environ['DNNL_MAX_CPU_ISA'] = 'AVX2'
    else:
        import openvino
        exe = ROOT / 'linux/lite_cli'
        exe.chmod(exe.stat().st_mode | 0o100)
        libs = Path(openvino.__file__).parent / 'libs'
        os.environ['LD_LIBRARY_PATH'] = os.pathsep.join(filter(None, [str(libs), os.getenv('LD_LIBRARY_PATH')]))
    args = [str(exe), '1440', '1080', str(fps)]
    args += [mode, '4', '3'] if NAME == 'Lite120' else ['4']
    count = 0
    with dest.open('xb') as out, subprocess.Popen(args, stdout=out, stdin=subprocess.PIPE) as proc:
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if frame.shape[:2] == (2160, 3840):
                    frame = cv2.resize(frame[:,480:3360], (1440,1080), interpolation=cv2.INTER_AREA)
                if frame.shape[:2] != (1080,1440):
                    raise ValueError('Expected 3840x2160 or 1440x1080')
                proc.stdin.write(frame.tobytes())
                count += 1
        except BrokenPipeError as exc:
            raise RuntimeError(f'Native exit 0x{proc.wait():08x} after {count} frames') from exc
        finally:
            cap.release()
            proc.stdin.close()
        if proc.wait() or not count:
            raise RuntimeError('Native inference failed or input is empty')


def get_predictor():
    if NAME == 'ArmorVision':
        sys.path.insert(0, str(ROOT/'scripts'))
        from predict import ArmorPredictor
        return ArmorPredictor(device='cpu').predict
    if NAME == 'Armor-P2':
        from onnx_detector import Detector
        model = Detector('armor.onnx', .36, .45, 'cpu')
        def boxes(frame):
            return [dict(bbox_xyxy=row[:4],score=row[4],color=['red','blue'][int(row[5])])
                    for row in model(frame)]
        return boxes
    import infer
    from PIL import Image
    @infer.torch.inference_mode()
    def dual(frame):
        h,w = frame.shape[:2]
        x,y = round(w*300/3840), round(h*680/2160)
        roi = frame[y:round(h*2060/2160),x:round(w*3540/3840)]
        result = infer.model.predict(roi, imgsz=640, conf=.25, device='cpu', verbose=False)[0]
        rows = []
        if len(result.boxes):
            for box,q in zip(result.boxes,result.keypoints.xy.cpu().numpy()):
                if not cv2.isContourConvex(q) or cv2.contourArea(q)<64:
                    continue
                crop = cv2.cvtColor(infer.warp(roi,q),cv2.COLOR_BGR2RGB)
                p = infer.net(infer.transform(Image.fromarray(crop))[None]).softmax(1)[0]
                rows.append(dict(color=result.names[int(box.cls.item())],corners=(q+[x,y]).tolist(),
                                 digit=int('1347'[int(p.argmax())]),digit_score=float(p.max())))
        return rows
    return dual


def main():
    parser=argparse.ArgumentParser(description=NAME)
    parser.add_argument('video',type=Path)
    parser.add_argument('output',type=Path)
    if NAME=='Fast10':
        parser.add_argument('--model',choices='Dual1 Dual2 Dual3 V2ORT V21 V3B V31 V32 S Lite'.split(),default='Lite')
        parser.add_argument('--p95',action='store_true')
    modes={'Lite120':['hybrid','int8','fp32'],'K10-Lite':['fast','edge','pure'],
           'K10-OpenVINO':['compact','split']}
    if NAME in modes:
        parser.add_argument('--mode',choices=modes[NAME],default=modes[NAME][0])
    args=parser.parse_args()
    src,dst=args.video.resolve(),args.output.resolve()
    if not src.is_file():
        parser.error('Video not found')
    if dst.exists():
        parser.error('Choose a new output path')
    os.chdir(ROOT)
    os.environ.update(YOLO_OFFLINE='true',CUDA_VISIBLE_DEVICES='-1')
    os.environ.setdefault('OMP_NUM_THREADS','4')
    if NAME in ['Lite120','V22-Lite-OpenVINO']:
        native(src,dst,getattr(args,'mode','fp32'))
    elif NAME.startswith('Dual-') or NAME in ('ArmorVision','Armor-P2'):
        predict=get_predictor()
        cap=cv2.VideoCapture(str(src))
        with dst.open('x',encoding='utf8') as out:
            n=0
            while True:
                ok,frame=cap.read()
                if not ok:
                    break
                print(json.dumps(dict(frame=n,detections=predict(frame)),allow_nan=False),file=out)
                n+=1
        cap.release()
        if not n:
            raise ValueError('No decoded video frames')
    else:
        script=(ROOT/'entry.txt').read_text().strip()
        extra=[]
        if NAME=='Fast10':
            if args.p95 and args.model in ('Lite','S'):
                parser.error('P95 does not support Lite or S')
            extra=[args.model]+(['--p95'] if args.p95 else [])
        if NAME=='K10-Lite':
            extra=['--mode',args.mode]
        if NAME=='K10-OpenVINO':
            extra=['split' if args.mode=='split' else 'gpu']
        subprocess.run([sys.executable,script,str(src),str(dst),*extra],check=True)
    if not dst.stat().st_size:
        raise RuntimeError('No results')


if __name__=='__main__':
    main()
