"""Assemble standalone platform packages from checksummed public releases."""
from pathlib import Path
import hashlib
import os
import re
import shutil
import sys
import time
import urllib.request
import zipfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
WIN = sys.platform == 'win32'
PLATFORM = 'Windows-x64' if WIN else 'Ubuntu-22.04-x64'
BASE = 'https://github.com/wwj-nuaa/armor-vision-training/releases/download/'
NATIVE = {'Lite120','V22-Lite-OpenVINO'}


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def sources():
    for tag, lock in [('models-v1',HERE/'base.sha256'),('models-v2',REPO/'reports/SHA256SUMS.txt')]:
        for line in lock.read_text().splitlines():
            sha, filename = line.split()
            if filename in ('Training-Extras.zip','K10-Checkpoints.zip'):
                continue
            yield tag, filename, sha


def fetch(tag,filename,sha,cache):
    cache.mkdir(exist_ok=True,parents=True)
    path=cache/filename
    if not path.exists():
        for i in range(4):
            try:
                with urllib.request.urlopen(BASE+tag+'/'+filename,timeout=180) as resp:
                    path.write_bytes(resp.read())
                if digest(path)==sha:
                    break
            except OSError:
                if i==3:
                    raise
            time.sleep(3)
    if digest(path)!=sha:
        raise ValueError('Checksum mismatch: '+filename)
    return path


def dependencies(name):
    packages=['numpy==2.3.5','opencv-python==4.13.0.92']
    if name.startswith('Dual-') or name=='ArmorVision':
        packages += ['torch==2.10.0','torchvision==0.25.0','ultralytics==8.4.178','pillow']
    else:
        packages += ['onnxruntime==1.29.0','scipy','pillow']
    if name=='Fast10' or (name.startswith('K10-') and name!='K10-ONNX') or (not WIN and name in NATIVE):
        packages.append('openvino==2026.5.1')
    return packages


def patch_source(name,filename,src):
    # The original K10 code had mandatory Intel GPU selection and FP16 hints.
    if name.startswith('K10-'):
        src=re.sub(r"gpu=next\(d for d in core.available_devices[^\n]+","gpu='CPU'",src)
        src=src.replace("'INFERENCE_PRECISION_HINT':prec","'INFERENCE_PRECISION_HINT':'f32'")
        src=src.replace("prec='f16'","prec='f32'")
        src=src.replace("assert 'Intel' in m.get_property('GPU.0','FULL_DEVICE_NAME')",'')
        src=src.replace("'GPU.0'","'CPU'")
        src=re.sub(r"sys.path.append\(str\(.*?liteov/pkg'\)\)",'',src)
    if name=='Fast10':
        src=src.replace(",'ENABLE_HYPER_THREADING':False,'SCHEDULING_CORE_TYPE':'PCORE_ONLY'",'')
        if not WIN:
            for lib in ['area','plane','native']:
                src=src.replace(lib+'.dll','lib'+lib+'.so')
    return src


def manual(name):
    fmt='输出 JSONL，每帧一行。请使用新文件名。'
    if name in NATIVE:
        fmt+=' 输入为 1440×1080，或 3840×2160 居中裁成 4:3 后缩放。targets 每项为颜色 0 红 1 蓝、四个角点的八个坐标、数字、跟踪编号与证据占比。坐标相对 1440×1080。'
        if name=='Lite120':
            fmt+=' 末尾可选 --mode hybrid、--mode fp32 或 --mode int8，默认 hybrid。'
    elif name.startswith('K10-'):
        fmt+=' results 的坐标相对 1620×690，恢复 4K 原图坐标用 (2x+300, 2y+680)。角度和距离依赖实测标定，单文件图可能固化相机参数。此包使用 CPU，不需要 Intel 核显。'
        if name=='K10-Lite':
            fmt+=' 末尾可选 --mode fast、--mode edge 或 --mode pure。'
        if name=='K10-OpenVINO':
            fmt+=' 默认 --mode compact，另可用 --mode split。内部 gpu 是旧版整图模式的名称，此包实际使用 CPU。'
    elif name=='Fast10':
        fmt+=' 末尾加 --model Lite（默认）、S、Dual1、Dual2、Dual3、V2ORT、V21、V3B、V31 或 V32。除 Lite 和 S 外还可加 --p95。results 内前三项为颜色（0 红 1 蓝）、四角点和号码。原图坐标需加 (300,680)。'
    elif name=='Armor-P2':
        fmt+=' 使用 ONNX 权重。detections 含原图框、颜色和置信度，不输出数字。'
    else:
        fmt+=' detections 中坐标相对原图，颜色为 red 或 blue。数字仅支持 1、3、4、7。'
    if WIN:
        setup='py -3.11 -m venv .venv\n.\\.venv\\Scripts\\python.exe'
        py='.\\.venv\\Scripts\\python.exe'
        system='Windows x64，建议安装 VC++ 2015–2022 x64 运行库（含 OpenMP）。在 PowerShell 中运行。'
    else:
        setup='python3.11 -m venv .venv\n.venv/bin/python'
        py='.venv/bin/python'
        system='Ubuntu 22.04 x86_64。先准备 Python 3.11 及 venv。系统依赖可用 sudo apt-get install libgl1 libglib2.0-0 libgomp1 libsm6 libxext6 libxrender1 安装。'
    if name in NATIVE or name=='Fast10':
        system+=' 处理器需要 AVX2。'
    torch=' -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cpu\n'+py if 'torch==2.10.0' in dependencies(name) else ''
    return f"""# {name} · {PLATFORM}

{system} 这个 CPU 运行包包含权重，首次安装 Python 依赖需要联网。解压后在目录内执行，保留所有子目录。

~~~shell
{setup}{torch} -m pip install -r requirements.txt
{py} run_model.py input.mp4 results.jsonl
~~~

将 input.mp4 换成自己的 3840×2160 视频。{fmt}

可用同一解释器执行 run_model.py --help 查看参数。只加载可信来源的权重。运行环境与抽测范围见[跨平台报告](https://github.com/wwj-nuaa/armor-vision-training/blob/main/reports/platforms.md)。
"""


def build(tag,filename,sha,cache,dest,native):
    path=fetch(tag,filename,sha,cache)
    name=path.stem.removesuffix('-win64')
    files={}
    with zipfile.ZipFile(path) as archive:
        for f in archive.namelist():
            if f.endswith('/') or f.endswith(('.md','.cmd')) or f=='requirements.txt':
                continue
            if not WIN and f.endswith(('.exe','.lib','.dll')):
                continue
            if name in NATIVE and not WIN:
                if not f.endswith(('.onnx','.xml','.bin')) and 'licenses/' not in f:
                    continue
                f2=f.replace('win64/','linux/')
            else:
                f2=f
            if name=='Armor-P2' and f in ('best.pt','predict.py','settings.json'):
                continue
            if name=='ArmorVision' and f.endswith('predict.py'):
                # The package reads frames directly with OpenCV.
                pass
            b=archive.read(f)
            if f.endswith('.py'):
                b=patch_source(name,f,b.decode('utf-8-sig')).encode()
            files[f2]=b
        if name.startswith('ArmorFCN'):
            entry=re.search(r'python (\S+\.py) input.mp4',archive.read('README.md').decode())[1]
        elif name.startswith('K10-'):
            entry={'K10-ONNX':'video_cli.py','K10-OpenVINO':'video_cli.py','K10-Lite':'run_video.py'}.get(name,'run.py')
        elif name=='Fast10':
            entry='run_fast.py'
        else:
            entry=''
    if entry:
        assert entry in files
        files['entry.txt']=entry.encode()
    if not WIN and name in NATIVE:
        files['linux/lite_cli']=(native/('lite120' if name=='Lite120' else 'liteov')).read_bytes()
    if not WIN and name=='Fast10':
        for folder,lib in [('fast10','area'),('fast10','plane'),('p95','native')]:
            f='lib'+lib+'.so'
            files[folder+'/'+f]=(native/f).read_bytes()
    files['README.md']=manual(name).encode()
    files['requirements.txt']=('\n'.join(dependencies(name))+'\n').encode()
    files['run_model.py']=(HERE/'run_model.py').read_text().encode()
    files['model.txt']=name.encode()
    target=dest/(name+'-'+PLATFORM+'.zip')
    with zipfile.ZipFile(target,'w') as z:
        for f,b in sorted(files.items()):
            item=zipfile.ZipInfo(f)
            item.create_system=3
            item.external_attr=(0o100755 if f=='linux/lite_cli' else 0o100644)<<16
            z.writestr(item,b,compress_type=zipfile.ZIP_DEFLATED,compresslevel=3)
    return target


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--cache',type=Path,default=Path('downloads'))
    parser.add_argument('--dest',type=Path,default=Path('packages'))
    parser.add_argument('--native',type=Path,default=Path('native'))
    opt=parser.parse_args()
    opt.dest.mkdir(parents=True,exist_ok=True)
    for source in sources():
        print(build(*source,opt.cache,opt.dest,opt.native),flush=True)
