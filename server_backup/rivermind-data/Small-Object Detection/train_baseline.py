import argparse
import os
from pathlib import Path
import sys
import tempfile

import yaml

ROOT = Path(__file__).resolve().parent
UPSTREAM = ROOT / 'upstream' / 'YOLOv11-RGBT'
sys.path.insert(0, str(UPSTREAM))
sys.path.insert(0, str(ROOT / '.runtime' / 'deps'))
os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT / '.runtime'))
os.environ.setdefault('NO_ALBUMENTATIONS_UPDATE', '1')
os.environ.setdefault('YOLO_AUTOINSTALL', 'false')

from ultralytics import YOLO


def config(domain, mode):
    obb = domain == 'dronevehicle'
    suffix = '-obb' if obb else ''
    folder = UPSTREAM / 'ultralytics' / 'cfg' / 'models'
    source = (folder / '11-RGBT' / f'yolo11-RGBT-midfusion{suffix}.yaml'
              if mode == 'dual' else folder / '11' / f'yolo11{suffix}.yaml')
    options = yaml.safe_load(source.read_text())
    options['scale'] = 'n'
    if mode != 'dual':
        options['ch'] = 3
    path = ROOT / 'configs' / f'{domain}-{mode}.yaml'
    path.parent.mkdir(exist_ok=True)
    path.write_text(yaml.safe_dump(options, sort_keys=False))
    return path


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument('dataset', choices=['kaist','dronevehicle'])
    parser.add_argument('mode', choices=['rgb','tir','dual'])
    parser.add_argument('--device', default='0')
    parser.add_argument('--epochs', type=int, default=150)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--size', type=int, default=640)
    parser.add_argument('--seed', type=int, default=27)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--resume', action='store_true')
    args=parser.parse_args()
    view='infrared' if args.mode=='tir' else 'visible'
    data=ROOT/'data'/args.dataset/f'{view}.yaml'
    run_name=f'{args.dataset}-{args.mode}-seed{args.seed}'
    run_root=ROOT/'runs'
    ckpt=run_root/run_name/'weights'/'last.pt'
    if args.resume and ckpt.is_file():
        YOLO(str(ckpt)).train(resume=True,device=args.device)
        return
    source=config(args.dataset,args.mode)
    kwargs=dict(data=str(data),name=run_name,project=str(run_root),
        device=args.device,epochs=args.epochs,batch=args.batch,workers=args.workers,
        imgsz=args.size,seed=args.seed,pretrained=False,optimizer='AdamW',lr0=0.001,
        deterministic=True,amp=False,patience=0,plots=False,fliplr=0.0,flipud=0.0,
        hsv_h=0.0,hsv_s=0.0,hsv_v=0.0,mosaic=0.0,mixup=0.0,
        translate=0.0,scale=0.0,degrees=0.0,auto_augment=None,
        channels=4 if args.mode=='dual' else 3,
        use_simotm='RGBT' if args.mode=='dual' else 'BGR', save=True)
    if args.smoke:
        options=yaml.safe_load(data.read_text())
        # The first complete validation pairs also exercise the native OBB reader.
        files=sorted((Path(options['path'])/options['val']).glob('*.*'))[:8]
        if len(files)!=8:
            raise RuntimeError(f'Expected eight available validation images for smoke: {data}')
        with tempfile.TemporaryDirectory(prefix='rgbt-smoke-') as directory:
            scratch=Path(directory)
            samples=scratch/'images.txt'
            samples.write_text('\n'.join(map(str,files))+'\n')
            options.update(train=str(samples),val=str(samples))
            split_cfg=scratch/'split.yaml'
            split_cfg.write_text(yaml.safe_dump(options))
            kwargs.update(data=str(split_cfg),project=str(scratch/'run'),device='cpu',
                epochs=1,imgsz=128,batch=2,workers=0,save=False,verbose=False)
            YOLO(str(source)).train(**kwargs)
        return
    YOLO(str(source)).train(**kwargs)


if __name__=='__main__':
    run()
