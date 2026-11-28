import collections
import concurrent.futures
import csv
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent
SOURCE = Path('/root/rivermind-fs/Cross-Spectral Correspondence Ambiguity in Crowded Small-Object Detection')
DATA = ROOT / 'data'
MODES = ('visible', 'infrared')
DRONE_CLASSES = ('car', 'truck', 'bus', 'van', 'freight car')
VAL_SEQUENCES = {'set00/V008','set01/V005','set02/V004','set03/V001','set04/V001'}


def layout(name, classes):
    root = DATA / name
    for mode in MODES:
        for kind in ('images', 'labels'):
            for split in ('train', 'val', 'test'):
                (root / mode / kind / split).mkdir(parents=True, exist_ok=True)
        cfg = {'path': str(root), 'names': list(classes)}
        cfg.update({s: f'{mode}/images/{s}' for s in ('train', 'val', 'test')})
        (root / f'{mode}.yaml').write_text(yaml.safe_dump(cfg), encoding='utf8')
    return root


def locations(root, mode, split, key, extension):
    return (root / mode / 'images' / split / (key + extension),
            root / mode / 'labels' / split / (key + '.txt'))


def kaist_labels(path):
    positive, ignore = [], []
    for line in path.read_text().splitlines()[1:]:
        if not line.strip():
            continue
        name, l, t, w, h, occ, *_ = line.split()
        x, y, w, h = map(float, (l, t, w, h))
        # AR-CNN uses one-based source positions.
        x0, y0 = max(0, x - 1), max(0, y - 1)
        x1, y1 = min(640, x - 1 + w), min(512, y - 1 + h)
        if x1 <= x0 or y1 <= y0:
            continue
        if name == 'cyclist' or (name == 'person' and occ != '2'):
            positive.append([x0, y0, x1, y1])
        else:
            ignore.append([x0, y0, x1, y1])
    return positive, ignore


def prepare_kaist():
    original = SOURCE / 'KAIST-Paired'
    root = layout('kaist', ('person',))
    paired = collections.defaultdict(dict)
    split_counts = collections.Counter()
    with (original / 'manifest.csv').open() as file:
        for row in csv.DictReader(file):
            seq = row['frame_id'].rsplit('/', 1)[0]
            split = 'test' if row['split'] == 'test' else 'val' if seq in VAL_SEQUENCES else 'train'
            key = row['frame_id'].replace('/', '_')
            mode = 'visible' if row['modality'] == 'visible' else 'infrared'
            src_image = original / row['image']
            image, label = locations(root, mode, split, key, src_image.suffix)
            if not image.exists():
                image.symlink_to(src_image)
            boxes, ignore = kaist_labels(original / row['annotation'])
            lines = [f'0 {(l+r)/1280:.8f} {(t+b)/1024:.8f} {(r-l)/640:.8f} {(b-t)/512:.8f}' for l,t,r,b in boxes]
            label.write_text('\n'.join(lines) + ('\n' if lines else ''))
            paired[(split, key)][mode] = {'boxes': boxes, 'ignore': ignore}
            split_counts[split, mode] += 1
    with (root / 'instances.jsonl').open('w') as out:
        for (split, key), views in sorted(paired.items()):
            assert set(views) == set(MODES)
            out.write(json.dumps({'split':split,'key':key,**views})+'\n')
    assert sum(split_counts.values()) == 22288
    assert all(split_counts[s, 'visible'] == split_counts[s, 'infrared'] > 0 for s in ('train','val','test'))
    print('KAIST pairs', {s:split_counts[s,'visible'] for s in ('train','val','test')}, flush=True)


def drone_labels(payload):
    root = ET.fromstring(payload)
    coords = np.array([[0,0],[640,0],[640,512],[0,512]], dtype=np.float32)
    output = []
    counters = collections.Counter()
    for obj in root.findall('object'):
        name = obj.findtext('name', '').strip().lower()
        name = 'freight car' if name in {'feright car','feright_car','freight_car','freightcar'} else name
        if name not in DRONE_CLASSES:
            counters['unknown:'+name] += 1
            continue
        poly = obj.find('polygon')
        bbox = obj.find('bndbox')
        if poly is not None:
            result = [[float(poly.findtext(f'x{i}')), float(poly.findtext(f'y{i}'))] for i in range(1,5)]
        elif bbox is not None:
            l,t,r,b = [float(bbox.findtext(k)) for k in ('xmin','ymin','xmax','ymax')]
            result = [[l,t],[r,t],[r,b],[l,b]]
            counters['axis_aligned_source'] += 1
        else:
            counters['no_box'] += 1
            continue
        points = np.asarray(result,dtype=np.float32) - 100.0
        if len(np.unique(points,axis=0)) != 4:
            counters['degenerate'] += 1
            continue
        hull = cv2.convexHull(points).reshape(-1,2)
        if len(hull) != 4:
            counters['degenerate'] += 1
            continue
        if (hull < 0).any() or (hull > [640,512]).any():
            area, intersection = cv2.intersectConvexConvex(hull,coords)
            if area <= 0 or intersection is None:
                counters['outside_crop'] += 1
                continue
            hull = cv2.boxPoints(cv2.minAreaRect(intersection))
            hull = np.clip(hull, [0,0], [640,512]).astype(np.float32)
            counters['clipped'] += 1
        if cv2.contourArea(hull)<1:
            counters['degenerate'] += 1
            continue
        output.append((DRONE_CLASSES.index(name),hull,obj.findtext('id')))
    return output,counters


def prepare_drone():
    cv2.setNumThreads(1)
    root = layout('dronevehicle', DRONE_CLASSES)
    audit = {}
    for split in ('val','train','test'):
        totals = collections.Counter()
        with zipfile.ZipFile(SOURCE / f'{split}.zip') as archive:
            groups = {}
            for path in archive.namelist():
                parts = path.split('/')
                if len(parts) != 3 or '.' not in parts[2]:
                    continue
                key, extension = os.path.splitext(parts[2])
                groups.setdefault(key,{})[parts[1],extension.lower()] = path
            def convert(row):
                key,files = row
                paired = {}
                for mode,flag in zip(MODES,('', 'r')):
                    image,label = locations(root,mode,split,key,'.png')
                    if not image.exists():
                        im = cv2.imdecode(np.frombuffer(archive.read(files[split+'img'+flag,'.jpg']),dtype=np.uint8),cv2.IMREAD_COLOR)
                        if im is None:
                            raise ValueError(files[split+'img'+flag,'.jpg'])
                        if im.shape[:2] != (712,840):
                            raise ValueError(f'{split}/{key}: {im.shape}')
                        tmp = image.with_suffix(f'.{os.getpid()}.tmp.png')
                        if not cv2.imwrite(str(tmp),im[100:612,100:740],[cv2.IMWRITE_PNG_COMPRESSION,1]):
                            raise IOError(tmp)
                        tmp.replace(image)
                    objs,counts = drone_labels(archive.read(files[split+'label'+flag,'.xml']))
                    lines = []
                    boxes = []
                    for cls,poly,oid in objs:
                        scale = poly / [640,512]
                        lines.append(str(cls)+' '+' '.join(f'{x:.8f}' for x in scale.ravel()))
                        boxes.append({'category':cls,'poly':poly.tolist(),'source_id':oid})
                    label.write_text('\n'.join(lines)+('\n' if lines else ''))
                    paired[mode] = {'boxes':boxes,'conversion':dict(counts)}
                return {'split':split,'key':key,**paired}
            with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool, (root / f'{split}.jsonl').open('w') as index:
                for i,row in enumerate(pool.map(convert,sorted(groups.items())),1):
                    for mode in MODES:
                        totals.update({f'{mode}:{k}':v for k,v in row[mode]['conversion'].items()})
                        totals[f'{mode}:boxes'] += len(row[mode]['boxes'])
                    index.write(json.dumps(row,separators=(',',':'))+'\n')
                    if i%2000==0:print('DroneVehicle',split,i,len(groups),flush=True)
            assert len(groups) == {'train':17990,'val':1469,'test':8980}[split]
            audit[split]={'pairs':len(groups),**totals}
            print('DroneVehicle',split,audit[split],flush=True)
    (root / 'audit.json').write_text(json.dumps(audit,indent=2)+'\n')


if __name__ == '__main__':
    prepare_kaist()
    prepare_drone()
