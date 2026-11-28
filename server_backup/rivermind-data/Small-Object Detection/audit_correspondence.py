import collections
import csv
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile

import numpy as np

from evaluate_baselines import ROOT

SCALES = (0, 16, 32, 64, 1e6)
OFFSETS = (0, 0.25, 0.5, 1, 1e6)


def rows(key, visible, auxiliary, label, scenario):
    boxes=np.asarray(visible).reshape((-1,4))
    if len(boxes)<2:
        return
    refs=(boxes[:,:2]+boxes[:,2:])/2
    aux=(np.asarray(auxiliary)[:,:2]+np.asarray(auxiliary)[:,2:])/2
    diff=np.linalg.norm(refs[:,None]-aux[None],axis=2)
    size=np.maximum(1e-6,(boxes[:,2:]-boxes[:,:2]).min(axis=1))
    pair_distance=np.linalg.norm(refs[:,None]-refs[None],axis=2)
    same=np.equal.outer(label,label)
    diff[~same]=np.inf
    pair_distance[~same]=np.inf
    np.fill_diagonal(pair_distance,np.inf)
    best=np.argmin(diff,axis=1)
    delta=np.linalg.norm(refs-aux,axis=1)
    for i in range(len(size)):
        if not np.isfinite(pair_distance[i].min()):
            continue
        yield {
            'scenario':scenario,'key':key,'object_index':i,
            'short_side_px':float(size[i]),'offset_px':float(delta[i]),
            'relative_offset':float(delta[i]/size[i]),
            'nearest_same_class_in_short_sides':float(pair_distance[i].min()/size[i]),
            'nearest_match_wrong':int(best[i]!=i),
        }


def kaist_cases():
    dataset=ROOT/'data'/'kaist'/'instances.jsonl'
    for line in dataset.read_text().splitlines():
        image=json.loads(line)
        if image['split'] not in {'val','test'}:
            continue
        rgb=image['visible']['boxes']
        ir=image['infrared']['boxes']
        if len(rgb)!=len(ir):
            continue
        yield from rows(image['key'],rgb,ir,np.zeros(len(rgb),dtype=int),'KAIST-'+image['split'])


def m3fd_cases():
    source=Path('/root/rivermind-fs/M3FD/M3FD_Detection.zip')
    with zipfile.ZipFile(source) as archive:
        for file in sorted(archive.namelist()):
            if not (file.startswith('Annotation/') and file.endswith('.xml')):
                continue
            tree=ET.fromstring(archive.read(file))
            dims=[int(tree.findtext('size/width')),int(tree.findtext('size/height'))]
            scale=640/max(dims)
            items=[]
            for obj in tree.findall('object'):
                b=[float(obj.findtext('bndbox/'+n)) for n in ('xmin','ymin','xmax','ymax')]
                if b[0]<b[2] and b[1]<b[3]:
                    items.append((b,obj.findtext('name')))
            if len(items)<2:continue
            coords=np.array([i[0] for i in items])*scale
            labels=np.array([i[1] for i in items])
            for offset in (0,2,4,8,12):
                # Positive x shift of one stream. Exclude boxes touching non-common field of view.
                flag=(coords[:,0]>=offset)&(coords[:,2]<=scale*dims[0]-offset)
                b=coords[flag]
                shifted=b+[offset,0,offset,0]
                yield from rows(Path(file).stem,b,shifted,labels[flag],f'M3FD-x+{offset}')


def main():
    output=ROOT/'results'/'gt-correspondence'
    output.mkdir(parents=True,exist_ok=True)
    stats=collections.defaultdict(lambda: [0,0])
    with (output/'instances.csv').open('w') as out:
        fields=['scenario','key','object_index','short_side_px','offset_px','relative_offset',
                'nearest_same_class_in_short_sides','nearest_match_wrong']
        writer=csv.DictWriter(out,fieldnames=fields)
        writer.writeheader()
        for source in (kaist_cases,m3fd_cases):
            for row in source():
                writer.writerow(row)
                a=np.searchsorted(SCALES,row['short_side_px'],side='right')-1
                b=np.searchsorted(OFFSETS,row['relative_offset'],side='right')-1
                close=row['nearest_same_class_in_short_sides']<=2
                key=(row['scenario'],int(a),int(b),bool(close))
                stats[key][0]+=1
                stats[key][1]+=row['nearest_match_wrong']
    with (output/'groups.csv').open('w') as out:
        writer=csv.writer(out)
        writer.writerow(['scenario','short_side_min','short_side_max','offset_ratio_min','offset_ratio_max',
                         'neighbor_le_two_short_sides','count','wrong_count','wrong_rate'])
        for (scenario,a,b,close),(total,wrong) in sorted(stats.items()):
            writer.writerow([scenario,SCALES[a],SCALES[a+1],OFFSETS[b],OFFSETS[b+1],int(close),total,wrong,wrong/total])
    for scenario in sorted({k[0] for k in stats}):
        count,wrong = map(sum,zip(*(v for k,v in stats.items() if k[0]==scenario)))
        print(scenario,count,wrong,round(wrong/count,5))
    print(output)


if __name__=='__main__':
    main()
