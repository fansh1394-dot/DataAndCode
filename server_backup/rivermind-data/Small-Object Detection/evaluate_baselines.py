import argparse
import collections
import json
import math
import os
from pathlib import Path
import re
import tempfile

import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from train_baseline import ROOT, YOLO
from local_alignment import aligned_predictions


def ground_truth(dataset, split):
    path = ROOT / 'data' / dataset / ('instances.jsonl' if dataset == 'kaist' else f'{split}.jsonl')
    out = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if row['split'] != split:
            continue
        views = {}
        for mode in ('visible', 'infrared'):
            if dataset == 'kaist':
                views[mode] = [{'category_id': 1, 'bbox': [l,t,r-l,b-t]} for l,t,r,b in row[mode]['boxes']]
            else:
                views[mode] = [{'category_id': q['category']+1, 'poly': sum(q['poly'],[])} for q in row[mode]['boxes']]
        out[row['key']] = views
    return out


def overlap(a,b):
    if 'poly' in a:
        ac = cv2.convexHull(np.array(a['poly'],np.float32).reshape(4,2))
        bc = cv2.convexHull(np.array(b['poly'],np.float32).reshape(4,2))
        ar = cv2.contourArea(ac)
        br = cv2.contourArea(bc)
        i, _ = cv2.intersectConvexConvex(ac,bc)
        return max(0.0,i) / max(ar+br-i,1e-9)
    ax,ay,aw,ah=a['bbox']
    bx,by,bw,bh=b['bbox']
    inter=max(0,min(ax+aw,bx+bw)-max(ax,bx))*max(0,min(ay+ah,by+bh)-max(ay,by))
    return inter/max(aw*ah+bw*bh-inter,1e-9)


def read_predictions(path,dataset):
    out=collections.defaultdict(list)
    for record in json.loads(path.read_text()):
        stem=str(record['image_id'])
        if dataset=='dronevehicle':stem=stem.zfill(5)
        record['key']=stem
        out[stem].append(record)
    return out


def calibration(predictions, truth, mode):
    scores, hits = [], []
    for key, preds in predictions.items():
        targets=truth[key][mode]
        used=set()
        for pred in sorted(preds,key=lambda p:-p['score']):
            choices=[(overlap(pred,gt),idx) for idx,gt in enumerate(targets)
                     if idx not in used and pred['category_id']==gt['category_id']]
            quality,idx=max(choices,default=(0,-1))
            hit=quality>=0.5
            if hit:used.add(idx)
            hits.append(float(hit))
            scores.append(pred['score'])
    if not scores or len(set(hits))<2:
        return 1.0,0.0
    z=np.clip(scores,1e-6,1-1e-6)
    z=np.log(z/(1-z))
    y=np.array(hits)
    def objective(p):
        x=p[0]*z+p[1]
        return float(np.mean(np.logaddexp(0,x)-y*x)+1e-5*p[0]**2)
    result=minimize(objective,[1.0,0.0],bounds=[(0.01,20),(-30,30)],method='L-BFGS-B')
    if not result.success:
        raise RuntimeError(result.message)
    return tuple(map(float,result.x))


def adjusted(pred, coef):
    s=max(1e-6,min(1-1e-6,pred['score']))
    return {**pred,'score':float(expit(coef[0]*math.log(s/(1-s))+coef[1]))}


def fuse(rgb,ir,params):
    fused=[]
    for key in sorted(rgb.keys()|ir.keys()):
        # Each candidate can suppress only same-class boxes. Geometry remains in the reference pixel coordinates.
        candidates=[adjusted(p,params[view]) for view,items in [('visible',rgb),('infrared',ir)] for p in items.get(key,[])]
        accepted=collections.defaultdict(list)
        for pred in sorted(candidates,key=lambda p:-p['score']):
            same_class=accepted[pred['category_id']]
            if any(overlap(pred,like)>=0.55 for like in same_class):
                continue
            same_class.append(pred)
        selected=sorted([p for values in accepted.values() for p in values],key=lambda p:-p['score'])
        fused.extend(selected[:100])
    return fused


def kaist_association(rgb, tir, truth, calibration_params):
    totals = collections.Counter()
    for key, frame in truth.items():
        left = frame['visible']
        right = frame['infrared']
        if len(left) != len(right):
            totals['frames_with_unequal_gt_counts'] += 1
            continue

        def associate(predictions, target, view):
            result = []
            used = set()
            selected = [adjusted(p,calibration_params[view]) for p in predictions]
            for pred in sorted(selected,key=lambda p:-p['score']):
                if pred['score'] < 0.20:
                    continue
                overlap_and_id = [(overlap(pred,gt), i) for i,gt in enumerate(target) if i not in used]
                iou, instance = max(overlap_and_id,default=(0,-1))
                if iou >= 0.5:
                    used.add(instance)
                box=pred['bbox']
                center=(box[0]+box[2]/2,box[1]+box[3]/2)
                result.append((center,instance if iou>=0.5 else None))
            return result,used

        first, seen_rgb = associate(rgb.get(key,[]),left,'visible')
        second, seen_tir = associate(tir.get(key,[]),right,'infrared')
        totals['truth_pairs_detectable_in_both_modalities'] += len(seen_rgb & seen_tir)
        if not second:
            totals['rgb_candidates_without_any_tir_candidate'] += len(first)
            continue
        centers=np.array([p[0] for p in second])
        for center,instance in first:
            other=second[int(np.argmin(np.linalg.norm(centers-center,axis=1)))][1]
            if instance is None or other is None:
                totals['nearest_pairs_without_confirmed_identity'] += 1
            elif instance==other:
                totals['nearest_pairs_same_identity'] += 1
            else:
                totals['nearest_pairs_other_identity'] += 1
    return {'calibrated_score_min':0.20,'assignment_iou':0.50,**totals}


def yolo_export(dataset, mode, split, device, seed, target):
    view='infrared' if mode=='tir' else 'visible'
    name=f'{dataset}-{mode}-seed{seed}'
    model=YOLO(str(ROOT/'runs'/name/'weights'/'best.pt'))
    cfg=ROOT/'data'/dataset/f'{view}.yaml'
    target.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='rgbt-pred-') as temp:
        model.val(data=str(cfg),split=split,device=device,batch=8,imgsz=640,
                  conf=0.001,iou=0.7,max_det=100,workers=4,plots=False,save_json=True,
                  channels=4 if mode=='dual' else 3,use_simotm='RGBT' if mode=='dual' else 'BGR',
                  project=temp,name='pred',verbose=False)
        file=Path(temp)/'pred'/'predictions.json'
        target.write_bytes(file.read_bytes() if file.is_file() else b'[]\n')


def official_mr(predictions):
    import sys
    home=ROOT/'upstream'/'MS-DETR'
    sys.path.insert(0,str(home))
    from evaluation_script.evaluation_script import KAIST, KAISTPedEval
    annotation=home/'evaluation_script'/'KAIST_annotation.json'
    entries=json.loads(annotation.read_text())['images']
    ids={}
    for entry in entries:
        file=entry['im_name']
        match=re.search(r'(set\d+)[_/](V\d+)[_/](?:(?:lwir|visible)[_/])?(I\d+)',file)
        if match:
            ids['_'.join(match.groups())]=entry['id']
    if len(ids)!=2252:
        raise ValueError(f'MS-DETR frame mapping covered {len(ids)} test images')
    data=[{'image_id':ids[p['key']],'category_id':1,'bbox':p['bbox'],'score':p['score']} for p in predictions]
    if not data:
        return [1.0]*6
    with tempfile.TemporaryDirectory(prefix='kaist-mr-') as d:
        file=Path(d)/'predictions.json'
        file.write_text(json.dumps(data))
        truth = KAIST(str(annotation))
        predicted = truth.loadRes(str(file))
        frame_ids = sorted(truth.getImgIds())
        metrics = []
        for setup in (0,1):
            for subset in (frame_ids,frame_ids[:1455],frame_ids[1455:]):
                evaluator = KAISTPedEval(truth,predicted,'bbox','baseline')
                evaluator.params.imgIds = subset
                evaluator.params.catIds = [1]
                evaluator.evaluate(setup)
                evaluator.accumulate()
                curves = evaluator.eval['yy']
                mr = evaluator.summarize(setup) if curves and len(curves[0]) else 1.0
                metrics.append(mr)
    return list(map(float,metrics))


def detection_metrics(dataset, predictions, truth, view):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    class RotatedEvaluation(COCOeval):
        def computeIoU(self,imgId,catId):
            gt=self._gts[imgId,catId]
            dt=sorted(self._dts[imgId,catId],key=lambda j:-j['score'])[:self.params.maxDets[-1]]
            if not gt or not dt:return []
            return np.array([[overlap(d,g) for g in gt] for d in dt])
    if not predictions:
        return {'AP50-95':0.0,'AP50':0.0,'AP75':0.0,'AP_small':0.0,'AR_small':0.0}
    ids={k:i for i,k in enumerate(sorted(truth),1)}
    obb=dataset=='dronevehicle'
    classes=(['car','truck','bus','van','freight car'] if obb else ['person'])
    def geometry(rec):
        if not obb:return (rec['bbox'],rec['bbox'][2]*rec['bbox'][3])
        polygon=np.array(rec['poly'],np.float32).reshape(-1,2)
        lo,hi=polygon.min(axis=0),polygon.max(axis=0)
        return [*map(float,lo),*map(float,hi-lo)],cv2.contourArea(polygon)
    def row(rec,key):
        bbox,area=geometry(rec)
        return {**rec,'image_id':ids[key],'bbox':bbox,'area':area,'iscrowd':0}
    anns=[row(gt,key) for key,views in truth.items() for gt in views[view]]
    for i,record in enumerate(anns,1):record['id']=i
    gt=COCO()
    gt.dataset={'info':{},'images':[{'id':i} for i in ids.values()],'annotations':anns,
                'categories':[{'id':i+1,'name':cls} for i,cls in enumerate(classes)]}
    gt.createIndex()
    detections=[row(p,p['key']) for p in predictions]
    dt=gt.loadRes(detections)
    # loadRes computes enclosing rectangle area. Restore the polygon area for size-bucket evaluation.
    for d,source in zip(dt.dataset['annotations'],predictions):
        d['area']=geometry(source)[1]
    evaluator=(RotatedEvaluation if obb else COCOeval)(gt,dt,'bbox')
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    return {k:float(evaluator.stats[i]) for k,i in {'AP50-95':0,'AP50':1,'AP75':2,'AP_small':3,'AR_small':9}.items()}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('dataset',choices=['kaist','dronevehicle'])
    parser.add_argument('--device',default='0')
    parser.add_argument('--seed',type=int,default=27)
    args=parser.parse_args()
    dataset=args.dataset
    out=ROOT/'results'/f'{dataset}-seed{args.seed}'
    for mode in ('rgb','tir','dual'):
        for split in (('val','test') if mode in ('rgb','tir') else ('test',)):
            path=out/f'{mode}-{split}.json'
            if not path.exists():
                yolo_export(dataset,mode,split,args.device,args.seed,path)
    val=ground_truth(dataset,'val')
    test=ground_truth(dataset,'test')
    params={'visible':calibration(read_predictions(out/'rgb-val.json',dataset),val,'visible'),
            'infrared':calibration(read_predictions(out/'tir-val.json',dataset),val,'infrared')}
    rgb=read_predictions(out/'rgb-test.json',dataset)
    tir=read_predictions(out/'tir-test.json',dataset)
    dual=read_predictions(out/'dual-test.json',dataset)
    post=fuse(rgb,tir,params)
    (out/'post-test.json').write_text(json.dumps(post))
    aligned_path=out/'local-alignment-test.json'
    if not aligned_path.exists():
        aligned_tir=aligned_predictions(ROOT/'data'/dataset,tir)
        aligned=fuse(rgb,aligned_tir,params)
        aligned_path.write_text(json.dumps(aligned))
    else:
        aligned=json.loads(aligned_path.read_text())

    result={'calibration':params,'post_iou_nms':0.55}
    variants={'rgb':[p for values in rgb.values() for p in values],'tir':[p for values in tir.values() for p in values],'dual':[p for values in dual.values() for p in values],'post':post,'local_alignment':aligned}
    for mode,preds in variants.items():
        result[mode]=detection_metrics(dataset,preds,test,'visible')
        if mode=='tir':
            result[mode]['native_infrared']=detection_metrics(dataset,preds,test,'infrared')
        if dataset=='kaist':
            result[mode]['KAIST_MR_reasonable_all_day_night_then_all_all_day_night']=official_mr(preds)
    if dataset=='kaist':
        diagnostic=kaist_association(rgb,tir,test,params)
        (out/'association.json').write_text(json.dumps(diagnostic,indent=2)+'\n')
    tmp=out/'metrics.json.tmp'
    tmp.write_text(json.dumps(result,indent=2)+'\n')
    tmp.replace(out/'metrics.json')


if __name__=='__main__':
    main()
