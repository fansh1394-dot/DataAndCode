from pathlib import Path

import cv2
import numpy as np

WINDOW = 128
MAX_SHIFT = 16
MIN_RESPONSE = 0.15


def gradient(gray):
    x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(x, y)


def local_translation(reference, auxiliary, center, window=WINDOW):
    half=window//2
    column=int(np.clip(round(center[0])-half,0,reference.shape[1]-window))
    row=int(np.clip(round(center[1])-half,0,reference.shape[0]-window))
    crop=(slice(row,row+window),slice(column,column+window))
    left=reference[crop].copy()
    right=auxiliary[crop].copy()
    left -= left.mean()
    right -= right.mean()
    if left.std() < 1e-6 or right.std() < 1e-6:
        return (0.0,0.0)
    taper=cv2.createHanningWindow((window,window),cv2.CV_32F)
    (dx,dy),confidence=cv2.phaseCorrelate(left,right,taper)
    if not np.isfinite([dx,dy,confidence]).all() or confidence<MIN_RESPONSE:
        return (0.0,0.0)
    if np.hypot(dx,dy)>MAX_SHIFT:
        return (0.0,0.0)
    return dx,dy


def aligned_predictions(data_root, predictions, split='test'):
    cv2.setNumThreads(1)
    first=data_root/'visible'/'images'/split
    second=data_root/'infrared'/'images'/split
    references={p.stem:p for p in first.iterdir() if p.is_file()}
    auxiliary={p.stem:p for p in second.iterdir() if p.is_file()}
    output={}
    for key,candidates in predictions.items():
        left=cv2.imread(str(references[key]),cv2.IMREAD_GRAYSCALE)
        right=cv2.imread(str(auxiliary[key]),cv2.IMREAD_GRAYSCALE)
        if left is None or right is None or left.shape!=right.shape:
            raise ValueError(f'Invalid image pair: {key}')
        g0,g1=gradient(left),gradient(right)
        out=[]
        for p in candidates:
            q=dict(p)
            if 'poly' in p:
                points=np.asarray(p['poly'],dtype=float).reshape(4,2)
                dx,dy=local_translation(g0,g1,points.mean(axis=0))
                q['poly']=(points-[dx,dy]).ravel().tolist()
            else:
                x,y,w,h=p['bbox']
                dx,dy=local_translation(g0,g1,(x+w/2,y+h/2))
                q['bbox']=[x-dx,y-dy,w,h]
            out.append(q)
        output[key]=out
    return output
