"""In-memory live features compatible with the baseline trained AVSR bundle."""
from pathlib import Path
import cv2
import numpy as np
from scipy.signal import resample_poly
from math import gcd
import config as cfg
from avsr_core import Clip, audio_mfcc, extract_appearance, feature_vectors, MouthTracker, fusion_scores

def make_live_clip(audio, sr, crops, start, end):
    """Crops are (monotonic acquisition timestamp, grayscale ROI or None)."""
    y=np.asarray(audio,dtype=np.float32).ravel()
    if sr != cfg.SAMPLE_RATE:
        g=gcd(int(sr),cfg.SAMPLE_RATE)
        y=resample_poly(y,cfg.SAMPLE_RATE//g,int(sr)//g).astype(np.float32)
    duration=end-start
    if duration < .25 or len(y)<4000 or not np.isfinite(y).all():
        raise ValueError('Capture too short or invalid; try again.')
    if abs(len(y)/cfg.SAMPLE_RATE-duration) > .15:
        raise ValueError('Audio capture gap: check microphone and retry.')
    if np.sqrt(np.mean(y*y)) < .001:
        raise ValueError('Microphone signal very quiet; speak closer or check input.')
    valid=[(t-start,im) for t,im in crops if im is not None and start<=t<=end]
    if len(valid)<5 or len(valid)<.8*len(crops):
        raise ValueError('Mouth tracking failed; face the camera and retry.')
    vt=np.asarray([t for t,_ in valid])
    if np.any(np.diff(vt)<=0) or vt[0]>.25 or duration-vt[-1]>.25 or np.max(np.diff(vt))>.35:
        raise ValueError('Video timing gap; check camera performance.')
    appearances=[extract_appearance(im) for _,im in valid]
    at,af=audio_mfcc(y)
    return Clip(Path('live'), 'unlabelled', y, at, af, vt,
                np.stack(appearances),valid[0][1], 'live')

def predict(bundle, clip):
    if bundle.get('schema') != 'landmark-dct-v2':
        raise ValueError('Retrain using 02_train_evaluate.py for this project version.')
    a,v=feature_vectors(clip,bundle['variant'])
    pa=bundle['acoustic'].predict_proba(a[None])[0]
    pv=bundle['visual'].predict_proba(v[None])[0]
    late=fusion_scores(pa,pv,bundle['late_weight'])
    classes=bundle['label_encoder'].classes_
    return {'Late fusion':str(classes[np.argmax(late)])}
