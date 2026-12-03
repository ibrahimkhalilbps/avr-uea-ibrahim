"""Independent visual inference using the existing trained visual MLP."""
import numpy as np
from avsr_core import extract_appearance, temporal_vector, read_video_features
import config as cfg


def predict_visual(bundle, times, dct):
    if bundle.get('schema') != 'landmark-dct-v2':
        raise ValueError('Incompatible model. Use the landmark-dct-v2 trained bundle.')
    variant = bundle['variant']
    if variant not in cfg.VISUAL_VARIANTS:
        raise ValueError('Unsupported DCT configuration.')
    k = int(variant[3:])
    vector = temporal_vector(times, dct[:, :k])
    probabilities = bundle['visual'].predict_proba(vector[None])[0]
    classes = bundle['label_encoder'].classes_
    return str(classes[np.argmax(probabilities)])


def predict_visual_file(bundle, path):
    times, dct, _, _, _ = read_video_features(path)
    return predict_visual(bundle, times, dct)


def predict_visual_live(bundle, crops, start, end):
    valid = [(t-start, roi) for t, roi in crops if roi is not None and start <= t <= end]
    if end-start < .35 or len(valid) < 5 or len(valid) < .8*len(crops):
        raise ValueError('Insufficient mouth tracking. Face the camera and retry.')
    times = np.asarray([t for t, _ in valid])
    if np.any(np.diff(times) <= 0) or times[0] > .25 or end-start-times[-1] > .25 or np.max(np.diff(times)) > .35:
        raise ValueError('Video timing gap; check camera and retry.')
    return predict_visual(bundle, times, np.stack([extract_appearance(roi) for _, roi in valid]))
