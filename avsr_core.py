"""Audio/visual features, temporal alignment, noise, and dataset loading.


"""
from __future__ import annotations
import io
import json
import math
from functools import lru_cache
import subprocess
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import soundfile as sf
from scipy import signal
from scipy.fft import dct

import config as cfg


@dataclass
class Clip:
    path: Path
    label: str
    audio: np.ndarray
    a_times: np.ndarray
    a_features: np.ndarray
    v_times: np.ndarray
    v_dct: np.ndarray
    sample_roi: np.ndarray
    detection_status: str


def _normalise_peak(x):
    return np.asarray(x, np.float32)


def read_audio(video_path: Path, sample_rate: int = cfg.SAMPLE_RATE):
    """Extract embedded audio from the same recorded utterance.
    """
    video_path = Path(video_path)
    cmd = ['ffmpeg', '-v', 'error', '-i', str(video_path), '-vn',
           '-ac', '1', '-ar', str(sample_rate), '-f', 'wav', 'pipe:1']
    try:
        r = subprocess.run(cmd, capture_output=True, check=True)
    except FileNotFoundError as exc:
        raise RuntimeError('FFmpeg not found; install FFmpeg') from exc
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f'Audio extraction failed for {video_path}: '
                           f'{exc.stderr.decode(errors="replace")[-300:]}') from exc
    y, sr = sf.read(io.BytesIO(r.stdout), dtype='float32')
    if y.ndim == 2:
        y = y.mean(axis=1)
    if sr != sample_rate:
        from math import gcd
        g = gcd(int(sr), int(sample_rate))
        y = signal.resample_poly(y, int(sample_rate)//g, int(sr)//g)
    y = np.asarray(y, dtype=np.float32)
    if len(y) < sample_rate // 5:
        raise ValueError(f'Audio too short: {video_path} ({len(y)/sample_rate:.2f}s)')
    if not np.isfinite(y).all():
        raise ValueError(f'Invalid non-finite audio in {video_path}')
    return y


def _hz_to_mel(f):
    return 2595 * np.log10(1 + np.asarray(f) / 700)


def _mel_to_hz(m):
    return 700 * (10 ** (np.asarray(m) / 2595) - 1)


def _mel_filter_bank(sr, nfft, n_mels=26, low=50, high=None):
    high = min(sr/2, high or sr/2)
    hzs = _mel_to_hz(np.linspace(_hz_to_mel(low), _hz_to_mel(high), n_mels+2))
    bins = np.fft.rfftfreq(nfft, d=1/sr)
    bank = np.zeros((n_mels, len(bins)), dtype=np.float64)
    for i in range(n_mels):
        l, c, r = hzs[i:i+3]
        bank[i] = np.maximum(0, np.minimum((bins-l)/(c-l+1e-12),
                                           (r-bins)/(r-c+1e-12)))
    return bank


def audio_mfcc(y, sr=cfg.SAMPLE_RATE):
    """26-D [13 MFCC + 13 time derivatives], no librosa.

    25ms Hann window, 10ms hop, 512 FFT, 26 mel filters and orthonormal DCT.
    """
    y = np.asarray(y, np.float64)
    y = signal.lfilter([1, -0.97], [1], y)  # speech pre-emphasis
    _, t, z = signal.stft(y, fs=sr, window='hann', nperseg=400,
                           noverlap=240, nfft=512, boundary=None, padded=False)
    power = np.abs(z) ** 2
    fb = _mel_filter_bank(sr, 512)
    log_energy = np.log(np.maximum(fb @ power, 1e-12))
    mfcc = dct(log_energy, type=2, norm='ortho', axis=0)[:13].T
    derivative = np.gradient(mfcc, axis=0) if len(mfcc) >= 2 else np.zeros_like(mfcc)
    feats = np.concatenate([mfcc, derivative], axis=1).astype(np.float32)
    return np.asarray(t, np.float32), feats


def zigzag_indices(n, k):
    """Indices nearest top-left in increasing spatial frequency (JPEG-style)."""
    indices = []
    for s in range(2*n-1):
        diagonal = [(r, s-r) for r in range(n) if 0 <= s-r < n]
        if s % 2 == 0:
            diagonal.reverse()
        indices.extend(diagonal)
    return indices[:k]


_ZZ32 = zigzag_indices(cfg.MOUTH_SIZE, 36)


@lru_cache(None)
def cosine_basis(n):
    k = np.arange(n)[:, None]
    x = np.arange(n)[None, :]
    basis = np.sqrt(2/n)*np.cos(np.pi*k*(2*x+1)/(2*n))
    basis[0] /= np.sqrt(2)
    return basis.astype(np.float32)

def custom_dct2(img):
    a,b = map(cosine_basis, img.shape)
    return a @ img.astype(np.float32) @ b.T

def extract_appearance(mouth_gray):
    img = cv2.resize(mouth_gray, (cfg.MOUTH_SIZE, cfg.MOUTH_SIZE), interpolation=cv2.INTER_AREA)
    img = cv2.equalizeHist(img.astype(np.uint8)).astype(np.float32) / 255.0
    coeff = custom_dct2(img)
    global_dct = np.array([coeff[r, c] for r, c in _ZZ32], np.float32)
    return global_dct


from landmark_tracker import MouthTracker


def read_video_features(video_path):
    cap=cv2.VideoCapture(str(video_path))
    tracker=None; ts=[]; features=[]; sample=None; i=0
    try:
        tracker=MouthTracker()
        fps=cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not np.isfinite(fps) or fps<=0:
            raise ValueError(f'Unreadable video or invalid FPS: {video_path}')
        while True:
            ok,frame=cap.read()
            if not ok: break
            if i>=cfg.MAX_VIDEO_FRAMES: raise ValueError('Clip too long')
            _,roi=tracker.locate(frame)
            if roi is not None:
                ts.append(i/fps); features.append(extract_appearance(roi))
                if sample is None: sample=roi.copy()
            i+=1
    finally:
        cap.release()
        if tracker is not None: tracker.close()
    if len(ts)<5 or len(ts)<.8*i or ts[0]>.25 or (i-1)/fps-ts[-1]>.25 or np.max(np.diff(ts))>.35:
        raise ValueError(f'Unreliable mouth tracking: {video_path} ({len(ts)}/{i} frames)')
    return np.asarray(ts),np.stack(features),sample,f'Landmark valid {len(ts)}/{i}',i/fps


def load_clip(video_path, label):

    audio = read_audio(video_path)

    a_times, a_features = audio_mfcc(audio)

    vt, vd, roi, status, v_duration = read_video_features(
        video_path
    )

    a_duration = len(audio) / cfg.SAMPLE_RATE

    duration_difference = abs(a_duration - v_duration)

    duration_tolerance = 0.30

    if duration_difference > duration_tolerance:
        raise ValueError(
            f'Audio/video durations differ too much in {video_path}: '
            f'audio {a_duration:.2f}s, video {v_duration:.2f}s'
        )

    if duration_difference > 0.12:
        print(
            f'WARNING: {Path(video_path).name} - '
            f'Audio/video duration difference: '
            f'{duration_difference:.3f}s (accepted)'
        )

    return Clip(
        Path(video_path),
        label,
        audio,
        a_times,
        a_features,
        vt,
        vd,
        roi,
        status
    )


def sequence_resample(times, features, target_times):
    """Linear interpolation of video features onto AUDIO timestamps."""
    times = np.asarray(times, np.float64)
    target_times = np.asarray(target_times, np.float64)
    features = np.asarray(features, np.float32)
    return np.stack([np.interp(target_times, times, features[:, k])
                    for k in range(features.shape[1])],axis=1).astype(np.float32)


def temporal_vector(times, features, bins=cfg.TEMPORAL_BINS):
    """Duration-normalize speech dynamics into fixed-length vector."""
    times = np.asarray(times)
    if len(times) == 1:
        return np.tile(features[0], bins)
    targets = np.linspace(times[0], times[-1], bins)
    return sequence_resample(times, features, targets).ravel().astype(np.float32)


def feature_vectors(clip, visual_variant, audio_override=None):
    """Independent utterance vectors; no frame-level fusion."""
    if visual_variant not in cfg.VISUAL_VARIANTS:
        raise ValueError('Unsupported DCT configuration')
    at,af = (clip.a_times,clip.a_features) if audio_override is None else audio_mfcc(audio_override)
    return temporal_vector(at,af), temporal_vector(clip.v_times,clip.v_dct[:,:int(visual_variant[3:])])


def audio_vector(clip, override=None):
    at,af = (clip.a_times,clip.a_features) if override is None else audio_mfcc(override)
    return temporal_vector(at,af)


def fusion_scores(pa,pv,weight):
    return weight*np.log(np.maximum(pa,1e-8))+(1-weight)*np.log(np.maximum(pv,1e-8))


def make_noise(y, snr_db, noise_type, seed=cfg.RANDOM_SEED):
    """Deterministic synthetic noise, scaled to an RMS power target."""
    y = np.asarray(y, np.float32)
    rng = np.random.default_rng(seed)
    if noise_type == 'white':
        n = rng.standard_normal(len(y))
    elif noise_type == 'pink':
        spectral = np.fft.rfft(rng.standard_normal(len(y)))
        f = np.fft.rfftfreq(len(y), d=1/cfg.SAMPLE_RATE)
        spectrum = spectral / np.maximum(f, 1.0)**0.5
        n = np.fft.irfft(spectrum,n=len(y))
    elif noise_type == 'hum':
        t = np.arange(len(y))/cfg.SAMPLE_RATE
        n = np.sin(2*np.pi*50*t)+0.35*np.sin(2*np.pi*100*t)
    else:
        raise ValueError('noise_type must be white, pink or hum')
    n = n-np.mean(n)
    signal_power = np.mean(np.square(y.astype(np.float64)))
    noise_power = np.mean(n*n)
    if signal_power < 1e-12 or noise_power < 1e-12:
        raise ValueError('Cannot set SNR for silent signal or noise')
    desired = signal_power / (10**(snr_db/10))
    return (y+n*np.sqrt(desired/noise_power)).astype(np.float32)


def find_dataset(data_dir=cfg.DATA_DIR, *, allow_empty=False):
    """Each immediate folder is one spoken name; filenames are arbitrary."""
    root = Path(data_dir)
    if not root.exists():
        return []
    extensions = {'.mp4', '.avi', '.mov', '.mkv'}
    pairs = []
    seen = set()
    for folder in sorted(root.iterdir(), key=lambda p: p.name.casefold()):
        if folder.name.startswith('.'):
            continue
        if folder.is_file():
            if folder.suffix.lower() in extensions:
                raise ValueError(f'Put video inside its spoken-name folder: {folder}')
            continue
        if not folder.is_dir():
            continue
        label = folder.name.strip().casefold()
        if not label or label in seen:
            raise ValueError(f'Empty or duplicate spoken-name folder: {folder}')
        seen.add(label)
        videos = sorted((p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in extensions), key=lambda p: p.name.casefold())
        nested = [p for p in folder.rglob('*') if p.is_file() and p.suffix.lower() in extensions and p.parent != folder]
        if nested:
            raise ValueError(f'Unexpected nested video: {nested[0]}. Put clips directly inside the spoken-name folder.')
        if not videos and not allow_empty:
            raise ValueError(f'No videos in spoken-name folder: {folder}')
        pairs.extend((p, label) for p in videos)
    return pairs


def clean_label_counts(pairs):
    counts = {}
    for _, label in pairs:
        counts[label] = counts.get(label,0)+1
    return counts
