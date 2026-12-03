"""Run from the AVSR project root after training. No fabricated metrics."""
from pathlib import Path
import csv
import json
import shutil
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import config as cfg

OUT = cfg.ROOT / 'poster_figures'
OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.size': 12, 'svg.fonttype': 'none'})

def save(fig, name):
    fig.tight_layout()
    for ext in ('png', 'svg'):
        fig.savefig(OUT / f'{name}.{ext}', dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('Saved:', name)

def rows(name):
    with (cfg.RESULTS_DIR / name).open(newline='', encoding='utf8') as f:
        return list(csv.DictReader(f))

def main():
    required = ['experiment_summary.json', 'accuracy_by_noise.csv', 'visual_ablation_validation.csv', 'fusion_weight_validation.csv']
    missing = [n for n in required if not (cfg.RESULTS_DIR / n).is_file()]
    if missing:
        raise SystemExit('Complete 02_train_evaluate.py first. Missing: ' + ', '.join(missing))
    summary = json.loads((cfg.RESULTS_DIR / required[0]).read_text())
    data = rows(required[1]); variants = rows(required[2]); weights = rows(required[3])
    methods = ['audio_only','visual_only','late_fusion']
    labels = ['Audio only','Visual only','Late fusion']
    clean = {r['method']: r for r in data if r['noise']=='clean'}
    fig, ax = plt.subplots(figsize=(8,4.5)); x=np.arange(3)
    for j,metric in enumerate(['accuracy','macro_f1']):
        values=[float(clean[m][metric]) for m in methods]
        bars=ax.bar(x+(j-.5)*.34,values,.34,label=metric.replace('_',' ').title())
        ax.bar_label(bars,labels=[f'{v:.1%}' for v in values],padding=3,fontsize=10)
    ax.set(xticks=x,xticklabels=labels,ylim=(0,1.15),ylabel='Score',title=f"Clean held-out performance (n={summary['testing']})")
    ax.yaxis.set_major_formatter(PercentFormatter(1));ax.legend(loc='upper center',ncol=2);save(fig,'05_clean_performance')
    fig,ax=plt.subplots(figsize=(7,4.5)); vals=[float(r['validation_accuracy']) for r in variants]
    bars=ax.bar([r['variant'].upper() for r in variants],vals);ax.bar_label(bars,labels=[f'{v:.1%}' for v in vals],padding=3)
    ax.set(ylim=(0,1.12),ylabel='Validation accuracy',title=f"DCT feature optimisation — selected {summary['visual_feature'].upper()}");ax.yaxis.set_major_formatter(PercentFormatter(1));save(fig,'06_dct_validation')
    fig,ax=plt.subplots(figsize=(7,4.5)); w=[float(r['audio_weight']) for r in weights];v=[float(r['validation_accuracy']) for r in weights]
    ax.plot(w,v,'o-');ax.axvline(summary['audio_weight'],linestyle='--',label=f"Selected λ = {summary['audio_weight']:.1f}");ax.set(xticks=w,ylim=(0,1.05),xlabel='Audio weight λ',ylabel='Mean validation accuracy',title='Late-fusion weight optimisation');ax.yaxis.set_major_formatter(PercentFormatter(1));ax.legend();save(fig,'07_fusion_weight')
    for noise in sorted({r['noise'] for r in data}-{'clean'}):
        fig,ax=plt.subplots(figsize=(8,4.8)); levels=sorted({float(r['snr_db']) for r in data if r['noise']==noise})
        for m,label in zip(methods+['audio_clean_trained_control'],labels+['Audio clean-trained control']):
            scores=[np.mean([float(r['accuracy']) for r in data if r['noise']==noise and float(r['snr_db'])==d and r['method']==m]) for d in levels]
            ax.plot(levels,scores,'o-',label=label)
        ax.set(xticks=levels,ylim=(0,1.05),xlabel='SNR (dB)',ylabel='Held-out accuracy',title=f'{noise.title()} noise robustness (mean over available repeats)');ax.yaxis.set_major_formatter(PercentFormatter(1));ax.grid(alpha=.2);ax.legend(fontsize=10);save(fig,'08_noise_'+noise)
    for name in ['cm_audio_only.png','cm_visual_only.png','cm_late_fusion.png','dct_reconstruction.png']:
        src=cfg.FIGURES_DIR/name
        if src.is_file(): shutil.copy2(src,OUT/name)
        else: print('Not found:',src)
    # Actual feature examples from the first training clip, never from test data.
    try:
        import cv2
        from dataset_split import verified_split
        from avsr_core import load_clip, make_noise
        from landmark_tracker import MouthTracker
        p,l=next((p,l) for p,l,part in verified_split() if part=='training')
        clip=load_clip(p,l)
        fig,ax=plt.subplots(figsize=(8,4));im=ax.imshow(clip.a_features[:,:13].T,aspect='auto',origin='lower',extent=[clip.a_times[0],clip.a_times[-1],-.5,12.5]);fig.colorbar(im,ax=ax,label='MFCC value');ax.set(xlabel='Time (s)',ylabel='Coefficient index',title=f'MFCC features — {p.name}');save(fig,'09_mfcc_example')
        fig,ax=plt.subplots(figsize=(8,4));t=np.arange(len(clip.audio))/cfg.SAMPLE_RATE
        ax.plot(t,clip.audio,label='Original',alpha=.85);ax.plot(t,make_noise(clip.audio,0,'white',42),label='White noise, 0 dB SNR',alpha=.5);ax.set(xlabel='Time (s)',ylabel='Amplitude',title=f'Noise corruption example — {p.name}');ax.legend();save(fig,'10_noise_waveform')
        tracker=MouthTracker();cap=cv2.VideoCapture(str(p)); frame=None
        try:
            while True:
                ok,frame=cap.read()
                if not ok:break
                box,roi=tracker.locate(frame)
                if box is not None:
                    tracker.draw(frame);x,y,w,h=box;cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),2)
                    fig,axes=plt.subplots(1,2,figsize=(8,4));axes[0].imshow(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB));axes[0].set_title('Lip landmarks and mouth ROI');axes[1].imshow(cv2.equalizeHist(cv2.resize(roi,(32,32))),cmap='gray');axes[1].set_title('32 × 32 equalised ROI');
                    for a in axes:a.axis('off')
                    fig.suptitle(p.name);save(fig,'11_mouth_localisation');break
        finally:cap.release();tracker.close()
    except Exception as exc:
        print('Optional recording feature examples could not be generated:',exc)
    print('Poster figures saved in',OUT)

if __name__=='__main__':main()
