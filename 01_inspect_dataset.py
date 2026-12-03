""" For check sample counts, visual ROI examples and audio/video sync."""
import csv
import cv2
import matplotlib.pyplot as plt
import config as cfg
from avsr_core import find_dataset, clean_label_counts, load_clip

from dataset_split import verified_split
pairs = [(p,l) for p,l,_ in verified_split()]
if not pairs:
    raise SystemExit('No videos in data/recordings/; read README.md before running.')
counts = clean_label_counts(pairs)
print('Vocabulary size:', len(counts))
for word, n in sorted(counts.items()):
    print(f'{word:22s}: {n:3d} clips')
if len(counts) != 20:
    print('WARNING: Assessment brief specifies 20 vocabulary words.')
if min(counts.values()) < 10:
    print('WARNING: recommend at least 10 (preferably 20+) utterances per word.')
rows = []
for path, label in pairs:
    try:
        c = load_clip(path, label)
        rows.append({'video':str(path.relative_to(cfg.ROOT)), 'label':label,
                     'audio_seconds':round(len(c.audio)/cfg.SAMPLE_RATE,3),
                     'video_frames':len(c.v_times),
                     'visual_tracking':c.detection_status,'error':''})
        if len(rows) <= 16:
            fig = plt.figure(figsize=(2,1.5))
            plt.imshow(c.sample_roi,cmap='gray'); plt.title(f'{label} | ROI',fontsize=9)
            plt.axis('off'); plt.tight_layout()
            fig.savefig(cfg.FIGURES_DIR/f'roi_preview_{len(rows):02d}.png',dpi=140)
            plt.close(fig)
    except Exception as exc:
        rows.append({'video':str(path.relative_to(cfg.ROOT)), 'label':label,
                     'audio_seconds':'','video_frames':'',
                     'visual_tracking':'','error':str(exc)})
        print('ERROR', path, exc)
out=cfg.RESULTS_DIR/'dataset_quality.csv'
with open(out,'w',newline='',encoding='utf8') as f:
    wr=csv.DictWriter(f,fieldnames=['video','label','audio_seconds','video_frames','visual_tracking','error'])
    wr.writeheader(); wr.writerows(rows)
print('Quality log saved:',out)
