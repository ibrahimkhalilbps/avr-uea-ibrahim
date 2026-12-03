"""Generate a true DCT/reconstruction example from  video.


"""
import cv2
import numpy as np
import matplotlib.pyplot as plt
import config as cfg
from avsr_core import find_dataset, load_clip, zigzag_indices, custom_dct2

from dataset_split import verified_split
files=[(p,l) for p,l,part in verified_split() if part == "training"]
if not files:
    raise SystemExit('Add your own video before running.')
clip=load_clip(*files[0])
img=cv2.equalizeHist(cv2.resize(clip.sample_roi,(32,32),interpolation=cv2.INTER_AREA)).astype(np.float32)/255
D=custom_dct2(img)
fig,axes=plt.subplots(2,3,figsize=(10,6))
axes[0,0].imshow(img,cmap='gray',vmin=0,vmax=1);axes[0,0].set_title('Equalised mouth ROI')
axes[0,1].imshow(np.log1p(np.abs(D)),cmap='viridis');axes[0,1].set_title('log(1 + |2D DCT|)')
axes[0,2].plot([abs(D[r,c]) for r,c in zigzag_indices(32,64)]);axes[0,2].set_title('First 64 zigzag magnitudes')
for ax,k in zip(axes[1],(10,21,36)):
    masked=np.zeros_like(D)
    for r,c in zigzag_indices(32,k): masked[r,c]=D[r,c]
    inverse=cv2.idct(masked)
    mse=np.mean((img-inverse)**2)
    ax.imshow(np.clip(inverse,0,1),cmap='gray',vmin=0,vmax=1)
    ax.set_title(f'{k} coefficients | MSE {mse:.4f}')
for ax in (axes[0,0],axes[0,1],*axes[1]): ax.axis('off')
fig.suptitle('DCT compression visualization (not recognition accuracy)')
fig.tight_layout(); out=cfg.FIGURES_DIR/'dct_reconstruction.png'; fig.savefig(out,dpi=180)
print('Saved',out)
plt.show()
