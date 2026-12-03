
from pathlib import Path
import joblib
import config as cfg
from avsr_core import load_clip
from live_core import predict
if __name__=='__main__':
    bundle=joblib.load(cfg.MODELS_DIR/'late_fusion.joblib') # own trusted model only
    path=Path(input('New video path: ').strip().strip(chr(34)))
    print(predict(bundle,load_clip(path,'unknown')))
