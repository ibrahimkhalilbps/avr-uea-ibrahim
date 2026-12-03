
from urllib.request import urlretrieve
import zipfile
import config as cfg
URL='https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task'
def main():
    dest=cfg.LANDMARK_MODEL; dest.parent.mkdir(exist_ok=True)
    if not dest.exists():
        tmp=dest.with_suffix('.download')
        try:
            urlretrieve(URL,tmp)
            if not zipfile.is_zipfile(tmp): raise RuntimeError('Downloaded asset is not a valid task archive')
            tmp.replace(dest)
        finally: tmp.unlink(missing_ok=True)
    from landmark_tracker import MouthTracker
    tracker=MouthTracker(); tracker.close()
    print('Face Landmarker model loaded:',dest)
if __name__=='__main__': main()
