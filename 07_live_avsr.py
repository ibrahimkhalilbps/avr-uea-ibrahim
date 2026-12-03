
import time
import threading
import cv2
import numpy as np
import joblib
import config as cfg
from live_core import MouthTracker, make_live_clip, predict

CAMERA_INDEX=0
MIC_DEVICE=None  # None = default. Set index from 08_check_devices.py if needed.
MAX_SECONDS=5

def main():
    import sounddevice as sd
    path=cfg.MODELS_DIR/'late_fusion.joblib'
    if not path.exists():
        raise SystemExit('Train with 02_train_evaluate.py first.')
    bundle=joblib.load(path) # only load your own trusted model
    if bundle.get('schema') != 'landmark-dct-v2': raise ValueError('Retrain with 02_train_evaluate.py')
    tracker=MouthTracker()
    cap=cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        cap.release(); tracker.close(); raise RuntimeError('Cannot open webcam. Check permissions or CAMERA_INDEX.')
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,640); cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
    cap.set(cv2.CAP_PROP_FPS,30)
    lock=threading.Lock(); blocks=[]; faults=[]; crops=[]; start=None
    capture_on=False; result={}; message='SPACE: start speaking one name'; last_preview=None
    def callback(indata,frames,timing,status):
        # PortAudio clock converted approximately to monotonic host clock.
        stamp=time.monotonic()+float(timing.inputBufferAdcTime-timing.currentTime)
        with lock:
            if capture_on:
                blocks.append((stamp,indata[:,0].copy()))
                if status: faults.append(str(status))
    try:
        sr=int(sd.query_devices(MIC_DEVICE,'input')['default_samplerate'])
        with sd.InputStream(device=MIC_DEVICE,channels=1,samplerate=sr,dtype='float32',callback=callback,blocksize=0):
            while True:
                ok,frame=cap.read(); now=time.monotonic()
                if not ok: raise RuntimeError('Camera stopped delivering frames')
                box,roi=tracker.locate(frame)
                if start is not None: crops.append((now,roi))
                if box is not None:
                    x,y,w,h=box; cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),2)
                if tracker.face is not None:
                    x,y,w,h=tracker.face; cv2.rectangle(frame,(x,y),(x+w,y+h),(255,180,0),1)
                tracker.draw(frame)
                panel=np.zeros((185,frame.shape[1],3),np.uint8)
                cv2.putText(panel,message[:85],(8,22),cv2.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),1,cv2.LINE_AA)
                for i,(name,value) in enumerate(result.items()):
                    cv2.putText(panel,f'{name}: {value}',(8,50+i*25),cv2.FONT_HERSHEY_SIMPLEX,.65,(100,240,180),1,cv2.LINE_AA)
                cv2.putText(panel,'SPACE: start/stop   Q: quit   R: reset',(8,170),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1,cv2.LINE_AA)
                cv2.imshow('Live AVSR',np.vstack([frame,panel])); key=cv2.waitKey(1)&255
                if key==ord('q'): break
                if key==ord('r') and start is None: result={}; message='SPACE: start speaking one name'
                if start is None and key==32:
                    with lock:
                        blocks.clear(); faults.clear(); capture_on=True; start=time.monotonic()
                    crops=[]; result={}; message='CAPTURING - speak now; SPACE to recognise'
                elif start is not None and (key==32 or now-start>=MAX_SECONDS):
                    end=time.monotonic()
                    # Allow the last hardware buffer to arrive, then crop by timestamps.
                    time.sleep(.12)
                    with lock:
                        capture_on=False; captured=list(blocks); errors=list(faults)
                    try:
                        if errors: raise ValueError('Microphone overflow; retry.')
                        if not captured: raise ValueError('No microphone input.')
                        # Place buffers on a shared host-time sample grid; reject missing audio.
                        n=round((end-start)*sr); audio=np.zeros(n,np.float32); filled=np.zeros(n,bool)
                        for stamp,chunk in captured:
                            offset=round((stamp-start)*sr); lo=max(0,offset); hi=min(n,offset+len(chunk))
                            if hi>lo: audio[lo:hi]=chunk[lo-offset:hi-offset]; filled[lo:hi]=True
                        if filled.mean()<.95: raise ValueError('Audio timing gaps; retry.')
                        result=predict(bundle,make_live_clip(audio,sr,crops,start,end))
                        message='Recognised. SPACE for next name.'; print(result)
                    except (ValueError,RuntimeError) as exc:
                        message=str(exc); print('Capture rejected:',exc)
                    start=None; crops=[]
    finally:
        cap.release(); tracker.close(); cv2.destroyAllWindows()

if __name__=='__main__': main()
