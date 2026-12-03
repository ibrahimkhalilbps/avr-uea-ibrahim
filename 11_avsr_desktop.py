"""Desktop capture and recognition"""
import math
import os
from pathlib import Path
import queue
import re
import shutil
import subprocess
import tempfile
import threading
import time
import wave
import tkinter as tk
from tkinter import ttk, messagebox, filedialog

import cv2
import numpy as np
import config as cfg

CAMERA_INDEX = 0
MIC_DEVICE = None
MAX_SECONDS = 5.0
STAGING = cfg.ROOT / 'data' / 'new_recordings'


def safe_name(value):
    value = value.strip()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,79}', value):
        raise ValueError('Use 1–80 letters, numbers, underscores or hyphens.')
    if value.upper() in {'CON','PRN','AUX','NUL',*[f'COM{i}' for i in range(1,10)],*[f'LPT{i}' for i in range(1,10)]}:
        raise ValueError('Reserved Windows filename.')
    return value


def next_filename(label):
    label = safe_name(label)
    used = set()
    for root in (cfg.DATA_DIR, STAGING):
        if root.exists():
            for folder in root.iterdir():
                if folder.is_dir() and folder.name.casefold() == label.casefold():
                    used.update(p.stem.casefold() for p in folder.iterdir() if p.is_file())
    i = 1
    while f'{label}_{i:03d}'.casefold() in used:
        i += 1
    return f'{label}_{i:03d}'


def audio_db(samples):
    x = np.asarray(samples, dtype=np.float64)
    return max(-60., 20 * math.log10(max(float(np.sqrt(np.mean(x*x))) if x.size else 0., 1e-6)))


def validate_capture(frames, blocks, faults, sr, start, end):
    duration = end-start
    if faults:
        raise ValueError('Microphone stream error: '+', '.join(set(faults)))
    if not blocks or len(frames)<5 or duration<.35:
        raise ValueError('Capture too short. Speak one name and retry.')
    audio = np.concatenate(blocks).astype(np.float32)
    if not np.isfinite(audio).all() or abs(len(audio)/sr-duration)>.15:
        raise ValueError('Audio duration mismatch; check microphone and retry.')
    if audio_db(audio)<-60 or np.sqrt(np.mean(audio*audio))<.001:
        raise ValueError('Microphone too quiet; speak closer.')
    ts = np.asarray([t for t,_ in frames])
    if ts[0]-start>.25 or end-ts[-1]>.25 or np.any(np.diff(ts)<=0) or np.max(np.diff(ts))>.35:
        raise ValueError('Video timing gap; check camera and retry.')
    return audio


def save_mp4(frames, audio, sr, start, target):
    """Encode raw camera frames and microphone PCM; preserve duration, no overlay."""
    target = Path(target)
    if target.exists():
        raise FileExistsError(f'File already exists: {target.name}')
    target.parent.mkdir(parents=True, exist_ok=True)
    ts = np.array([t-start for t,_ in frames])
    h,w = frames[0][1].shape[:2]
    fps = 25
    n = max(1, round(len(audio)/sr*fps))
    times = np.arange(n)/fps
    right = np.searchsorted(ts,times).clip(0,len(ts)-1)
    left = (right-1).clip(0,len(ts)-1)
    indices = np.where(abs(ts[left]-times)<=abs(ts[right]-times),left,right)
    with tempfile.TemporaryDirectory(prefix='avsr-record-') as tmp:
        tmp = Path(tmp); raw=tmp/'video.bgr'; wav=tmp/'audio.wav'; out=tmp/'clip.mp4'
        with raw.open('wb') as f:
            for i in indices:
                frame=frames[int(i)][1]
                if frame.shape[:2]!=(h,w): raise ValueError('Camera resolution changed during capture.')
                f.write(np.ascontiguousarray(frame).tobytes())
        with wave.open(str(wav),'wb') as f:
            f.setnchannels(1); f.setsampwidth(2); f.setframerate(sr)
            f.writeframes((np.clip(audio,-1,1)*32767).astype('<i2').tobytes())
        cmd=['ffmpeg','-v','error','-y','-f','rawvideo','-pixel_format','bgr24','-video_size',f'{w}x{h}', '-framerate',str(fps),'-i',str(raw),'-i',str(wav),'-c:v','mpeg4','-q:v','3','-pix_fmt','yuv420p','-c:a','aac','-b:a','128k','-movflags','+faststart',str(out)]
        p=subprocess.run(cmd,capture_output=True,timeout=60)
        if p.returncode: raise RuntimeError('FFmpeg: '+p.stderr.decode(errors='replace')[-400:])
        # Exclusive creation: never overwrite an existing recording.
        created=False
        try:
            with target.open('xb') as dst:
                created=True
                with out.open('rb') as src: shutil.copyfileobj(src,dst)
        except Exception:
            if created: target.unlink(missing_ok=True)
            raise
    return target


def tracking_view(tracker, frame):
    """Annotate a copy; never draw on the frames used for training."""
    box, roi = tracker.locate(frame)
    display = frame.copy()
    if tracker.face is not None:
        x,y,w,h = map(int, tracker.face)
        cv2.rectangle(display,(x,y),(x+w,y+h),(255,190,40),2)
        cv2.putText(display,'Face',(x,max(15,y-6)),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,190,40),2)
    if box is not None:
        x,y,w,h = map(int,box)
        tracker.draw(display)
        cv2.rectangle(display,(x,y),(x+w,y+h),(50,230,80),2)
        cv2.putText(display,'Mouth ROI',(x,max(15,y-5)),cv2.FONT_HERSHEY_SIMPLEX,.45,(50,230,80),1)
    return display, roi


class PreviewTracker:
    """Latest-frame-only worker: no backlog, no microphone or Tk calls."""
    def __init__(self,capture):
        self.capture=capture; self.lock=threading.Lock(); self.closed=threading.Event()
        self.enabled=threading.Event(); self.enabled.set(); self.latest=None; self.error=None
        self.thread=threading.Thread(target=self.run,daemon=True); self.thread.start()
    def run(self):
        tracker=None; last=None
        try:
            from landmark_tracker import MouthTracker
            tracker=MouthTracker()
            while not self.closed.is_set():
                if not self.enabled.is_set():
                    self.closed.wait(.08); continue
                with self.capture.lock: frame=self.capture.latest
                if frame is not None and frame is not last:
                    last=frame; display,roi=tracking_view(tracker,frame)
                    with self.lock: self.latest=(display,roi)
                self.closed.wait(.08)
        except Exception as exc: self.error=str(exc)
        finally:
            if tracker is not None: tracker.close()
    def close(self):
        self.closed.set(); self.thread.join(timeout=2)



class Capture:
    def __init__(self):
        self.lock=threading.Lock(); self.closed=threading.Event(); self.active=False; self.capture_audio=True
        self.frames=[]; self.blocks=[]; self.faults=[]; self.latest=None; self.db=-60.; self.fps=0.; self.error=None
        self.camera_ready=False; self.mic_error=None; self.stream=None; self.sr=None; self.started=0.; self.ended=0.
    def open(self):
        # A missing microphone must not prevent camera-only operation.
        try:
            import sounddevice as sd
            self.sr=int(sd.query_devices(MIC_DEVICE,'input')['default_samplerate'])
            self.stream=sd.InputStream(device=MIC_DEVICE,channels=1,samplerate=self.sr,dtype='float32',callback=self.callback,blocksize=0,latency='high')
            self.stream.start()
        except Exception as exc:
            self.mic_error=str(exc)
            if self.stream is not None:
                try: self.stream.close()
                except Exception: pass
            self.stream=None; self.sr=None
        self.thread=threading.Thread(target=self.camera,daemon=True); self.thread.start()
    def callback(self,indata,frames,timing,status):
        x=indata[:,0].copy()
        with self.lock:
            self.db=audio_db(x)
            if self.active and self.capture_audio:
                self.blocks.append(x)
                if status: self.faults.append(str(status))
    def camera(self):
        cap=cv2.VideoCapture(CAMERA_INDEX)
        try:
            if not cap.isOpened(): raise RuntimeError('Cannot open camera. Check permissions or CAMERA_INDEX.')
            cap.set(cv2.CAP_PROP_FRAME_WIDTH,640); cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480); cap.set(cv2.CAP_PROP_FPS,30)
            last=None
            while not self.closed.is_set():
                ok,frame=cap.read(); now=time.monotonic()
                if not ok: raise RuntimeError('Camera stopped delivering frames.')
                with self.lock:
                    self.latest=frame; self.camera_ready=True
                    if last is not None and now>last:
                        rate=1/(now-last); self.fps=rate if not self.fps else .9*self.fps+.1*rate
                    if self.active and now>=self.started:
                        self.frames.append((now,frame))
                        if now-self.started>=MAX_SECONDS:
                            self.ended=now; self.active=False
                last=now
        except Exception as exc:
            self.error=str(exc)
        finally:
            cap.release(); self.camera_ready=False
    def start(self, capture_audio=True):
        with self.lock:
            if not self.camera_ready or self.error: raise RuntimeError('Camera is not ready.')
            self.capture_audio=capture_audio
            self.frames=[]; self.blocks=[]; self.faults=[]; self.ended=0.; self.started=time.monotonic(); self.active=True
    def stop(self):
        with self.lock:
            if self.active: self.ended=time.monotonic(); self.active=False
            return self.frames,self.blocks,self.faults,self.sr,self.started,self.ended
    def close(self):
        self.closed.set()
        with self.lock: self.active=False
        if self.stream is not None:
            try: self.stream.stop()
            finally: self.stream.close()
        if hasattr(self,'thread'): self.thread.join(timeout=2)


class Desktop:
    def __init__(self,root):
        self.root=root; self.cap=Capture(); self.events=queue.Queue(); self.busy=False; self.recording=False; self.job=None; self.closing=False; self.file_frame=None; self.file_roi=None; self.file_stats=None; self.file_lock=threading.Lock()
        root.title('AVSR Studio 3.0 | Live recognition & dataset recorder'); root.geometry('1180x800'); root.minsize(960,700)
        root.configure(bg='#eef2f7'); style=ttk.Style(root); style.theme_use('clam')
        style.configure('TButton',padding=8,font=('Segoe UI',10)); style.configure('TLabel',font=('Segoe UI',10)); style.configure('TNotebook.Tab',padding=(16,10)); style.configure('Horizontal.TProgressbar',background='#15967b',troughcolor='#dbe5ed')
        header=tk.Frame(root,bg='#16344d',padx=20,pady=15); header.pack(fill='x')
        tk.Label(header,text='AVSR Studio',font=('Segoe UI',23,'bold'),fg='white',bg='#16344d').pack(anchor='w')
        tk.Label(header,text='Audio-visual speech recognition  /  MFCC · DCT · Late fusion',fg='#c6d9e8',bg='#16344d',font=('Segoe UI',11)).pack(anchor='w')
        body=ttk.Frame(root,padding=16); body.pack(fill='both',expand=True); body.columnconfigure(0,weight=3); body.columnconfigure(1,weight=2); body.rowconfigure(0,weight=1)
        left=ttk.Frame(body); left.grid(row=0,column=0,sticky='nsew',padx=(0,14)); left.rowconfigure(1,weight=1); left.columnconfigure(0,weight=1)
        self.source_title=tk.StringVar(value='LIVE CAMERA'); ttk.Label(left,textvariable=self.source_title,font=('Segoe UI',11,'bold')).grid(row=0,column=0,sticky='w',pady=(0,8))
        self.preview=tk.Label(left,text='Connecting camera…',bg='#101d2b',fg='white'); self.preview.grid(row=1,column=0,sticky='nsew')
        self.stats=tk.StringVar(value='Frame: —     FPS: —     Duration: 0.00 s'); ttk.Label(left,textvariable=self.stats).grid(row=2,column=0,sticky='w',pady=8)
        self.level=tk.StringVar(value='Microphone: —'); ttk.Label(left,textvariable=self.level).grid(row=3,column=0,sticky='w')
        self.meter=ttk.Progressbar(left,maximum=60); self.meter.grid(row=4,column=0,sticky='ew',pady=(5,8))
        self.track_status=tk.StringVar(value='Tracking: starting'); ttk.Label(left,textvariable=self.track_status).grid(row=5,column=0,sticky='w')
        self.roi_view=tk.Label(left,text='Mouth ROI',bg='#101d2b',fg='white',width=16,height=3); self.roi_view.grid(row=6,column=0,sticky='w',pady=4)
        right=ttk.Frame(body); right.grid(row=0,column=1,sticky='nsew'); self.tabs=ttk.Notebook(right); self.tabs.pack(fill='both',expand=True)
        live=ttk.Frame(self.tabs,padding=14); rec=ttk.Frame(self.tabs,padding=14); self.tabs.add(live,text='Live recognition'); self.tabs.add(rec,text='Training recorder'); upload=ttk.Frame(self.tabs,padding=14); self.tabs.add(upload,text='Video file test')
        self.recognition_mode=tk.StringVar(value='Audio + video')
        self.mode_selectors=[]
        for tab in (live,upload):
            ttk.Label(tab,text='Recognition mode').pack(anchor='w')
            selector=ttk.Combobox(tab,textvariable=self.recognition_mode,values=('Audio + video','Video only'),state='readonly')
            selector.pack(fill='x',pady=(4,10)); self.mode_selectors.append(selector)
        ttk.Label(live,text='Recognised name',font=('Segoe UI',12,'bold')).pack(anchor='w')
        self.pred=tk.StringVar(value='—'); tk.Label(live,textvariable=self.pred,font=('Segoe UI',29,'bold'),fg='#087d65',bg='#ffffff',wraplength=290,pady=18).pack(fill='x',pady=10)
        self.model_status=tk.StringVar(value='Model: '+('file available' if (cfg.MODELS_DIR/'late_fusion.joblib').exists() else 'not trained')); ttk.Label(live,textvariable=self.model_status,wraplength=290).pack(anchor='w')
        ttk.Label(live,text='Press Start, speak one name, then Stop. Recognition runs after capture.',wraplength=290).pack(anchor='w',pady=14)
        ttk.Label(rec,text='Spoken name / class',font=('Segoe UI',11,'bold')).pack(anchor='w')
        labels=sorted(p.name for p in cfg.DATA_DIR.iterdir() if p.is_dir() and not p.name.startswith('.')) if cfg.DATA_DIR.exists() else []
        self.label=tk.StringVar(value=labels[0] if labels else 'Aaron'); self.filename=tk.StringVar(); self.combo=ttk.Combobox(rec,textvariable=self.label,values=labels); self.combo.pack(fill='x',pady=(5,12)); self.combo.bind('<<ComboboxSelected>>',lambda e:self.auto_name())
        ttk.Label(rec,text='Recording filename (.mp4)').pack(anchor='w'); self.entry=ttk.Entry(rec,textvariable=self.filename); self.entry.pack(fill='x',pady=5); ttk.Button(rec,text='Suggest next filename',command=self.auto_name).pack(anchor='w')
        self.saved=tk.StringVar(value='No recording saved yet.'); ttk.Label(rec,textvariable=self.saved,wraplength=300).pack(anchor='w',pady=12)
        ttk.Label(rec,text='Saved to data/new_recordings/<name>/ to preserve the current evaluation split. Audio is embedded in MP4.',wraplength=300).pack(anchor='w'); self.auto_name()
        self.file_path=tk.StringVar(value=''); self.file_pred=tk.StringVar(value='—')
        ttk.Label(upload,text='Select a recorded spoken name',font=('Segoe UI',11,'bold')).pack(anchor='w')
        self.browse_btn=ttk.Button(upload,text='Browse video…',command=self.browse); self.browse_btn.pack(fill='x',pady=8)
        ttk.Label(upload,textvariable=self.file_path,wraplength=300).pack(anchor='w')
        ttk.Label(upload,text='Recognised name').pack(anchor='w',pady=(16,0))
        tk.Label(upload,textvariable=self.file_pred,font=('Segoe UI',26,'bold'),fg='#087d65',bg='white',wraplength=290,pady=12).pack(fill='x')
        ttk.Label(upload,text='Start analyses the complete clip. Preview shows tracking. Video only ignores audio; audio is not played through speakers.',wraplength=300).pack(anchor='w',pady=10)
        controls=ttk.Frame(right); controls.pack(fill='x',pady=12); self.start_btn=ttk.Button(controls,text='▶ Start',command=self.start); self.start_btn.pack(side='left',fill='x',expand=True); self.stop_btn=ttk.Button(controls,text='■ Stop',command=self.stop,state='disabled'); self.stop_btn.pack(side='left',fill='x',expand=True,padx=5); self.reset_btn=ttk.Button(controls,text='Reset',command=self.reset); self.reset_btn.pack(side='left')
        self.status=tk.StringVar(value='Connecting devices…'); ttk.Label(right,textvariable=self.status,wraplength=330).pack(fill='x',pady=4)
        ttk.Label(right,text='Maximum capture: 5 seconds  |  Space: start/stop',wraplength=330).pack(anchor='w')
        root.protocol('WM_DELETE_WINDOW',self.close); root.bind('<space>',self.space)
        try: self.cap.open(); self.status.set('Ready when camera preview appears.')
        except Exception as exc: self.status.set('Device error: '+str(exc)); self.start_btn.configure(state='disabled')
        self.tracking=PreviewTracker(self.cap); self.tick()
    def browse(self):
        path=filedialog.askopenfilename(filetypes=[("Video files","*.mp4 *.avi *.mov *.mkv"),("All files","*.*")])
        if path:
            self.file_path.set(path); self.file_pred.set("—")
            with self.file_lock: self.file_frame=None; self.file_roi=None; self.file_stats=None
    def auto_name(self):
        try: self.filename.set(next_filename(self.label.get()))
        except ValueError as exc: self.saved.set(str(exc))
    def space(self,event):
        if isinstance(event.widget,(ttk.Entry,ttk.Combobox,ttk.Button)): return
        if self.recording: self.stop()
        elif not self.busy: self.start()
        return 'break'
    def reset(self):
        if not self.busy and not self.recording: self.pred.set('—'); self.file_pred.set('—'); self.status.set('Ready.')
    def start(self):
        if self.busy or self.recording: return
        try:
            mode=self.tabs.index(self.tabs.select()); target=None
            if mode==2:
                path=Path(self.file_path.get())
                if not path.is_file(): raise ValueError('Browse for a video first.')
                if not (cfg.MODELS_DIR/'late_fusion.joblib').is_file(): raise ValueError('Train with 02_train_evaluate.py first.')
                self.job=(2,path,self.recognition_mode.get()); self.busy=True; self.file_pred.set('—'); self.status.set('Analysing uploaded video…'); self.set_controls()
                threading.Thread(target=self.process_file,args=(path,self.job[2]),daemon=True).start(); return
            if mode==0 and not (cfg.MODELS_DIR/'late_fusion.joblib').is_file(): raise ValueError('Train with 02_train_evaluate.py first.')
            if mode==1:
                label=safe_name(self.label.get()); name=safe_name(self.filename.get().removesuffix('.mp4')); target=STAGING/label/(name+'.mp4')
                if target.exists(): raise FileExistsError('Filename already exists; choose another.')
                for folder in cfg.DATA_DIR.iterdir() if cfg.DATA_DIR.exists() else []:
                    if folder.is_dir() and folder.name.casefold()==label.casefold() and any(p.stem.casefold()==name.casefold() for p in folder.iterdir()): raise FileExistsError('Filename already exists in original dataset.')
            recognition=self.recognition_mode.get() if mode==0 else 'Audio + video'
            if recognition!='Video only' and self.cap.stream is None: raise ValueError('Microphone unavailable. Select Video only or reconnect microphone and restart. '+str(self.cap.mic_error or ''))
            self.cap.start(capture_audio=recognition!='Video only'); self.job=(mode,target,recognition); self.recording=True; self.pred.set('—'); self.status.set('Recording — speak now.'); self.set_controls()
        except Exception as exc: self.status.set(str(exc))
    def set_controls(self):
        locked=self.busy or self.recording
        mode=self.tabs.index(self.tabs.select()); ready=bool(self.file_path.get()) if mode==2 else self.cap.camera_ready and not self.cap.error
        self.start_btn.configure(state='disabled' if locked or not ready else 'normal'); self.browse_btn.configure(state='disabled' if locked else 'normal'); self.stop_btn.configure(state='normal' if self.recording else 'disabled'); self.reset_btn.configure(state='disabled' if locked else 'normal')
        for selector in self.mode_selectors: selector.configure(state='disabled' if locked else 'readonly')
        self.combo.configure(state='disabled' if locked else 'normal'); self.entry.configure(state='disabled' if locked else 'normal')
        for i in range(3): self.tabs.tab(i,state='disabled' if locked and i!=self.job[0] else 'normal')
    def stop(self):
        if not self.recording: return
        snapshot=self.cap.stop(); self.recording=False; self.busy=True; self.status.set('Processing capture…'); self.set_controls()
        threading.Thread(target=self.process,args=(self.job,snapshot),daemon=True).start()
    def process(self,job,snapshot):
        mode,target,recognition=job; frames,blocks,faults,sr,start,end=snapshot
        try:
            if mode==0 and recognition=='Video only':
                import joblib
                from landmark_tracker import MouthTracker
                from visual_only import predict_visual_live
                bundle=joblib.load(cfg.MODELS_DIR/'late_fusion.joblib'); tracker=MouthTracker()
                try: crops=[(t,tracker.locate(frame)[1]) for t,frame in frames]
                finally: tracker.close()
                name=predict_visual_live(bundle,crops,start,end)
                self.events.put(('pred',name)); return
            audio=validate_capture(*snapshot)
            if mode==1:
                path=save_mp4(frames,audio,sr,start,target); self.events.put(('saved',str(path)))
            else:
                import joblib
                from live_core import MouthTracker,make_live_clip,predict
                bundle=joblib.load(cfg.MODELS_DIR/'late_fusion.joblib'); tracker=MouthTracker()
                try: crops=[(t,tracker.locate(frame)[1]) for t,frame in frames]
                finally: tracker.close()
                result=predict(bundle,make_live_clip(audio,sr,crops,start,end)); self.events.put(('pred',result['Late fusion']))
        except Exception as exc: self.events.put(('error',str(exc)))
    def process_file(self,path,recognition):
        cap=None; tracker=None
        try:
            import joblib
            from avsr_core import read_audio, load_clip
            from landmark_tracker import MouthTracker
            from live_core import predict
            audio=None if recognition=='Video only' else read_audio(path); cap=cv2.VideoCapture(str(path)); fps=cap.get(cv2.CAP_PROP_FPS)
            if not cap.isOpened() or not np.isfinite(fps) or fps<=0: raise ValueError('Unreadable video or invalid FPS.')
            tracker=MouthTracker(); i=0
            while True:
                ok,frame=cap.read()
                if not ok: break
                if i>=cfg.MAX_VIDEO_FRAMES: raise ValueError('Clip too long.')
                display,roi=tracking_view(tracker,frame); t=i/fps; h,w=frame.shape[:2]
                a=int(t*cfg.SAMPLE_RATE); b=int((t+.1)*cfg.SAMPLE_RATE)
                with self.file_lock:
                    self.file_frame=display; self.file_roi=roi; self.file_stats=(w,h,fps,t,audio_db(audio[a:b]) if audio is not None else -60.)
                i+=1
                # Give the GUI time to display frames; not synchronised audio playback.
                time.sleep(min(.05,1/fps))
            cap.release(); cap=None; tracker.close(); tracker=None
            bundle=joblib.load(cfg.MODELS_DIR/'late_fusion.joblib')
            if recognition=='Video only':
                from visual_only import predict_visual_file
                name=predict_visual_file(bundle,path)
            else:
                name=predict(bundle,load_clip(path,'unknown'))['Late fusion']
            self.events.put(('file_pred',name))
        except Exception as exc: self.events.put(('error',str(exc)))
        finally:
            if cap is not None: cap.release()
            if tracker is not None: tracker.close()

    def tick(self):
        if self.closing: return
        with self.cap.lock:
            frame=self.cap.latest; db=self.cap.db; fps=self.cap.fps; active=self.cap.active; started=self.cap.started; ended=self.cap.ended
        mode=self.tabs.index(self.tabs.select()); roi=None
        if mode==2:
            self.tracking.enabled.clear(); self.source_title.set('UPLOADED VIDEO')
            with self.file_lock: frame=self.file_frame; roi=self.file_roi; info=self.file_stats
            if info is not None: _,_,fps,duration,db=info
            else: fps=duration=0; db=-60.
        else:
            self.source_title.set('LIVE CAMERA')
            if self.busy: self.tracking.enabled.clear()
            else: self.tracking.enabled.set()
            with self.tracking.lock: tracked=self.tracking.latest
            if tracked is not None: frame,roi=tracked
            duration=(time.monotonic()-started if active else ended-started) if started else 0
        self.track_status.set('Tracking: mouth detected' if roi is not None else ('Tracking: '+self.tracking.error if mode!=2 and self.tracking.error else 'Tracking: waiting for valid face / mouth'))
        if roi is not None:
            small=cv2.resize(roi,(96,96)); rgb_roi=cv2.cvtColor(small,cv2.COLOR_GRAY2RGB)
            self.roi_photo=tk.PhotoImage(data=b'P6\n96 96\n255\n'+rgb_roi.tobytes(),format='PPM'); self.roi_view.configure(image=self.roi_photo,text='',width=96,height=96)
        else: self.roi_view.configure(image='',text='Mouth ROI',width=16,height=3)
        if frame is None: self.preview.configure(image='',text='Select a video and press Start' if mode==2 else 'Connecting camera…')
        if frame is not None:
            h,w=frame.shape[:2]; scale=min(max(1,self.preview.winfo_width())/w,max(1,self.preview.winfo_height())/h,1.0)
            img=cv2.resize(frame,(max(1,int(w*scale)),max(1,int(h*scale)))); rgb=cv2.cvtColor(img,cv2.COLOR_BGR2RGB); ih,iw=rgb.shape[:2]
            self.photo=tk.PhotoImage(data=f'P6\n{iw} {ih}\n255\n'.encode()+rgb.tobytes(),format='PPM'); self.preview.configure(image=self.photo,text='')
            self.stats.set(f'Frame: {w} × {h} px    FPS: {fps:.1f}    Duration: {max(0,duration):.2f} s')
        self.level.set(f'{"File audio" if mode==2 else "Microphone"} RMS: {db:.1f} dBFS'+('  |  clipping risk' if db>-3 else '')); self.meter['value']=min(60,max(0,db+60))
        if mode!=1 and self.recognition_mode.get()=='Video only':
            self.level.set('Audio not used — visual-only recognition'); self.meter['value']=0
        elif mode!=2 and self.cap.stream is None:
            self.level.set('Microphone unavailable'); self.meter['value']=0
        if self.recording and (not active or self.cap.error): self.stop()
        try:
            kind,value=self.events.get_nowait(); self.busy=False
            if kind=='pred': self.pred.set(value.title()); self.status.set(self.job[2]+' recognition complete.'); print('Recognised name:',value)
            elif kind=='file_pred': self.file_pred.set(value.title()); self.status.set(self.job[2]+' file recognition complete.'); print('Video recognised name:',value)
            elif kind=='saved': self.saved.set('Saved: '+value); self.status.set('Recording saved successfully.'); self.auto_name(); print('Saved:',value)
            else: self.status.set('Capture rejected: '+value); print('Capture rejected:',value)
        except queue.Empty: pass
        if self.cap.error and not self.busy and mode!=2: self.status.set(self.cap.error)
        self.set_controls(); self.root.after(60,self.tick)
    def close(self):
        if self.busy:
            messagebox.showinfo('Processing','Wait for the current capture to finish.'); return
        self.closing=True
        try: self.tracking.close(); self.cap.close()
        finally: self.root.destroy()


def main():
    root=tk.Tk(); Desktop(root); root.mainloop()

if __name__=='__main__': main()
