"""MediaPipe used only for mouth localisation, never recognition features."""
import cv2
import numpy as np
import config as cfg

# Outer and inner lip contours in MediaPipe's face mesh topology.
OUTER=(61,185,40,39,37,0,267,269,270,409,291,375,321,405,314,17,84,181,91,146)
INNER=(78,191,80,81,82,13,312,311,310,415,308,324,318,402,317,14,87,178,88,95)

def mouth_box(points, width, height, padding=cfg.MOUTH_PADDING):
    """Square crop centred on lips, sized from mouth width to preserve opening changes."""
    p=np.asarray(points,dtype=float)[list(OUTER+INNER),:2]
    if not np.isfinite(p).all(): return None
    p=p*np.array([width,height]); lo=p.min(0); hi=p.max(0)
    span=hi-lo
    if span[0]<8 or span[1]<1: return None
    side=int(np.ceil(max(span)*(1+2*padding)))
    centre=(lo+hi)/2; x,y=np.floor(centre-side/2).astype(int)
    # Reject clipped crops rather than silently distort the mouth.
    if x<0 or y<0 or x+side>width or y+side>height: return None
    return int(x),int(y),side,side

class MouthTracker:
    def __init__(self):
        if not cfg.LANDMARK_MODEL.is_file():
            raise RuntimeError('Missing face_landmarker.task. Run 09_setup_landmarks.py first.')
        try:
            import mediapipe as mp
        except ImportError as exc:
            raise RuntimeError('Install MediaPipe in the Spyder Python environment.') from exc
        self.mp=mp
        vision=mp.tasks.vision
        self.detector=vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(cfg.LANDMARK_MODEL)),
            running_mode=vision.RunningMode.IMAGE,num_faces=1,
            min_face_detection_confidence=.5,min_face_presence_confidence=.5))
        self.face=None; self.points=None
    def locate(self, frame):
        self.face=None; self.points=None
        h,w=frame.shape[:2]
        rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
        result=self.detector.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB,data=rgb))
        if not result.face_landmarks: return None,None
        points=np.array([(p.x,p.y) for p in result.face_landmarks[0]])
        box=mouth_box(points,w,h)
        if box is None: return None,None
        self.points=points*np.array([w,h]); x,y,a,b=box
        lo=np.maximum(0,np.floor(self.points.min(0))).astype(int)
        hi=np.minimum([w-1,h-1],np.ceil(self.points.max(0))).astype(int)
        self.face=(*lo,*(hi-lo))
        gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        return box,gray[y:y+b,x:x+a].copy()
    def draw(self,frame):
        if self.points is not None:
            for ids in (OUTER,INNER):
                pts=np.rint(self.points[list(ids)]).astype(np.int32)
                cv2.polylines(frame,[pts],True,(0,200,255),1)
                for x,y in pts: cv2.circle(frame,(x,y),1,(0,255,255),-1)
    def close(self): self.detector.close()
