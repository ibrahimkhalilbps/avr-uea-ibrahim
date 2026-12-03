
import cv2 as cv
from avsr_core import find_dataset,MouthTracker
from dataset_split import verified_split
pairs=[(p,l) for p,l,part in verified_split() if part == "training"]
if not pairs: raise SystemExit('Add videos to data/recordings')
tracker=MouthTracker(); cap=cv.VideoCapture(str(pairs[0][0]))
try:
    while True:
        ok,frame=cap.read()
        if not ok: break
        box,roi=tracker.locate(frame)
        if box is not None:
            x,y,w,h=box; cv.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),2)
            cv.imshow('Mouth ROI',cv.resize(roi,(256,256)))
        tracker.draw(frame)
        cv.imshow('Recording preview',frame)
        if cv.waitKey(30)&255==ord('q'): break
finally: cap.release(); tracker.close(); cv.destroyAllWindows()
