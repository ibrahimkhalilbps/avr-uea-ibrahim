import sounddevice as sd
import cv2
print(sd.query_devices())
print('Default devices:',sd.default.device)
for index in range(3):
    cap=cv2.VideoCapture(index)
    print('Camera',index,'available:',cap.isOpened())
    cap.release()
