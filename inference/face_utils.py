"""Shared face detection, padded crops and single-face temporal smoothing."""
import cv2
import numpy as np
from collections import deque


def padded_box(box, shape):
    x,y,w,h = map(int,box)
    H,W = shape[:2]
    return (max(0,x-int(.18*w)), max(0,y-int(.10*h)),
            min(W,x+w+int(.18*w)), min(H,y+h+int(.30*h)))


def detect_faces(frame, cascade):
    gray = cv2.equalizeHist(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    return cascade.detectMultiScale(gray, scaleFactor=1.08, minNeighbors=4, minSize=(60,60))


def overlap(a,b):
    x,y,w,h = a; X,Y,W,H = b
    inter = max(0,min(x+w,X+W)-max(x,X))*max(0,min(y+h,Y+H)-max(y,Y))
    return inter / max(1,w*h+W*H-inter)


class Smoother:
    def __init__(self, window=5):
        self.values=deque(maxlen=window)
        self.box=None
    def reset(self):
        self.values.clear(); self.box=None
    def update(self, box, probs):
        if self.box is None or overlap(self.box,box)<.3:
            self.reset()
        self.box=tuple(box)
        self.values.append(np.asarray(probs,dtype=float))
        return np.mean(self.values,axis=0)
