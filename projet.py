import cv2
import numpy as np

face_cascade = cv2.CascadeClassifier('haarcascade/haarcascade_frontalface_alt.xml')
vid = cv2.VideoCapture(0)

if not vid.isOpened():
    raise RuntimeError("Impossible d'ouvrir la vidéo")