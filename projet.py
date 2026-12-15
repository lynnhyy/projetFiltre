import cv2
import numpy as np

face_cascade = cv2.CascadeClassifier('haarcascade/haarcascade_frontalface_alt.xml')
eyes_cascade = cv2.CascadeClassifier('haarcascade/haarcascade_eye_tree_eyeglasses.xml')

vid = cv2.VideoCapture(0)

if not vid.isOpened():
    raise RuntimeError("Impossible d'ouvrir la vidéo")

while vid.isOpened():
    ret, frame = vid.read()
    if not ret:
        break

    #-----Detect eyes and faces
    # Convert into grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces and eyes
    #faces = face_cascade.detectMultiScale(gray, 1.1, 4)
    #eyes = eyes_cascade.detectMultiScale(gray, 1.1, 4) #img, scale_factor, neighbours  => factor higher because many false positive with 1.1

    # #Eyes are valid only if in one of the faces
    # valid_eyes = []
    # for (x_face, y_face, w_face, h_face) in faces:
    #     for (x_eye, y_eye, w_eye, h_eye) in eyes:
    #         if (x_eye >= x_face and
    #             y_eye >= y_face and
    #             x_eye + w_eye <= x_face + w_face and
    #             y_eye + h_eye <= y_face + h_face):
    #             valid_eyes.append((x_eye, y_eye, w_eye, h_eye))


    #-----TODO : Add images



    #----Get RGB image 
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    frame = np.clip(frame, 0, 255).astype(np.uint8)

    #---- Add Filter 
    #TODO : choose filter
    # gray_sketch, color_sketch = cv2.pencilSketch(frame)
    # cv2.imshow('frame', color_sketch)

    cv2.imshow('frame', frame)
    if cv2.waitKey(1) == ord('q'):
        break

vid.release()
cv2.destroyAllWindows()