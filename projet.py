import cv2
import numpy as np

#Smoothing variables for face and eyes
smooth_face = None
ALPHA = 0.25

smooth_left_eye = None
smooth_right_eye = None
ALPHA_EYE = 0.35

# Load Haar cascades for face and eye detection
face_cascade = cv2.CascadeClassifier('haarcascade/haarcascade_frontalface_alt.xml')
eyes_cascade = cv2.CascadeClassifier('haarcascade/haarcascade_eye_tree_eyeglasses.xml')


vid = cv2.VideoCapture('video1.mp4')

#-----TODO : Add images
crown = cv2.imread('images/couronne.png', cv2.IMREAD_UNCHANGED)
dollar= cv2.imread('images/dollarsign.png', cv2.IMREAD_UNCHANGED)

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
    faces = face_cascade.detectMultiScale(gray, 1.25, 5, minSize=(60, 60)) #img, scale_factor, neighbours, minSize => factor higher because many false positive with 1.1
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

    #Search for eyes only in the detected faces
    valid_eyes = []
    for (x_face, y_face, w_face, h_face) in faces:
        roi_gray = gray[y_face:y_face + h_face, x_face:x_face + w_face]
        eyes = eyes_cascade.detectMultiScale(roi_gray, 1.1, 4)
        for (x_eye, y_eye, w_eye, h_eye) in eyes:
            valid_eyes.append((x_face + x_eye, y_face + y_eye, w_eye, h_eye))

    
    # Smooth position of the face to avoid jittering
    if len(faces) > 0:
        # Find the largest face (assuming it's the main subject)
        x_f, y_f, w_f, h_f = max(faces, key=lambda f: f[2] * f[3])

        if smooth_face is None:
            smooth_face = [float(x_f), float(y_f), float(w_f), float(h_f)]
        else:
            smooth_face[0] = ALPHA * x_f + (1 - ALPHA) * smooth_face[0]
            smooth_face[1] = ALPHA * y_f + (1 - ALPHA) * smooth_face[1]
            smooth_face[2] = ALPHA * w_f + (1 - ALPHA) * smooth_face[2]
            smooth_face[3] = ALPHA * h_f + (1 - ALPHA) * smooth_face[3]
    else:
        #   
        # If no face is detected, we can choose to keep the last known position or reset it. Here, we reset it.
        smooth_face = None

    #Crown overlay
    if smooth_face is not None:
        x_face, y_face, w_face, h_face = map(int, smooth_face)

        crown_w = int(w_face * 1.1)
        ratio = crown.shape[0] / crown.shape[1]
        crown_h = int(crown_w * ratio)

        x_offset = int(x_face - (crown_w - w_face) / 2)
        y_offset = int(y_face - crown_h * 0.85)

        resized_crown = cv2.resize(crown, (crown_w, crown_h))

        x1 = max(x_offset, 0)
        y1 = max(y_offset, 0)
        x2 = min(x_offset + crown_w, frame.shape[1])
        y2 = min(y_offset + crown_h, frame.shape[0])

        if x1 < x2 and y1 < y2:
            crown_x1 = x1 - x_offset
            crown_y1 = y1 - y_offset
            crown_x2 = crown_x1 + (x2 - x1)
            crown_y2 = crown_y1 + (y2 - y1)
            crown_crop = resized_crown[crown_y1:crown_y2, crown_x1:crown_x2]
            if crown_crop.shape[2] == 4:
                alpha = crown_crop[:, :, 3] / 255.0
                alpha_inv = 1.0 - alpha
                for c in range(3):
                    frame[y1:y2, x1:x2, c] = (alpha * crown_crop[:, :, c] + alpha_inv * frame[y1:y2, x1:x2, c])
            else:
                frame[y1:y2, x1:x2] = crown_crop


    #--------WIP
    #Smoothing eyes
    upper_eyes = []
    if len(faces) > 0:
        x_f, y_f, w_f, h_f = max(faces, key=lambda f: f[2] * f[3])
        for (ex, ey, ew, eh) in valid_eyes:
            if x_f <= ex <= x_f + w_f and y_f <= ey <= y_f + int(h_f * 0.55):
                upper_eyes.append((ex, ey, ew, eh))

    if len(upper_eyes) >= 2:
        # Sort eyes by x-coordinate to determine left and right eyes
        upper_eyes = sorted(upper_eyes, key=lambda e: e[0])
        left_eye = upper_eyes[0]
        right_eye = upper_eyes[1]

        #LEFT EYE
        if smooth_left_eye is None:
            smooth_left_eye = list(map(float, left_eye))
        else:
            for i in range(4):
                smooth_left_eye[i] = ALPHA_EYE * left_eye[i] + (1 - ALPHA_EYE) * smooth_left_eye[i]

        #RIGHT EYE
        if smooth_right_eye is None:
            smooth_right_eye = list(map(float, right_eye))
        else:
            for i in range(4):
                smooth_right_eye[i] = ALPHA_EYE * right_eye[i] + (1 - ALPHA_EYE) * smooth_right_eye[i]
    else:
        #If less than 2 eyes are detected, we can choose to keep the last known positions or reset them. Here, we reset them.
        smooth_left_eye = None
        smooth_right_eye = None

    # Dollar overlay on eyes
    for eye_coords in (smooth_left_eye, smooth_right_eye):
        if eye_coords is not None:
            ex, ey, ew, eh = map(int, eye_coords)

            #Resize the dollar sign to fit the eye
            dollar_w = int(ew * 1.2)
            ratio_d = dollar.shape[0] / dollar.shape[1]
            dollar_h = int(dollar_w * ratio_d)

            #Calculate the position to place the dollar sign centered on the eye
            x_offset = int(ex + (ew - dollar_w) / 2)
            y_offset = int(ey + (eh - dollar_h) / 2)

            resized_dollar = cv2.resize(dollar, (dollar_w, dollar_h))

            x1 = max(x_offset, 0)
            y1 = max(y_offset, 0)
            x2 = min(x_offset + dollar_w, frame.shape[1])
            y2 = min(y_offset + dollar_h, frame.shape[0])

            if x1 < x2 and y1 < y2:
                d_x1 = x1 - x_offset
                d_y1 = y1 - y_offset
                d_x2 = d_x1 + (x2 - x1)
                d_y2 = d_y1 + (y2 - y1)

                dollar_crop = resized_dollar[d_y1:d_y2, d_x1:d_x2]

                if dollar_crop.shape[2] == 4:
                    alpha = dollar_crop[:, :, 3] / 255.0
                    alpha_inv = 1.0 - alpha
                    for c in range(3):
                        frame[y1:y2, x1:x2, c] = (alpha * dollar_crop[:, :, c] + alpha_inv * frame[y1:y2, x1:x2, c])
                else:
                    frame[y1:y2, x1:x2] = dollar_crop

            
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