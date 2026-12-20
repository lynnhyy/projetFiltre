import cv2
import numpy as np
import mediapipe as mp #Only if we use mediapipe

#----------- GLOBAL VARIABLES -----------

diamonds = [] #diamonds list to store the positions and speeds of falling diamonds

#Smoothing variables for body and face 
smooth_body = None
smooth_lowerbody = None
smooth_upperbody = None
smooth_face = None
ALPHA = 0.25

#smoothing variables for eyes
smooth_left_eye = None
smooth_right_eye = None
ALPHA_EYE = 0.35

# Menu options (toggleable via keyboard)
show_crown = True
show_dollars = True
show_diamonds = True
show_filter = True
choice_crown = 1
# --------------------------- Functions ---------------------------

def add_diamond(vid, diamond):
    global diamonds
    """
    Generate random positions for diamonds : x, y, speed of falling, and add it to the diamonds list
    vid : video capture object to get the frame dimensions
    diamond : image of the diamond to get its dimensions
    """
    x = np.random.randint(0, vid.get(cv2.CAP_PROP_FRAME_WIDTH) - diamond.shape[1])
    y = np.random.randint(-vid.get(cv2.CAP_PROP_FRAME_HEIGHT), 0)
    speed = np.random.randint(1, 10)
    diamonds.append([x, y, speed])


def add_element_to_frame(frame, element, x_offset, y_offset):
    """
    Add an element (image with alpha channel) to the frame at the specified position (x_offset, y_offset)
    frame : the video frame where the element will be added
    element : the image to be added (can have an alpha channel for transparency)
    """
    # Get coordinates to place the element on the frame, be sure they are in the frame boundaries
    x1 = max(x_offset, 0)
    y1 = max(y_offset, 0)
    x2 = min(x_offset + element.shape[1], frame.shape[1])
    y2 = min(y_offset + element.shape[0], frame.shape[0])

    # Place the element on the frame only if the coordinates are valid
    if x1 < x2 and y1 < y2:
        # Crop the element to fit within the frame boundaries
        elem_x1 = x1 - x_offset
        elem_y1 = y1 - y_offset
        elem_x2 = elem_x1 + (x2 - x1)
        elem_y2 = elem_y1 + (y2 - y1)
        elem_crop = element[elem_y1:elem_y2, elem_x1:elem_x2]

        # Place the element on the frame
        if elem_crop.shape[2] == 4:
            # If alpha channel, add the element RGB channels to the frame with the transparency effect (alpha blending)
            alpha = elem_crop[:, :, 3] / 255.0
            alpha_inv = 1.0 - alpha
            for c in range(3):
                frame[y1:y2, x1:x2, c] = (alpha * elem_crop[:, :, c] + alpha_inv * frame[y1:y2, x1:x2, c])
        else:
            frame[y1:y2, x1:x2] = elem_crop


def smooth_single_element(elems, smooth):
    """
        Smooth position of the element to avoid jittering (more stable) assuming we are tracking a single element
        Return the smoothed coordinates of the element (x, y, w, h) or None if no element is detected
        elems : list of detected elements (faces, eyes, etc.) with their coordinates and sizes
    """
    global ALPHA
    if len(elems) > 0:
        # Find the largest element(assuming it's the main subject)
        x, y, w, h = max(elems, key=lambda e: e[2] * e[3])

        if smooth is None:
            smooth = [float(x), float(y), float(w), float(h)]
        else:
            smooth[0] = ALPHA * x + (1 - ALPHA) * smooth[0]
            smooth[1] = ALPHA * y + (1 - ALPHA) * smooth[1]
            smooth[2] = ALPHA * w + (1 - ALPHA) * smooth[2]
            smooth[3] = ALPHA * h + (1 - ALPHA) * smooth[3]
    else:
        # If no element is detected, we can choose to keep the last known position or reset it. Here, we reset it.
        smooth = None
    return smooth


def make_gold(element):
    """
    Change the color of an element to gold by modifying RGB channels
    element : image to be modified (BGR format)
    """
    gold_element = element.copy()

    gray = cv2.cvtColor(element[:, :, :3], cv2.COLOR_BGR2GRAY) / 255.0

    # Gold in BGR format
    gold_element[:, :, 0] = (gray * 0).astype(np.uint8)
    gold_element[:, :, 1] = (gray * 215).astype(np.uint8)
    gold_element[:, :, 2] = (gray * 255).astype(np.uint8)

    return gold_element


def check_collision(d, diamond, smooth):
    """Check collision between a diamond and a smooth object
        d = diamond object with location data
        diamond = diamond image (PNG)
        smooth = smooth object to check collision with
    """
    if smooth is None:
        return False
    
    x, y, w, h = map(int, smooth)
    return (
        d[0] < x + w and
        d[0] + diamond.shape[1] > x and
        d[1] < y + h and
        d[1] + diamond.shape[0] > y
    )


def draw_menu(frame):
    """
    Draw a semi-transparent overlay menu showing active filter options and keyboard shortcuts
    frame : the video frame where the menu will be drawn
    """
    options = [
        f"[1] Couronne : {'ON' if show_crown else 'OFF'}",
        f"  - Mode 'a' ou 'b'",
        f"[2] Dollars  : {'ON' if show_dollars else 'OFF'}",
        f"[3] Diamants : {'ON' if show_diamonds else 'OFF'}",
        f"[4] Sepia Filter : {'ON' if show_filter else 'OFF'}",
        "[Q] Quitter"
    ]

    # Fond semi-transparent pour que le texte reste lisible
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (220, 170), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

    y = 32
    for text in options:
        color = (0, 255, 0) if "ON" in text else (200, 200, 200)
        cv2.putText(frame, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
        y += 25


def main():
    global diamonds, smooth_left_eye, smooth_right_eye, ALPHA_EYE, smooth_body, smooth_face, smooth_upperbody, smooth_lowerbody, show_crown, show_dollars, show_diamonds, show_filter, choice_crown


    # Load Haar cascades for face and eye detection
    face_cascade = cv2.CascadeClassifier('haarcascade/haarcascade_frontalface_alt.xml')
    eyes_cascade = cv2.CascadeClassifier('haarcascade/haarcascade_eye_tree_eyeglasses.xml')

    #Detection intersection with body haarcascades (solution 2)
    body_cascade = cv2.CascadeClassifier('haarcascade/haarcascade_fullbody.xml')
    lowerbody_cascade = cv2.CascadeClassifier('haarcascade/haarcascade_lowerbody.xml')
    upperbody_cascade = cv2.CascadeClassifier('haarcascade/haarcascade_upperbody.xml')

    ## MediaPipe
    # Initialize MediaPipe pose for body pose detection and hand uo detectioin (diamonds falling effect)
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path="landmarker/pose_landmarker_full.task"),
        running_mode=mp.tasks.vision.RunningMode.VIDEO
    )
    landmarker = mp.tasks.vision.PoseLandmarker.create_from_options(options)
    ####

    vid = cv2.VideoCapture('video1.mp4')

    #-----Read images with alpha channel
    crown1 = cv2.imread('images/couronne.png', cv2.IMREAD_UNCHANGED)
    crown2 = cv2.imread('images/couronne2.png', cv2.IMREAD_UNCHANGED)
    dollar= cv2.imread('images/dollarsign.png', cv2.IMREAD_UNCHANGED)
    diamond = cv2.imread('images/diamond.png', cv2.IMREAD_UNCHANGED)
    diamond = cv2.resize(diamond, (50, 50))  # Resize diamond to a smaller size 

    # #First effect of diamond - to test effect
    # for i in range(10):
    #     add_diamond(vid, diamond)

    if not vid.isOpened():
        raise RuntimeError("Impossible d'ouvrir la vidéo")

    # ----------------------------- Main video looop -----------------------------
    frame_number = 0 #used with MediaPipe
    diamond_timer = 0 #to add a delay between diamonds when hand up
    while vid.isOpened():
        ret, frame = vid.read()
        if not ret:
            break
        diamond_timer+=1

        #---------------- Detect body eyes and faces ---------------------
        # Convert into grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Body 
        ### Solution 1 - MediaPipe
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        #Poses
        image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )
        poses = landmarker.detect_for_video(image, frame_number)
        frame_number += 1
        ###

        # ### Solution 2 - Haarcascades
        # bodys = body_cascade.detectMultiScale(gray, 1.1, 4, minSize=(60, 60)) #img, scale_factor, neighbours, minSize
        # upperbodys = upperbody_cascade.detectMultiScale(gray, 1.1, 4, minSize=(60, 60)) #img, scale_factor, neighbours, minSize
        # lowerbodys = lowerbody_cascade.detectMultiScale(gray, 1.1, 4, minSize=(60, 60)) #img, scale_factor, neighbours, minSize
        # ###   

        #Faces
        faces = face_cascade.detectMultiScale(gray, 1.25, 5, minSize=(60, 60)) #img, scale_factor, neighbours, minSize => factor higher because many false positive with 1.1

        #Search for eyes only in the detected faces
        valid_eyes = []
        for (x_face, y_face, w_face, h_face) in faces:
            roi_gray = gray[y_face:y_face + h_face, x_face:x_face + w_face]
            eyes = eyes_cascade.detectMultiScale(roi_gray, 1.1, 4)
            for (x_eye, y_eye, w_eye, h_eye) in eyes:
                valid_eyes.append((x_face + x_eye, y_face + y_eye, w_eye, h_eye))

        #Smooth body and face (more stable position)
        # #### Solution 2 - Haarcascades (body)
        # smooth_body = smooth_single_element(bodys, smooth_body)
        # smooth_upperbody = smooth_single_element(upperbodys, smooth_upperbody)
        # smooth_lowerbody = smooth_single_element(lowerbodys, smooth_lowerbody)
        ###

        smooth_face = smooth_single_element(faces, smooth_face)

        #----------------------------- Add diamonds falling effect --------------------------
        if show_diamonds:
            #---------- Add diamond if hand up
            #Detect hands up
            #Here with Mediapipe, can be done with a special haarcasade for hand recognition and calculate position (but less acurate and we don't have the haarcascade)
            if poses.pose_landmarks:
                landmarks = poses.pose_landmarks[0]
                # Left side
                left_shoulder = landmarks[11]
                left_wrist = landmarks[15]

                # Right side
                right_shoulder = landmarks[12]
                right_wrist = landmarks[16]

                left_hand_up = left_wrist.y < left_shoulder.y
                right_hand_up = right_wrist.y < right_shoulder.y

                #Add a diamond to the list if hand up, and at least 10 frames had run
                if (left_hand_up or right_hand_up) and diamond_timer >= 10:
                    diamond_timer = 0
                    add_diamond(vid, diamond)

            for d in diamonds:
                #---------------Update position of diamonds
                d[1] += d[2]

                #---------------If there is a collision with the body, we want to change diamond color
                collision = False

                ####
                #----- Solution 1 : with mediaPipe (more precise but not teached)
                # If someone detected 
                if poses.pose_landmarks:
                    landmarks = poses.pose_landmarks[0]
                    for lm in landmarks:
                        x = int(lm.x * frame.shape[1])
                        y = int(lm.y * frame.shape[0])

                        if abs(d[0] - x) < 80 and abs(d[1] - y) < 80:
                            collision = True
                            break
                ###
                ####
                # #----- Solution 2 : with Haarcascade
                # # Search collision with somebody with haarcascade (full body or upperbody or lowerbody or face -> approximative)
                # # Full body detected
                # collision = check_collision(d, diamond, smooth_body) or \
                #     check_collision(d, diamond, smooth_upperbody) or \
                #     check_collision(d, diamond, smooth_lowerbody) or \
                #     check_collision(d, diamond, smooth_face)
                ###
                
                #Change color if collision
                if collision:
                    diamond_display = make_gold(diamond)
                else:
                    diamond_display = diamond
                    
                add_element_to_frame(frame, diamond_display, d[0], d[1])

        
        #------------------------- Crown overlay----------------------------
        if show_crown and smooth_face is not None:
            if smooth_face is not None:
                if choice_crown == 1:
                    crown = crown1
                else:
                    crown=crown2

                #Get the smoothed face coordinates
                x_face, y_face, w_face, h_face = map(int, smooth_face)

                #Resize the crown to fit the width of the face
                crown_w = int(w_face * 1.1)
                ratio = crown.shape[0] / crown.shape[1]
                crown_h = int(crown_w * ratio)

                x_offset = int(x_face - (crown_w - w_face) / 2)
                y_offset = int(y_face - crown_h * 0.85)

                resized_crown = cv2.resize(crown, (crown_w, crown_h))

                #Add the crown on the frame
                add_element_to_frame(frame, resized_crown, x_offset, y_offset)


        #---------------------------- Smoothing eyes (more stable) -----------------------------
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


        #------------------------------ Dollar overlay on eyes -----------------------------
        if show_dollars:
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

                    #Add dollar on the eye
                    add_element_to_frame(frame, resized_dollar, x_offset, y_offset)


        #------------------------------ Display the frame -----------------------------

        #-----Add filter
        if show_filter:
            sepia = np.array([
                [0.272, 0.534, 0.131],
                [0.349, 0.686, 0.168],
                [0.393, 0.769, 0.189]
            ])

            frame = cv2.transform(frame, sepia)

        #------Menu
        draw_menu(frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('1'):
            show_crown = not show_crown
        elif key == ord('2'):
            show_dollars = not show_dollars
        elif key == ord('3'):
            show_diamonds = not show_diamonds
        elif key == ord('4'):
            show_filter = not show_filter
        elif key == ord('a'):
            choice_crown = 1
        elif key == ord('b'):
            choice_crown = 2
            
        #----Get RGB image 
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        frame = np.clip(frame, 0, 255).astype(np.uint8)

        cv2.imshow('frame', frame)

        #----Quit with q
        if cv2.waitKey(1) == ord('q'):
            break

    vid.release()
    cv2.destroyAllWindows()


main()