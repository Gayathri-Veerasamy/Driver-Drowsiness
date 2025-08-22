import dlib
import sys
import cv2
import time
import numpy as np
from scipy.spatial import distance as dist
from threading import Thread
import pygame
import os
import queue
from datetime import datetime
from pymongo import MongoClient

FACE_DOWNSAMPLE_RATIO = 1.5
RESIZE_HEIGHT = 460

thresh = 0.27
modelPath = "shape_predictor_70_face_landmarks.dat"
sound_path = "alert.wav"

detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor(modelPath)

leftEyeIndex = [36, 37, 38, 39, 40, 41]
rightEyeIndex = [42, 43, 44, 45, 46, 47]
mouthInnerIndex = [60, 61, 62, 63, 64, 65, 66, 67] # Indices for the inner lip contour
mouthOuterIndex = [48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59] # Indices for the outer lip contour

blinkCount = 0
drowsy = 0
state = 0
blinkTime = 0.15
drowsyTime = 1.2
ALARM_ON = False
GAMMA = 1.5
threadStatusQ = queue.Queue()
yawnVerticalThresh = 20  # Adjust this based on pixel distance
yawnCounter = 0
yawnState = False  # To track if a yawn is in progress
yawnConsecutiveFrames = 5  # Number of consecutive frames mouth open to confirm yawn
yawnFrameCounter = 0

invGamma = 1.0 / GAMMA
table = np.array([((i / 255.0) ** invGamma) * 255 for i in range(0, 256)]).astype("uint8")

# MongoDB setup
client = MongoClient("mongodb://localhost:27017/")
db = client["drowsiness_db"]
drowsiness_collection = db["drowsiness_events"]

def gamma_correction(image):
    return cv2.LUT(image, table)

def histogram_equalization(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.equalizeHist(gray)

def soundAlert(path, threadStatusQ):
    pygame.mixer.init()
    path = os.path.abspath(path)
    sound = pygame.mixer.Sound(path)

    while True:
        if not threadStatusQ.empty():
            FINISHED = threadStatusQ.get()
            if FINISHED:
                break
        try:
            sound.play()
            pygame.time.delay(000)
        except Exception as e:
            print(f"Error playing sound: {e}")

def eye_aspect_ratio(eye):
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    C = dist.euclidean(eye[0], eye[3])
    ear = (A + B) / (2.0 * C)
    return ear

def get_vertical_mouth_distance(mouth_inner):
    # Get the top and bottom inner lip points
    top_lip = mouth_inner[1:4]  # Points 61, 62, 63
    bottom_lip = mouth_inner[5:] # Points 65, 66, 67

    top_mean = np.mean([top_lip[0][1], top_lip[1][1], top_lip[2][1]])
    bottom_mean = np.mean([bottom_lip[0][1], bottom_lip[1][1], bottom_lip[2][1]])

    distance = abs(top_mean - bottom_mean)
    return distance

def checkEyeStatus(landmarks):
    mask = np.zeros(frame.shape[:2], dtype=np.float32)

    hullLeftEye = []
    for i in range(0, len(leftEyeIndex)):
        hullLeftEye.append((landmarks[leftEyeIndex[i]][0], landmarks[leftEyeIndex[i]][1]))

    cv2.fillConvexPoly(mask, np.int32(hullLeftEye), 255)

    hullRightEye = []
    for i in range(0, len(rightEyeIndex)):
        hullRightEye.append((landmarks[rightEyeIndex[i]][0], landmarks[rightEyeIndex[i]][1]))

    cv2.fillConvexPoly(mask, np.int32(hullRightEye), 255)

    leftEAR = eye_aspect_ratio(hullLeftEye)
    rightEAR = eye_aspect_ratio(hullRightEye)

    ear = (leftEAR + rightEAR) / 2.0
    eyeStatus = 1
    if ear < thresh:
        eyeStatus = 0

    return eyeStatus

def checkBlinkStatus(eyeStatus, current_time, drowsiness_start_time):
    global state, blinkCount, drowsy
    if state >= 0 and state <= falseBlinkLimit:
        if eyeStatus:
            state = 0
        else:
            state += 1
    elif state >= falseBlinkLimit and state < drowsyLimit:
        if eyeStatus:
            blinkCount += 1
            state = 0
            if drowsy and drowsiness_start_time:
                timestamp = current_time.strftime("%Y-%m-%d %H:%M:%S.%f")
                drowsiness_collection.update_one(
                    {"user": user_name, "start_time": drowsiness_start_time},
                    {"$push": {"blinks": timestamp}},
                    upsert=False,
                )
        else:
            state += 1
    else:
        if eyeStatus:
            state = 0
            drowsy = 1
            blinkCount += 1
            if drowsy and drowsiness_start_time:
                timestamp = current_time.strftime("%Y-%m-%d %H:%M:%S.%f")
                drowsiness_collection.update_one(
                    {"user": user_name, "start_time": drowsiness_start_time},
                    {"$push": {"blinks": timestamp}},
                    upsert=False,
                )
        else:
            drowsy = 1

def getLandmarks(im):
    imSmall = cv2.resize(
        im,
        None,
        fx=1.0 / FACE_DOWNSAMPLE_RATIO,
        fy=1.0 / FACE_DOWNSAMPLE_RATIO,
        interpolation=cv2.INTER_LINEAR,
    )

    rects = detector(imSmall, 0)
    if len(rects) == 0:
        return 0

    newRect = dlib.rectangle(
        int(rects[0].left() * FACE_DOWNSAMPLE_RATIO),
        int(rects[0].top() * FACE_DOWNSAMPLE_RATIO),
        int(rects[0].right() * FACE_DOWNSAMPLE_RATIO),
        int(rects[0].bottom() * FACE_DOWNSAMPLE_RATIO),
    )

    points = []
    [points.append((p.x, p.y)) for p in predictor(im, newRect).parts()]
    return points

capture = cv2.VideoCapture(0)

for i in range(10):
    ret, frame = capture.read()

totalTime = 0.0
validFrames = 0
dummyFrames = 100

print("Calibration in Progress!")
while validFrames < dummyFrames:
    validFrames += 1
    t = time.time()
    ret, frame = capture.read()
    height, width = frame.shape[:2]
    IMAGE_RESIZE = np.float32(height) / RESIZE_HEIGHT
    frame = cv2.resize(
        frame, None, fx=1 / IMAGE_RESIZE, fy=1 / IMAGE_RESIZE, interpolation=cv2.INTER_LINEAR
    )

    adjusted = histogram_equalization(frame)

    landmarks = getLandmarks(adjusted)
    timeLandmarks = time.time() - t

    if landmarks == 0:
        validFrames -= 1
        cv2.putText(
            frame,
            "Unable to detect face, Please check proper lighting",
            (10, 30),
            cv2.FONT_HERSHEY_COMPLEX,
            0.5,
            (0, 0, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            "or decrease FACE_DOWNSAMPLE_RATIO",
            (10, 50),
            cv2.FONT_HERSHEY_COMPLEX,
            0.5,
            (0, 0, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.imshow("Blink Detection Demo", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            sys.exit()

    else:
        totalTime += timeLandmarks

print("Calibration Complete!")

spf = totalTime / dummyFrames
print("Current SPF (seconds per frame) is {:.2f} ms".format(spf * 1000))

drowsyLimit = drowsyTime / spf
falseBlinkLimit = blinkTime / spf
print("drowsy limit: {}, false blink limit: {}".format(drowsyLimit, falseBlinkLimit))

if __name__ == "__main__":
    user_name = input("Enter user name: ")
    closed_eye_start_time = None
    drowsiness_start_time_mongo = None

    vid_writer = cv2.VideoWriter(
        "output-low-light-2.avi", cv2.VideoWriter_fourcc(*"MJPG"), 15, (frame.shape[1], frame.shape[0])
    )

    # Add a small delay and skip initial frames
    time.sleep(1)
    for _ in range(10):
        capture.read()

    try:
        while 1:
            try:
                current_time = datetime.now()
                t = time.time()
                ret, frame = capture.read()
                height, width = frame.shape[:2]
                IMAGE_RESIZE = np.float32(height) / RESIZE_HEIGHT
                frame = cv2.resize(
                    frame, None, fx=1 / IMAGE_RESIZE, fy=1 / IMAGE_RESIZE, interpolation=cv2.INTER_LINEAR
                )

                adjusted = histogram_equalization(frame)

                landmarks = getLandmarks(adjusted)
                if landmarks == 0:
                    validFrames -= 1
                    cv2.putText(
                        frame,
                        "Unable to detect face, Please check proper lighting",
                        (10, 30),
                        cv2.FONT_HERSHEY_COMPLEX,
                        0.5,
                        (0, 0, 255),
                        1,
                        cv2.LINE_AA,
                    )
                    cv2.putText(
                        frame,
                        "or decrease FACE_DOWNSAMPLE_RATIO",
                        (10, 50),
                        cv2.FONT_HERSHEY_COMPLEX,
                        0.5,
                        (0, 0, 255),
                        1,
                        cv2.LINE_AA,
                    )
                    cv2.imshow("Blink Detection Demo", frame)
                    if cv2.waitKey(1) & 0xFF == 27:
                        break
                    continue

                eyeStatus = checkEyeStatus(landmarks)
                checkBlinkStatus(eyeStatus, current_time, drowsiness_start_time_mongo)

                vertical_mouth_dist = 0
                if landmarks != 0:
                    mouth_inner = [landmarks[i] for i in mouthInnerIndex]
                    vertical_mouth_dist = get_vertical_mouth_distance(mouth_inner)

                    # Removed drawing circles on the mouth

                    if vertical_mouth_dist > yawnVerticalThresh:
                        yawnFrameCounter += 1
                        if yawnFrameCounter >= yawnConsecutiveFrames and not yawnState:
                            yawnCounter += 1
                            yawnState = True
                            if drowsy and drowsiness_start_time_mongo:
                                timestamp = current_time.strftime("%Y-%m-%d %H:%M:%S.%f")
                                drowsiness_collection.update_one(
                                    {"user": user_name, "start_time": drowsiness_start_time_mongo},
                                    {"$push": {"yawns": timestamp}},
                                    upsert=False,
                                )
                    else:
                        yawnFrameCounter = 0
                        yawnState = False

                if drowsy:
                    cv2.putText(
                        frame,
                        "! ! ! DROWSINESS ALERT ! ! !",
                        (70, 50),
                        cv2.FONT_HERSHEY_COMPLEX,
                        1,
                        (0, 0, 255),
                        2,
                        cv2.LINE_AA,
                    )
                    if not ALARM_ON:
                        ALARM_ON = True
                        threadStatusQ.put(not ALARM_ON)
                        thread = Thread(target=soundAlert, args=(sound_path, threadStatusQ,))
                        thread.daemon = True
                        thread.start()
                        closed_eye_start_time = time.time() # start timer
                        drowsiness_start_time_mongo = current_time.strftime("%Y-%m-%d %H:%M:%S.%f")

                        # MongoDB update for drowsiness detection time
                        drowsiness_collection.insert_one(
                            {"user": user_name, "start_time": drowsiness_start_time_mongo, "blinks": [], "yawns": []}
                        )

                else:
                    cv2.putText(
                        frame,
                        "Blinks : {}".format(blinkCount),
                        (460, 50),
                        cv2.FONT_HERSHEY_COMPLEX,
                        0.6,
                        (0, 0, 255),
                        1,
                        cv2.LINE_AA,
                    )
                    cv2.putText(
                        frame,
                        "Yawns : {}".format(yawnCounter),
                        (460, 80),
                        cv2.FONT_HERSHEY_COMPLEX,
                        0.6,
                        (0, 255, 0),
                        1,
                        cv2.LINE_AA,
                    )
                    ALARM_ON = False
                    if closed_eye_start_time is not None:
                        closed_eye_start_time = None
                    drowsiness_start_time_mongo = None # Reset drowsiness start time when not drowsy

                cv2.imshow("Blink Detection Demo", frame)
                vid_writer.write(frame)

                k = cv2.waitKey(1)
                if k == ord("r"):
                    state = 0
                    drowsy = 0
                    ALARM_ON = False
                    threadStatusQ.put(not ALARM_ON)
                    yawnCounter = 0
                    yawnFrameCounter = 0
                    yawnState = False
                    drowsiness_start_time_mongo = None

                elif k == 27:
                    break

            except Exception as e:
                print(e)
    except KeyboardInterrupt:
        print("Program interrupted by user.")

    capture.release()
    vid_writer.release()
    cv2.destroyAllWindows()

    print(f"Drowsiness and related events data stored in MongoDB for user: {user_name}")