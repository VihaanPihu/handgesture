import math
import time
from collections import deque
from pathlib import Path

import av
import cv2
import mediapipe as mp
import streamlit as st
from streamlit_webrtc import VideoProcessorBase, webrtc_streamer

st.set_page_config(page_title="Hand & Finger Detection", page_icon="🖐️", layout="wide")

MODEL_PATH = Path(__file__).parent / "hand_landmarker.task"
MAX_HANDS = 1
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]
FINGER_NAMES = ["Thumb", "Index", "Middle", "Ring", "Little"]


def calculate_angle(a, b, c):
    ba = (a.x - b.x, a.y - b.y, a.z - b.z)
    bc = (c.x - b.x, c.y - b.y, c.z - b.z)
    dot = sum(x * y for x, y in zip(ba, bc))
    mag1 = math.sqrt(sum(x * x for x in ba))
    mag2 = math.sqrt(sum(x * x for x in bc))
    if mag1 == 0 or mag2 == 0:
        return 0
    cosine = max(-1, min(1, dot / (mag1 * mag2)))
    return math.degrees(math.acos(cosine))


def distance(a, b):
    return math.sqrt(
        (a.x - b.x) ** 2 +
        (a.y - b.y) ** 2 +
        (a.z - b.z) ** 2
    )


def count_fingers(landmarks):
    p = landmarks
    thumb_angle = calculate_angle(p[2], p[3], p[4])
    palm_size = distance(p[0], p[9])
    thumb_spread = distance(p[4], p[5])
    thumb_extended = (
        thumb_angle > 135 and palm_size > 0
        and thumb_spread / palm_size > 0.45
    )
    fingers = [thumb_extended]

    finger_joints = [(5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20)]
    for base, middle, tip in finger_joints:
        angle = calculate_angle(p[base], p[middle], p[tip])
        fingers.append(angle > 150)
    return fingers


def draw_hand(frame, landmarks):
    height, width, _ = frame.shape
    points = [(int(lm.x * width), int(lm.y * height)) for lm in landmarks]

    for start, end in HAND_CONNECTIONS:
        cv2.line(frame, points[start], points[end], (0, 255, 100), 2)
    for point in points:
        cv2.circle(frame, point, 5, (255, 100, 0), -1)


class HandProcessor(VideoProcessorBase):
    def __init__(self):
        self.history = deque(maxlen=7)
        self.last_count = 0
        self.status = "Starting"
        self.finger_states = ["--"] * 5
        self.lock = __import__("threading").Lock()

        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                "hand_landmarker.task is missing. Add it beside app.py."
            )

        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=MAX_HANDS,
            min_hand_detection_confidence=0.7,
            min_hand_presence_confidence=0.7,
            min_tracking_confidence=0.7,
        )
        self.detector = mp.tasks.vision.HandLandmarker.create_from_options(options)

    def recv(self, frame):
        image = frame.to_ndarray(format="bgr24")
        image = cv2.flip(image, 1)
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp_ms = time.monotonic_ns() // 1_000_000

        results = self.detector.detect_for_video(mp_image, timestamp_ms)
        count = 0
        states = ["--"] * 5
        status = "No hand detected"

        if results.hand_landmarks:
            landmarks = results.hand_landmarks[0]
            fingers = count_fingers(landmarks)
            self.history.append(sum(fingers))
            values = list(self.history)
            count = max(set(values), key=values.count)
            states = ["Up" if value else "Down" for value in fingers]
            status = "Hand detected"
            draw_hand(image, landmarks)
        else:
            self.history.clear()

        cv2.rectangle(image, (10, 10), (280, 65), (15, 23, 42), -1)
        cv2.putText(
            image, f"Fingers: {count}", (22, 48),
            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 100), 2
        )

        with self.lock:
            self.last_count = count
            self.status = status
            self.finger_states = states

        return av.VideoFrame.from_ndarray(image, format="bgr24")

    def snapshot(self):
        with self.lock:
            return self.last_count, self.status, list(self.finger_states)

    def __del__(self):
        try:
            self.detector.close()
        except Exception:
            pass


st.title("🖐️ Hand & Finger Detection")
st.caption("Real-time hand landmark detection using MediaPipe Tasks and OpenCV.")

if not MODEL_PATH.exists():
    st.error("Model file not found: hand_landmarker.task. Upload it to the same GitHub repository as app.py.")
    st.stop()

st.info(
    "Click START to allow camera access. Your browser camera sends video frames "
    "to this Streamlit app for processing. Use HTTPS (Streamlit Cloud provides it)."
)

ctx = webrtc_streamer(
    key="hand-finger-detection",
    video_processor_factory=HandProcessor,
    media_stream_constraints={"video": True, "audio": False},
    async_processing=True,
)

left, right = st.columns([1, 2])
with left:
    st.subheader("Detection result")
    if ctx.state.playing and ctx.video_processor:
        count, status, states = ctx.video_processor.snapshot()
        st.metric("Fingers detected", count)
        st.write("**Status:**", status)
        for name, state in zip(FINGER_NAMES, states):
            st.write(f"{name}: **{state}**")
    else:
        st.metric("Fingers detected", 0)
        st.write("**Status:** Camera stopped")
        st.write("Start the camera to begin detection.")

with right:
    st.subheader("How to use")
    st.markdown(
        "1. Press **START** and allow browser camera permission.\\n"
        "2. Keep one hand clearly visible in the camera frame.\\n"
        "3. Show your palm towards the camera for better detection.\\n"
        "4. The detected finger count is also displayed on the video."
    )

st.warning(
    "Arduino serial control has been left out of this cloud version. "
    "A Streamlit Cloud server cannot directly access your computer's COM19 port. "
    "For Arduino output, use a local bridge or a network-based method such as MQTT."
)
st.caption("Tip: Good lighting, a plain background, and keeping the whole hand in frame improve detection.")
