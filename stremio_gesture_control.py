"""
Stremio Gesture Control  (MediaPipe Tasks API – works with mediapipe >= 0.10)
=============================================================================
Controls Stremio using hand gestures detected via webcam.

Requirements:
    pip install opencv-python mediapipe pyautogui

On first run the hand-landmarker model (~8 MB) is downloaded automatically
and saved alongside this script as  hand_landmarker.task

Gestures (right hand only):
    Open hand   (all 5 fingers extended)               -> Play / Pause  [Space]
    Fist        (no fingers extended)                  -> Stop          [S]
    Point Right (index only, tip right of wrist)       -> Skip Forward  [->]
    Point Left  (index only, tip left of wrist)        -> Skip Backward [<-]
    Peace sign  (index + middle extended, rest down)   -> Next episode  [N]
"""

import os
import time
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import pyautogui

# ─────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────

DETECTION_CONFIDENCE = 0.75   # hand detection threshold
TRACKING_CONFIDENCE  = 0.75   # hand tracking threshold

# Consecutive frames the same gesture must be held before a key fires
GESTURE_HOLD_FRAMES = 8

# Minimum gap (seconds) between two successive key presses
COMMAND_COOLDOWN = 1.2

# ─────────────────────────────────────────────
# Model download
# ─────────────────────────────────────────────

MODEL_URL  = ("https://storage.googleapis.com/mediapipe-models/"
              "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task")
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "hand_landmarker.task")


def ensure_model() -> str:
    """Download the MediaPipe hand-landmarker model if it is not present."""
    if not os.path.exists(MODEL_PATH):
        print(f"Downloading hand-landmarker model to:\n  {MODEL_PATH}")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Download complete.")
    return MODEL_PATH


# ─────────────────────────────────────────────
# Landmark index constants  (identical in old & new API)
# ─────────────────────────────────────────────

WRIST       = 0
THUMB_TIP   = 4;  THUMB_IP    = 3
INDEX_TIP   = 8;  INDEX_PIP   = 6
MIDDLE_TIP  = 12; MIDDLE_PIP  = 10
RING_TIP    = 16; RING_PIP    = 14
PINKY_TIP   = 20; PINKY_PIP   = 18

# (tip index, pip index) for the 5 fingers  [thumb, index, middle, ring, pinky]
FINGER_PAIRS = [
    (THUMB_TIP,  THUMB_IP),
    (INDEX_TIP,  INDEX_PIP),
    (MIDDLE_TIP, MIDDLE_PIP),
    (RING_TIP,   RING_PIP),
    (PINKY_TIP,  PINKY_PIP),
]

# Hand skeleton: pairs of landmark indices to connect with a line
HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),           # thumb
    (0,5),(5,6),(6,7),(7,8),           # index
    (0,9),(9,10),(10,11),(11,12),      # middle
    (0,13),(13,14),(14,15),(15,16),    # ring
    (0,17),(17,18),(18,19),(19,20),    # pinky
    (5,9),(9,13),(13,17),              # palm cross-bar
]


# ─────────────────────────────────────────────
# Finger-extension detection
# ─────────────────────────────────────────────

def fingers_extended(lm: list, handedness_label: str) -> list:
    """
    Return [thumb, index, middle, ring, pinky] extension booleans.

    lm               : list of NormalizedLandmark for one hand
                       (result.hand_landmarks[i])
    handedness_label : "Right" or "Left" after the frame has been flipped
    """
    extended = []
    for i, (tip, pip) in enumerate(FINGER_PAIRS):
        if i == 0:
            # Thumb: use x-axis (tip should be further from palm when extended)
            if handedness_label == "Right":
                extended.append(lm[tip].x > lm[pip].x)
            else:
                extended.append(lm[tip].x < lm[pip].x)
        else:
            # Other fingers: tip y < pip y means fingertip is above the pip joint
            extended.append(lm[tip].y < lm[pip].y)
    return extended


# ─────────────────────────────────────────────
# Gesture classification
# ─────────────────────────────────────────────

def classify_gesture(extended: list, lm: list, handedness_label: str) -> str:
    """
    Map a finger-extension pattern to a named gesture string.

    Returns one of: "open_hand", "fist", "point_right", "point_left",
                    "peace", "unknown"
    """
    thumb, index, middle, ring, pinky = extended

    # All five fingers up → open hand
    if all(extended):
        return "open_hand"

    # No fingers up → fist
    if not any(extended):
        return "fist"

    # Index + middle up, ring + pinky down → peace sign
    if index and middle and not ring and not pinky:
        return "peace"

    # Only index up → pointing; determine direction from wrist→tip x-delta
    if index and not middle and not ring and not pinky:
        delta_x = lm[INDEX_TIP].x - lm[WRIST].x   # positive = pointing right
        if delta_x > 0.05:
            return "point_right"
        elif delta_x < -0.05:
            return "point_left"
        # Pointing straight up/down: ignore

    return "unknown"


# ─────────────────────────────────────────────
# Gesture → keyboard action mapping
# ─────────────────────────────────────────────

GESTURE_ACTIONS = {
    "open_hand"  : ("space", "Play / Pause"),
    "fist"       : ("s",     "Stop"),
    "point_right": ("right", "Skip Forward"),
    "point_left" : ("left",  "Skip Backward"),
    "peace"      : ("n",     "Next Episode"),
}


# ─────────────────────────────────────────────
# Drawing helpers  (no dependency on mp.solutions.drawing_utils)
# ─────────────────────────────────────────────

def draw_landmarks(frame, lm: list,
                   color_dot=(0, 255, 0), color_line=(255, 255, 255)):
    """Draw all 21 landmark dots and the skeleton lines onto frame."""
    h, w = frame.shape[:2]
    # Bones
    for a, b in HAND_CONNECTIONS:
        x1, y1 = int(lm[a].x * w), int(lm[a].y * h)
        x2, y2 = int(lm[b].x * w), int(lm[b].y * h)
        cv2.line(frame, (x1, y1), (x2, y2), color_line, 2, cv2.LINE_AA)
    # Joints
    for lmk in lm:
        cx, cy = int(lmk.x * w), int(lmk.y * h)
        cv2.circle(frame, (cx, cy), 5, color_dot, -1, cv2.LINE_AA)
        cv2.circle(frame, (cx, cy), 5, (0, 0, 0),  1, cv2.LINE_AA)


def draw_text_bg(frame, text: str, org: tuple,
                 font_scale=0.9, fg=(255, 255, 255), bg=(0, 0, 0)):
    """Render text with a filled background rectangle for readability."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    thick = 2
    (tw, th), base = cv2.getTextSize(text, font, font_scale, thick)
    x, y = org
    cv2.rectangle(frame, (x - 4, y - th - 4), (x + tw + 4, y + base + 4),
                  bg, cv2.FILLED)
    cv2.putText(frame, text, (x, y), font, font_scale, fg, thick, cv2.LINE_AA)


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def main():
    pyautogui.FAILSAFE = False   # don't raise on mouse-corner events

    # ── Download model if needed ──────────────────────────────────────────
    model_path = ensure_model()

    # ── Configure the MediaPipe HandLandmarker (Tasks API) ─────────────────
    base_options = mp_python.BaseOptions(model_asset_path=model_path)
    options = mp_vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.VIDEO,   # frame-by-frame w/ timestamps
        num_hands=2,
        min_hand_detection_confidence=DETECTION_CONFIDENCE,
        min_hand_presence_confidence=DETECTION_CONFIDENCE,
        min_tracking_confidence=TRACKING_CONFIDENCE,
    )

    # ── Open webcam ───────────────────────────────────────────────────────
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam. Check that a camera is connected.")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    # ── Debounce state ────────────────────────────────────────────────────
    prev_gesture      = None
    gesture_counter   = 0
    last_command_time = 0.0
    last_action_text  = ""

    with mp_vision.HandLandmarker.create_from_options(options) as detector:

        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame – exiting.")
                break

            # Mirror the frame: "Right" label from MediaPipe then matches the
            # user's actual right hand in the mirrored view.
            frame = cv2.flip(frame, 1)

            # Tasks API requires mp.Image  and a millisecond timestamp
            rgb_frame    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image     = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            timestamp_ms = int(time.time() * 1000)
            result       = detector.detect_for_video(mp_image, timestamp_ms)

            # ── Process detections ─────────────────────────────────────────
            current_gesture  = "unknown"
            right_hand_found = False
            h_img, w_img     = frame.shape[:2]

            for hand_idx, lm_list in enumerate(result.hand_landmarks):
                # "Right" or "Left" from the Tasks API
                label = result.handedness[hand_idx][0].category_name

                # Draw skeleton (green for right hand, orange for left)
                dot_color = (0, 255, 0) if label == "Right" else (0, 180, 255)
                draw_landmarks(frame, lm_list, dot_color)

                # Label tag near the wrist
                wx = int(lm_list[WRIST].x * w_img)
                wy = int(lm_list[WRIST].y * h_img)
                tag_fg = (0, 255, 255) if label == "Right" else (255, 200, 0)
                draw_text_bg(frame, label, (wx - 20, wy + 30),
                             font_scale=0.6, fg=tag_fg)

                # Gesture recognition only for the right hand
                if label == "Right":
                    right_hand_found = True
                    ext = fingers_extended(lm_list, label)
                    current_gesture = classify_gesture(ext, lm_list, label)

            # ── Debouncing ─────────────────────────────────────────────────
            # Require the gesture to be held for GESTURE_HOLD_FRAMES frames
            # before firing, and respect the COMMAND_COOLDOWN between presses.
            if current_gesture == prev_gesture:
                gesture_counter += 1
            else:
                gesture_counter = 1
                prev_gesture    = current_gesture

            now = time.time()

            if (
                gesture_counter == GESTURE_HOLD_FRAMES        # held long enough
                and current_gesture in GESTURE_ACTIONS        # known gesture
                and (now - last_command_time) >= COMMAND_COOLDOWN
            ):
                key, description = GESTURE_ACTIONS[current_gesture]
                pyautogui.press(key)
                last_command_time = now
                last_action_text  = f"ACTION: {description}  [{key}]"
                print(f"[{time.strftime('%H:%M:%S')}]  {current_gesture:<12}"
                      f" -> '{key}'  ({description})")

            # ── HUD ────────────────────────────────────────────────────────

            # Gesture name (top-left)
            gesture_str = current_gesture.replace("_", " ").title() \
                          if right_hand_found else "No right hand"
            fg_color = (0, 255, 0) if right_hand_found else (120, 120, 120)
            draw_text_bg(frame, f"Gesture: {gesture_str}", (10, 35),
                         font_scale=0.85, fg=fg_color)

            # Hold-progress bar (fills green as gesture is held)
            if right_hand_found and current_gesture in GESTURE_ACTIONS:
                bar_w    = 200
                progress = min(gesture_counter / GESTURE_HOLD_FRAMES, 1.0)
                bar_y    = 55
                cv2.rectangle(frame, (10, bar_y), (10 + bar_w, bar_y + 12),
                              (50, 50, 50), cv2.FILLED)
                cv2.rectangle(frame, (10, bar_y),
                              (10 + int(bar_w * progress), bar_y + 12),
                              (0, 200, 0), cv2.FILLED)
                cv2.rectangle(frame, (10, bar_y), (10 + bar_w, bar_y + 12),
                              (200, 200, 200), 1)

            # Last action banner (bottom-left, visible for 3 s)
            if last_action_text and (now - last_command_time) < 3.0:
                draw_text_bg(frame, last_action_text, (10, h_img - 20),
                             font_scale=0.85, fg=(255, 255, 0), bg=(0, 80, 0))

            # ESC hint (top-right)
            draw_text_bg(frame, "ESC = quit", (w_img - 140, 30),
                         font_scale=0.6, fg=(200, 200, 200))

            # ── Display ────────────────────────────────────────────────────
            cv2.imshow("Stremio Gesture Control", frame)

            if cv2.waitKey(1) & 0xFF == 27:   # ESC key
                print("ESC pressed – exiting.")
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
