import cv2
import mediapipe as mp
import numpy as np
import time

# Initialize mediapipe hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1,
                       min_detection_confidence=0.7,
                       min_tracking_confidence=0.7)

# Define filters
filters = [("Gray", lambda img: cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)), ("Sepia", lambda img: cv2.transform(img, np.matrix([[0.272, 0.534, 0.131], [0.349, 0.686, 0.168], [0.393, 0.769, 0.189]])).clip(0, 255).astype(np.uint8)), ("Negative", lambda img: cv2.bitwise_not(img)), ("Blur", lambda img: cv2.GaussianBlur(img, (25, 25), 0))]

current_filter = 0
last_switch_time = 0
switch_delay = 1  # Time of delay b/w switching filters in seconds

# Count fingers
def count_fingers(hand_landmarks, img_height, img_width):
    fingers = []
    # Thumb
    if hand_landmarks.landmark[4].x < hand_landmarks.landmark[3].x:
        fingers.append(1)
    else:
        fingers.append(0)
    
    # Other fingers
    tip_ids = [8, 12, 16, 20]
    for tip_id in tip_ids:
        if hand_landmarks.landmark[tip_id].y < hand_landmarks.landmark[tip_id - 2].y:
            fingers.append(1)
        else:
            fingers.append(0)

    return fingers.count(1)

# Open webcam
cap = cv2.VideoCapture(0)

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        print("Ignoring empty camera frame.")
        continue

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            h, w, _ = frame.shape
            fingers_up = count_fingers(hand_landmarks, h, w)

            # Gesture control
            current_time = time.time()
            if fingers_up == 1 and (current_time - last_switch_time > switch_delay):
                current_filter = (current_filter + 1) % len(filters)
                last_switch_time = current_time
            elif fingers_up == 2 and (current_time - last_switch_time > switch_delay):
                current_filter = (current_filter - 1) % len(filters)
                last_switch_time = current_time
            elif fingers_up == 5 and (current_time - last_switch_time > switch_delay):
                filename = f"captured_{int(time.time())}.jpg"
                cv2.imwrite(filename, frame)
                print(f"Image saved as {filename}")
                last_switch_time = current_time
    # Apply filter
    filter_name, filter_func = filters[current_filter]
    processed = filter_func(frame)

    # If the filter is grayscale, convert back to BGR for display
    if len(processed.shape) == 2:
        processed = cv2.cvtColor(processed, cv2.COLOR_GRAY2BGR)
    cv2.putText(processed, f"Filter: {filter_name}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("Gesture Controlled Photo App", processed)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()