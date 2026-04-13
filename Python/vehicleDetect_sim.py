"""ADAPTIVE LED MATRIX HIGH BEAM PROJECT - SIMULATION VERSION

ORIGINAL BY: CAN OZCIVELEK
MODIFIED FOR: Simulation without Arduino hardware, TensorFlow 2.x compatible
DESCRIPTION: Uses laptop camera, detects vehicles using the frozen inference
             graph, and simulates the LED matrix overlay on the video feed.
"""
# pylint: disable=no-member,redefined-outer-name,not-context-manager

import os
import time

import cv2
import numpy as np
import tensorflow as tf

################################################################################
######## INLINE LABEL MAP UTILITIES (replaces TF Object Detection API) #########
################################################################################


def load_labelmap(path):
    """Parse a .pbtxt label map file into a list of items."""
    items = []
    current_item = {}
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line == 'item {':
                current_item = {}
            elif line == '}':
                if current_item:
                    items.append(current_item)
            elif line.startswith('id:'):
                current_item['id'] = int(line.split(':')[1].strip())
            elif line.startswith('name:'):
                name = line.split(':')[1].strip().strip("'\"")
                current_item['name'] = name
            elif line.startswith('display_name:'):
                name = line.split(':')[1].strip().strip("'\"")
                current_item['display_name'] = name
    return items


def create_category_index(label_map_items, max_num_classes=1):
    """Create a category index dict: {id: {'id': id, 'name': name}}."""
    category_index = {}
    for item in label_map_items:
        item_id = item['id']
        if item_id > max_num_classes:
            continue
        name = item.get('display_name', item.get('name', 'unknown'))
        category_index[item_id] = {'id': item_id, 'name': name}
    return category_index


def draw_boxes_on_image(image, boxes, classes, scores, category_index,
                        min_score_thresh=0.40, line_thickness=4):
    """Draw bounding boxes and labels on the image for detections above threshold."""
    h, w = image.shape[:2]
    for i, score in enumerate(scores):
        if score < min_score_thresh:
            continue
        ymin = int(boxes[i][0] * h)
        xmin = int(boxes[i][1] * w)
        ymax = int(boxes[i][2] * h)
        xmax = int(boxes[i][3] * w)

        class_id = int(classes[i])
        label = category_index.get(class_id, {}).get('name', 'unknown')
        score_pct = int(scores[i] * 100)
        text = f"{label}: {score_pct}%"

        cv2.rectangle(image, (xmin, ymin), (xmax, ymax),
                      (0, 255, 0), line_thickness)
        cv2.putText(image, text, (xmin, ymin - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)


################################################################################
######## LED MATRIX SIMULATION #################################################
################################################################################

# LED matrix: 8 columns, 4 rows for high beams (top) + 4 rows low beams (bottom)
LED_COLS = 8
LED_ROWS_HIGH = 4
LED_ROWS_LOW = 4
LED_TOTAL_ROWS = LED_ROWS_HIGH + LED_ROWS_LOW
GLARE_BRIGHTNESS_THRESHOLD = 210
GLARE_SCORE_THRESHOLD = 45.0


def get_column_for_position(frame_width, x_pos):
    """Map an x position in the frame to a column index (0-8, where 9 = off)."""
    col_boundaries = [
        frame_width * 0.1 - 20,
        frame_width * 0.2,
        frame_width * 0.3,
        frame_width * 0.4,
        frame_width * 0.5,
        frame_width * 0.6,
        frame_width * 0.7,
        frame_width * 0.8,
        frame_width * 0.9,
    ]
    for idx, boundary in enumerate(col_boundaries):
        if x_pos < boundary:
            return idx
    return 9


def simulate_led_matrix(image, dark_columns):
    """Draw LED matrix simulation at the bottom of the frame.

    Args:
        image: The video frame.
        dark_columns: set of column indices (0-7) to turn OFF for high beams.
    """
    h, w = image.shape[:2]

    # LED matrix display area
    matrix_h = 80
    matrix_w = 320
    margin = 10
    start_x = w - matrix_w - margin
    start_y = h - matrix_h - margin

    # Background for the LED panel
    overlay = image.copy()
    cv2.rectangle(overlay, (start_x - 5, start_y - 25),
                  (start_x + matrix_w + 5, start_y + matrix_h + 5),
                  (30, 30, 30), -1)
    cv2.addWeighted(overlay, 0.8, image, 0.2, 0, image)

    # Title
    cv2.putText(image, "LED Matrix Simulation", (start_x, start_y - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    cell_w = matrix_w // LED_COLS
    cell_h = matrix_h // LED_TOTAL_ROWS

    for row in range(LED_TOTAL_ROWS):
        for col in range(LED_COLS):
            x = start_x + col * cell_w
            y = start_y + row * cell_h
            cx = x + cell_w // 2
            cy = y + cell_h // 2
            radius = min(cell_w, cell_h) // 2 - 2

            if row < LED_ROWS_HIGH:
                # High beam rows - can be turned off
                if col in dark_columns:
                    color = (40, 40, 40)  # OFF - dark
                else:
                    color = (0, 255, 255)  # ON - bright yellow/white
            else:
                # Low beam rows - always ON
                color = (0, 180, 255)  # Orange-ish for low beams

            cv2.circle(image, (cx, cy), radius, color, -1)
            cv2.circle(image, (cx, cy), radius, (80, 80, 80), 1)

    # Also draw beam visualization at top of frame
    beam_h = 30
    col_width = w // LED_COLS
    overlay2 = image.copy()
    for col in range(LED_COLS):
        bx = col * col_width
        if col in dark_columns:
            cv2.rectangle(overlay2, (bx, 0),
                          (bx + col_width, beam_h), (0, 0, 100), -1)
        else:
            cv2.rectangle(overlay2, (bx, 0),
                          (bx + col_width, beam_h), (0, 255, 255), -1)
        cv2.line(overlay2, (bx, 0), (bx, beam_h), (100, 100, 100), 1)
    cv2.addWeighted(overlay2, 0.5, image, 0.5, 0, image)

    cv2.putText(image, "HIGH BEAMS", (10, beam_h + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)


def compute_dark_columns(count, medX1, medX2, frame_width):
    """Determine which columns to darken based on detected vehicles."""
    dark_cols = set()

    if count == 0:
        # No vehicles - all high beams ON
        return dark_cols
    elif count == 1 and medX1 is not None:
        col = get_column_for_position(frame_width, medX1)
        if 0 <= col <= 7:
            dark_cols.add(col)
    elif count == 2 and medX1 is not None and medX2 is not None:
        col1 = get_column_for_position(frame_width, medX1)
        col2 = get_column_for_position(frame_width, medX2)
        if 0 <= col1 <= 7:
            dark_cols.add(col1)
        if 0 <= col2 <= 7:
            dark_cols.add(col2)
    elif count > 2:
        # Too many vehicles - all high beams OFF
        dark_cols = set(range(LED_COLS))

    return dark_cols


def compute_glare_score(frame, boxes, scores, min_score_thresh=0.50):
    """Estimate glare severity score (0-100) from bright pixels in detections."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    height, width = frame.shape[:2]
    weighted_scores = []

    for i, score in enumerate(scores):
        if score < min_score_thresh:
            continue

        ymin = max(0, int(boxes[i][0] * height))
        xmin = max(0, int(boxes[i][1] * width))
        ymax = min(height, int(boxes[i][2] * height))
        xmax = min(width, int(boxes[i][3] * width))

        if ymin >= ymax or xmin >= xmax:
            continue

        roi = gray[ymin:ymax, xmin:xmax]
        if roi.size == 0:
            continue

        bright_ratio_pct = float(np.mean(roi >= GLARE_BRIGHTNESS_THRESHOLD) * 100.0)
        mean_intensity_pct = float((np.mean(roi) / 255.0) * 100.0)
        local_glare_score = 0.6 * bright_ratio_pct + 0.4 * mean_intensity_pct
        weighted_scores.append(local_glare_score * float(score))

    if not weighted_scores:
        return 0.0

    return min(100.0, float(np.mean(weighted_scores)))


def draw_low_beam_alert(image, glare_score, glare_risk):
    """Draw dashboard-style low-beam alert panel and icon."""
    panel_w = 320
    panel_h = 64
    margin = 12
    x1 = image.shape[1] - panel_w - margin
    y1 = 40
    x2 = x1 + panel_w
    y2 = y1 + panel_h

    overlay = image.copy()
    panel_color = (20, 20, 120) if glare_risk else (20, 90, 20)
    cv2.rectangle(overlay, (x1, y1), (x2, y2), panel_color, -1)
    cv2.addWeighted(overlay, 0.35, image, 0.65, 0, image)
    cv2.rectangle(image, (x1, y1), (x2, y2), (220, 220, 220), 1)

    icon_color = (0, 0, 255) if glare_risk else (0, 255, 0)
    cv2.circle(image, (x1 + 20, y1 + 32), 8, icon_color, -1)

    title = "LOW BEAM ALERT" if glare_risk else "LOW BEAM NORMAL"
    cv2.putText(image, title, (x1 + 36, y1 + 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(image, f"Glare Score: {glare_score:.1f}/100", (x1 + 36, y1 + 49),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 235, 235), 1)


################################################################################
######## MAIN - LOAD MODEL AND RUN DETECTION ###################################
################################################################################

# Paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_NAME = 'inference_graph'
PATH_TO_CKPT = os.path.join(SCRIPT_DIR, MODEL_NAME,
                            'frozen_inference_graph.pb')
PATH_TO_LABELS = os.path.join(SCRIPT_DIR, 'label_map.pbtxt')

# Load label map
label_map_items = load_labelmap(PATH_TO_LABELS)
category_index = create_category_index(label_map_items, max_num_classes=1)
print("Categories:", category_index)

# Load frozen TF model (TF2 compatible)
print("Loading model...")
detection_graph = tf.Graph()
# pylint: disable=not-context-manager
with detection_graph.as_default():
    graph_def = tf.compat.v1.GraphDef()
    with tf.io.gfile.GFile(PATH_TO_CKPT, 'rb') as fid:
        serialized_graph = fid.read()
        graph_def.ParseFromString(serialized_graph)
        tf.import_graph_def(graph_def, name='')

    sess = tf.compat.v1.Session(graph=detection_graph)
# pylint: enable=not-context-manager

# Tensor names
image_tensor = detection_graph.get_tensor_by_name('image_tensor:0')
detection_boxes = detection_graph.get_tensor_by_name('detection_boxes:0')
detection_scores = detection_graph.get_tensor_by_name('detection_scores:0')
detection_classes = detection_graph.get_tensor_by_name('detection_classes:0')
num_detections = detection_graph.get_tensor_by_name('num_detections:0')

print("Model loaded successfully!")

# Initialize laptop camera (DirectShow backend works better on Windows)
video = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not video.isOpened():
    print("Trying default backend...")
    video = cv2.VideoCapture(0)
if not video.isOpened():
    print("Trying camera index 1...")
    video = cv2.VideoCapture(1, cv2.CAP_DSHOW)
if not video.isOpened():
    print("ERROR: No camera found. Exiting.")
    exit(1)

# Warm up the camera - discard initial frames
for _ in range(5):
    video.read()
    time.sleep(0.1)

print("Camera opened. Press ENTER to quit.")
print("=" * 60)
print("SIMULATION MODE - No Arduino required")
print("LED matrix is simulated on-screen")
print(f"Glare alert threshold: {GLARE_SCORE_THRESHOLD:.1f}"
    f" (brightness threshold: {GLARE_BRIGHTNESS_THRESHOLD})")
print("=" * 60)

prev_glare_risk = False

while True:
    ret, frame = video.read()
    if not ret:
        print("Failed to grab frame")
        break

    frame_expanded = np.expand_dims(frame, axis=0)
    height, width = frame.shape[:2]

    # Run detection
    (boxes, scores, classes, num) = sess.run(
        [detection_boxes, detection_scores, detection_classes, num_detections],
        feed_dict={image_tensor: frame_expanded})

    boxes = np.squeeze(boxes)
    scores = np.squeeze(scores)
    classes = np.squeeze(classes).astype(np.int32)

    glare_score = compute_glare_score(frame, boxes, scores, min_score_thresh=0.50)
    glare_risk = glare_score >= GLARE_SCORE_THRESHOLD

    if glare_risk != prev_glare_risk:
        if glare_risk:
            print(f"[ALERT] Glare risk HIGH (score={glare_score:.1f})"
                  f" -> LOW BEAM recommended")
            print("\a", end="")
        else:
            print(f"[ALERT] Glare risk NORMAL (score={glare_score:.1f})")
        prev_glare_risk = glare_risk

    # Draw bounding boxes
    draw_boxes_on_image(frame, boxes, classes, scores, category_index,
                        min_score_thresh=0.40, line_thickness=4)

    # Process detections
    med_x1 = None
    med_x2 = None
    is_first = True
    detection_count = 0
    is_second = False

    for i in range(min(100, len(scores))):
        if scores[i] > 0.5:
            ymin = int(boxes[i][0] * height)
            xmin = int(boxes[i][1] * width)
            ymax = int(boxes[i][2] * height)
            xmax = int(boxes[i][3] * width)

            if is_first:
                med_x1 = (xmin + xmax) / 2
                is_first = False
                is_second = True
            elif is_second:
                med_x2 = (xmin + xmax) / 2
                is_second = False
            detection_count += 1

    # Compute which LED columns to darken
    dark_columns = compute_dark_columns(detection_count, med_x1, med_x2, width)

    # Simulate LED matrix on frame
    simulate_led_matrix(frame, dark_columns)

    # Status text
    status = f"Vehicles: {detection_count}"
    if detection_count == 0:
        status += " | High beams: ALL ON"
    elif detection_count > 2:
        status += " | High beams: ALL OFF"
    else:
        status += f" | Dark columns: {sorted(dark_columns)}"
    cv2.putText(frame, status, (10, height - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    glare_status = f"Glare Score: {glare_score:.1f}/100"
    cv2.putText(frame, glare_status, (10, height - 45),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 255), 2)

    draw_low_beam_alert(frame, glare_score, glare_risk)

    # Serial simulation log
    if detection_count == 1:
        col = get_column_for_position(width, med_x1)
        pos_x = f"xy{col}"
        print(f"[SIM SERIAL] -> {pos_x}  (Single vehicle at col {col})")
    elif detection_count == 2:
        col1 = get_column_for_position(width, med_x1)
        col2 = get_column_for_position(width, med_x2)
        pos_x = f"x{col1}{col2}"
        print(
            f"[SIM SERIAL] -> {pos_x}  (Two vehicles at cols {col1}, {col2})")
    elif detection_count > 2:
        print("[SIM SERIAL] -> xy9  (More than 2 vehicles, high beams OFF)")
    else:
        print("[SIM SERIAL] -> xy0  (No vehicles, high beams ON)")

    # Display
    cv2.imshow('Adaptive LED High Beams - Simulation', frame)

    # Press ENTER to quit
    if cv2.waitKey(1) == 13:
        break

# Cleanup
video.release()
cv2.destroyAllWindows()
sess.close()
print("Done.")
