import cv2
import numpy as np


def detect_road_mask(image):
    """
    Detect likely road region using HSV filtering.
    Works best for gray/dark asphalt-like roads.
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    lower = np.array([0, 0, 40])
    upper = np.array([180, 90, 220])

    mask = cv2.inRange(hsv, lower, upper)

    kernel = np.ones((7, 7), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

    return mask


def apply_blackhat(image, kernel_size=(25, 25)):
    """
    Highlight dark regions on brighter background.
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, kernel_size)
    return cv2.morphologyEx(image, cv2.MORPH_BLACKHAT, kernel)


def detect_pothole_mask(enhanced_image, road_mask):
    """
    Detect pothole-like dark broad regions.
    """
    blackhat = apply_blackhat(enhanced_image, (31, 31))

    _, thresh = cv2.threshold(
        blackhat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    thresh = cv2.bitwise_and(thresh, road_mask)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=1)
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel, iterations=1)
    eroded = cv2.erode(opened, kernel, iterations=1)

    return blackhat, eroded


def detect_crack_mask(enhanced_image, road_mask):
    """
    Detect crack-like thin structures.
    """
    blackhat = apply_blackhat(enhanced_image, (9, 9))

    _, thresh = cv2.threshold(blackhat, 18, 255, cv2.THRESH_BINARY)

    thresh = cv2.bitwise_and(thresh, road_mask)

    kernel1 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    kernel2 = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))

    opened = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel1, iterations=1)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel2, iterations=1)
    eroded = cv2.erode(closed, kernel1, iterations=1)

    return blackhat, eroded


def contour_properties(contour):
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)
    x, y, w, h = cv2.boundingRect(contour)

    aspect_ratio = w / h if h != 0 else 0
    extent = area / (w * h) if w * h != 0 else 0

    compactness = 0
    if perimeter != 0:
        compactness = (4 * np.pi * area) / (perimeter * perimeter)

    return {
        "area": area,
        "perimeter": perimeter,
        "bbox": (x, y, w, h),
        "aspect_ratio": aspect_ratio,
        "extent": extent,
        "compactness": compactness
    }


def is_valid_pothole_contour(contour):
    props = contour_properties(contour)
    area = props["area"]
    aspect_ratio = props["aspect_ratio"]
    compactness = props["compactness"]
    extent = props["extent"]

    if area < 1200 or area > 90000:
        return False

    if aspect_ratio < 0.3 or aspect_ratio > 3.5:
        return False

    if compactness < 0.03:
        return False

    if extent < 0.2:
        return False

    return True


def is_valid_crack_contour(contour):
    props = contour_properties(contour)
    area = props["area"]
    x, y, w, h = props["bbox"]
    aspect_ratio = props["aspect_ratio"]
    extent = props["extent"]

    long_side = max(w, h)
    short_side = max(1, min(w, h))
    elongation = long_side / short_side

    if area < 150 or area > 25000:
        return False

    if elongation < 3.5:
        return False

    if extent < 0.12:
        return False

    if 0.6 < aspect_ratio < 1.6:
        return False

    return True


def get_filtered_contours(binary_mask, validator, top_n=None):
    contours, _ = cv2.findContours(
        binary_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    valid = [c for c in contours if validator(c)]
    valid = sorted(valid, key=lambda c: cv2.contourArea(c), reverse=True)

    if top_n is not None:
        valid = valid[:top_n]

    return valid


def merge_nearby_boxes(contours, distance_threshold=35):
    if not contours:
        return []

    boxes = [cv2.boundingRect(c) for c in contours]
    merged = []
    used = [False] * len(boxes)

    for i in range(len(boxes)):
        if used[i]:
            continue

        x1, y1, w1, h1 = boxes[i]
        mx1, my1 = x1, y1
        mx2, my2 = x1 + w1, y1 + h1
        used[i] = True

        cx1 = x1 + w1 / 2
        cy1 = y1 + h1 / 2

        for j in range(i + 1, len(boxes)):
            if used[j]:
                continue

            x2, y2, w2, h2 = boxes[j]
            cx2 = x2 + w2 / 2
            cy2 = y2 + h2 / 2

            dist = ((cx1 - cx2) ** 2 + (cy1 - cy2) ** 2) ** 0.5
            if dist < distance_threshold:
                mx1 = min(mx1, x2)
                my1 = min(my1, y2)
                mx2 = max(mx2, x2 + w2)
                my2 = max(my2, y2 + h2)
                used[j] = True

        merged.append((mx1, my1, mx2 - mx1, my2 - my1))

    return merged


def boxes_to_contours(boxes):
    contours = []
    for x, y, w, h in boxes:
        contour = np.array([
            [[x, y]],
            [[x + w, y]],
            [[x + w, y + h]],
            [[x, y + h]]
        ], dtype=np.int32)
        contours.append(contour)
    return contours


def detect_hazards(enhanced_image):
    """
    Full hybrid hazard detection:
    1. Detect road mask
    2. Detect pothole mask
    3. Detect crack mask
    4. Merge contours
    """
    color_image = cv2.cvtColor(enhanced_image, cv2.COLOR_GRAY2BGR)
    road_mask = detect_road_mask(color_image)

    pothole_blackhat, pothole_mask = detect_pothole_mask(enhanced_image, road_mask)
    crack_blackhat, crack_mask = detect_crack_mask(enhanced_image, road_mask)

    pothole_contours = get_filtered_contours(
        pothole_mask, is_valid_pothole_contour, top_n=2
    )
    crack_contours = get_filtered_contours(
        crack_mask, is_valid_crack_contour, top_n=4
    )

    all_contours = pothole_contours + crack_contours
    merged_boxes = merge_nearby_boxes(all_contours, distance_threshold=25)
    final_contours = boxes_to_contours(merged_boxes)

    final_contours = sorted(
        final_contours,
        key=lambda c: cv2.contourArea(c),
        reverse=True
    )

    final_contours = [c for c in final_contours if cv2.contourArea(c) >= 3000][:2]

    combined_mask = cv2.bitwise_or(pothole_mask, crack_mask)

    return {
        "road_mask": road_mask,
        "pothole_blackhat": pothole_blackhat,
        "pothole_mask": pothole_mask,
        "crack_blackhat": crack_blackhat,
        "crack_mask": crack_mask,
        "combined": combined_mask,
        "contours": final_contours
    }