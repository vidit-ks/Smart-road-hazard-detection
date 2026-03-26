import cv2


def calculate_contour_score(contour):
    area = cv2.contourArea(contour)

    if area < 2000:
        return 0
    elif area < 8000:
        return 1
    elif area < 25000:
        return 2
    else:
        return 3


def classify_severity(total_score: int, hazard_count: int, largest_area: float):
    if hazard_count == 0:
        return "Low"

    # weak detections should stay Low
    if total_score <= 1:
        return "Low"

    # if all contours are small, keep severity low
    if largest_area < 5000:
        return "Low"

    if total_score <= 3:
        return "Low"
    elif total_score <= 5:
        return "Medium"
    return "High"


def analyze_hazards(contours):
    scores = [calculate_contour_score(c) for c in contours]
    total_score = sum(scores)
    hazard_count = len(contours)

    largest_area = 0
    if contours:
        largest_area = max(cv2.contourArea(c) for c in contours)

    severity = classify_severity(total_score, hazard_count, largest_area)

    return {
        "hazard_count": hazard_count,
        "scores": scores,
        "total_score": total_score,
        "largest_area": largest_area,
        "severity": severity
    }