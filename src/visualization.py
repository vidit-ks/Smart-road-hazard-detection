import cv2


def draw_hazards(image, contours, severity: str):
    """
    Draw bounding boxes, hazard labels, and severity information.
    """
    output = image.copy()

    for i, contour in enumerate(contours, start=1):
        x, y, w, h = cv2.boundingRect(contour)
        area = cv2.contourArea(contour)

        cv2.rectangle(output, (x, y), (x + w, y + h), (0, 0, 255), 2)

        label = f"H{i} | Area: {int(area)} px"
        cv2.putText(
            output,
            label,
            (x, max(y - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            2
        )

    cv2.putText(
        output,
        f"Severity: {severity}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 255, 0),
        2
    )

    cv2.putText(
        output,
        f"Hazards: {len(contours)}",
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 0, 0),
        2
    )

    return output


def save_image(path: str, image):
    """
    Save image to disk.
    """
    cv2.imwrite(path, image)