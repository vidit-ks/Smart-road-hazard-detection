import cv2
import numpy as np


def load_image(image_path: str):
    """
    Load an image from the given path.
    """
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Could not load image from path: {image_path}")
    return image


def resize_image(image, width: int = 800):
    """
    Resize image while maintaining aspect ratio.
    """
    h, w = image.shape[:2]
    aspect_ratio = h / w
    new_height = int(width * aspect_ratio)
    resized = cv2.resize(image, (width, new_height))
    return resized


def convert_to_grayscale(image):
    """
    Convert BGR image to grayscale.
    """
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def reduce_noise(gray_image, kernel_size: int = 5):
    """
    Apply Gaussian blur to reduce noise.
    """
    return cv2.GaussianBlur(gray_image, (kernel_size, kernel_size), 0)


def enhance_contrast(gray_image):
    """
    Apply histogram equalization to improve contrast.
    """
    return cv2.equalizeHist(gray_image)


def preprocess_image(image_path: str):
    """
    Complete preprocessing pipeline.
    Returns original image, resized image, grayscale, blurred, and enhanced image.
    """
    original = load_image(image_path)
    resized = resize_image(original)
    gray = convert_to_grayscale(resized)
    blurred = reduce_noise(gray)
    enhanced = enhance_contrast(blurred)

    return {
        "original": original,
        "resized": resized,
        "gray": gray,
        "blurred": blurred,
        "enhanced": enhanced
    }