import cv2
import numpy as np


def crop_image(image):
    # Remove sky and car hood, keep road area
    return image[60:135, :, :]


def convert_to_yuv(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2YUV)


def resize_image(image):
    return cv2.resize(image, (200, 66))


def blur_image(image):
    return cv2.GaussianBlur(image, (3, 3), 0)


def normalize_image(image):
    return image.astype(np.float32) / 255.0


def preprocess_image(image):
    image = crop_image(image)
    image = convert_to_yuv(image)
    image = resize_image(image)
    image = blur_image(image)
    image = normalize_image(image)
    return image