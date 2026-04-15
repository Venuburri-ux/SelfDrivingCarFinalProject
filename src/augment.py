import cv2
import numpy as np
import random


def random_flip(image, steering):
    if random.random() < 0.5:
        image = cv2.flip(image, 1)
        steering = -steering
    return image, steering


def random_brightness(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    ratio = 1.0 + 0.4 * (np.random.rand() - 0.5)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * ratio, 0, 255)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def random_zoom(image):
    h, w, _ = image.shape
    scale = 1.0 + np.random.uniform(0, 0.2)
    new_h, new_w = int(h / scale), int(w / scale)

    top = np.random.randint(0, h - new_h + 1)
    left = np.random.randint(0, w - new_w + 1)

    image = image[top:top + new_h, left:left + new_w]
    image = cv2.resize(image, (w, h))
    return image


def random_pan(image):
    h, w, _ = image.shape
    x_shift = np.random.randint(-20, 21)
    y_shift = np.random.randint(-10, 11)

    matrix = np.float32([[1, 0, x_shift], [0, 1, y_shift]])
    return cv2.warpAffine(image, matrix, (w, h))


def random_rotate(image, steering):
    h, w, _ = image.shape
    angle = np.random.uniform(-10, 10)
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
    image = cv2.warpAffine(image, matrix, (w, h))
    steering += angle * 0.002
    return image, steering


def augment_image(image, steering):
    image, steering = random_flip(image, steering)

    if random.random() < 0.5:
        image = random_brightness(image)

    if random.random() < 0.5:
        image = random_zoom(image)

    if random.random() < 0.5:
        image = random_pan(image)

    if random.random() < 0.5:
        image, steering = random_rotate(image, steering)

    return image, steering