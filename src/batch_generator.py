import random
import numpy as np

from utils import load_image
from data_preprocessing import preprocess_image
from augment import augment_image


def batch_generator(image_paths, steering_angles, batch_size, is_training, data_dir):
    while True:
        images = []
        steers = []

        for _ in range(batch_size):
            index = random.randint(0, len(image_paths) - 1)

            image = load_image(data_dir, image_paths[index])
            steering = float(steering_angles[index])

            if is_training and random.random() < 0.6:
                image, steering = augment_image(image, steering)

            image = preprocess_image(image)

            images.append(image)
            steers.append(steering)

        yield np.asarray(images), np.asarray(steers)