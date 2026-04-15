import os
import cv2


def load_image(data_dir, image_path):
    image_path = image_path.strip()
    filename = os.path.basename(image_path)
    full_path = os.path.join(data_dir, "IMG", filename)
    image = cv2.imread(full_path)

    if image is None:
        raise FileNotFoundError(f"Could not load image: {full_path}")

    return image