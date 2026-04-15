import os
import cv2
import numpy as np
import pandas as pd

os.makedirs("data/raw/IMG", exist_ok=True)

rows = []

h, w = 160, 320

for i in range(300):
    img = np.zeros((h, w, 3), dtype=np.uint8)

    # Sky gradient
    for y in range(60):
        blue = 180 + y // 3
        img[y, :] = (blue, 200, 135)

    # Far ground
    img[60:80, :] = (70, 120, 70)

    # Road polygon for perspective
    road = np.array([
        [60, h],
        [260, h],
        [210, 75],
        [110, 75]
    ], np.int32)
    cv2.fillPoly(img, [road], (55, 55, 55))

    # Random curve offset
    offset = np.random.randint(-35, 36)

    # Left and right road edges
    cv2.line(img, (60, h), (110 + offset, 75), (200, 200, 200), 2)
    cv2.line(img, (260, h), (210 + offset, 75), (200, 200, 200), 2)

    # Center lane line, dashed
    for y1 in range(85, h, 18):
        y2 = min(y1 + 10, h)
        x1 = int(w // 2 + offset * (h - y1) / (h - 75))
        x2 = int(w // 2 + offset * (h - y2) / (h - 75))
        cv2.line(img, (x1, y1), (x2, y2), (255, 255, 255), 3)

    # Add slight blur/noise for realism
    noise = np.random.normal(0, 8, img.shape).astype(np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    img = cv2.GaussianBlur(img, (3, 3), 0)

    filename = f"img_{i}.jpg"
    path = os.path.join("data/raw/IMG", filename)
    cv2.imwrite(path, img)

    steering = offset / 35.0
    steering = max(-1.0, min(1.0, steering))

    rows.append([filename, "", "", steering, 0, 0, 0])

df = pd.DataFrame(rows)
df.to_csv("data/raw/driving_log.csv", index=False, header=False)

print("More realistic dataset created!")