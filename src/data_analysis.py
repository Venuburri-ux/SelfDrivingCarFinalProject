import os
import pandas as pd
import matplotlib.pyplot as plt

DATA_DIR = os.path.join("data", "raw")
CSV_PATH = os.path.join(DATA_DIR, "driving_log.csv")


def load_dataset():
    columns = ["center", "left", "right", "steering", "throttle", "brake", "speed"]
    df = pd.read_csv(CSV_PATH, names=columns)
    return df


def main():
    df = load_dataset()

    print("Dataset shape:", df.shape)
    print(df.head())
    print("\nSteering summary:")
    print(df["steering"].astype(float).describe())

    os.makedirs(os.path.join("outputs", "graphs"), exist_ok=True)

    plt.figure(figsize=(10, 5))
    plt.hist(df["steering"].astype(float), bins=31)
    plt.title("Steering Angle Distribution")
    plt.xlabel("Steering Angle")
    plt.ylabel("Count")
    plt.grid(True)
    plt.savefig(os.path.join("outputs", "graphs", "steering_histogram.png"))
    plt.show()


if __name__ == "__main__":
    main()