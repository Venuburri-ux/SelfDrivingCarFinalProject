import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, Flatten, Dense, Dropout, Lambda
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint

from batch_generator import batch_generator

DATA_DIR = os.path.join("data", "raw")
CSV_PATH = os.path.join(DATA_DIR, "driving_log.csv")


def load_dataset():
    columns = ["center", "left", "right", "steering", "throttle", "brake", "speed"]
    df = pd.read_csv(CSV_PATH, names=columns)

    image_paths = df["center"].values
    steering_angles = df["steering"].astype(float).values

    return train_test_split(
        image_paths,
        steering_angles,
        test_size=0.2,
        random_state=42
    )


def nvidia_model():
    model = Sequential([
        Lambda(lambda x: x, input_shape=(66, 200, 3)),
        Conv2D(24, (5, 5), strides=(2, 2), activation="relu"),
        Conv2D(36, (5, 5), strides=(2, 2), activation="relu"),
        Conv2D(48, (5, 5), strides=(2, 2), activation="relu"),
        Conv2D(64, (3, 3), activation="relu"),
        Conv2D(64, (3, 3), activation="relu"),
        Flatten(),
        Dense(100, activation="relu"),
        Dropout(0.5),
        Dense(50, activation="relu"),
        Dense(10, activation="relu"),
        Dense(1)
    ])

    model.compile(optimizer=Adam(learning_rate=1e-4), loss="mse")
    return model


def plot_history(history):
    os.makedirs(os.path.join("outputs", "graphs"), exist_ok=True)

    plt.figure(figsize=(10, 5))
    plt.plot(history.history["loss"], label="Training Loss")
    plt.plot(history.history["val_loss"], label="Validation Loss")
    plt.title("Training and Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join("outputs", "graphs", "training_history.png"))
    plt.show()


def main():
    os.makedirs("models", exist_ok=True)

    X_train, X_valid, y_train, y_valid = load_dataset()

    print(f"Training samples: {len(X_train)}")
    print(f"Validation samples: {len(X_valid)}")

    model = nvidia_model()

    checkpoint = ModelCheckpoint(
        filepath=os.path.join("models", "best_model.h5"),
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    )

    history = model.fit(
        batch_generator(X_train, y_train, batch_size=64, is_training=True, data_dir=DATA_DIR),
        steps_per_epoch=300,
        epochs=10,
        validation_data=batch_generator(X_valid, y_valid, batch_size=64, is_training=False, data_dir=DATA_DIR),
        validation_steps=100,
        callbacks=[checkpoint],
        verbose=1
    )

    model.save(os.path.join("models", "final_model.h5"))
    print("Model saved to models/final_model.h5")

    plot_history(history)


if __name__ == "__main__":
    main()