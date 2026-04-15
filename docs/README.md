# Self-Driving Car Simulation Project Using CNN

## Project Objective
The goal of this project is to train a CNN model that predicts the steering angle of a self-driving car using images from the front center camera in the Udacity simulator.

## Project Structure
- `src/` contains all Python scripts
- `data/raw/` contains collected simulator data
- `models/` contains trained models
- `outputs/graphs/` contains histogram and training graphs
- `outputs/recordings/` contains screen recordings

## Scripts
- `data_analysis.py` - checks steering angle distribution
- `data_preprocessing.py` - preprocesses images
- `augment.py` - applies random augmentation
- `batch_generator.py` - creates training batches
- `model_train.py` - trains the CNN model
- `inference.py` - runs the trained model with the simulator

## How to Run

### 1. Activate virtual environment
```bash
venv\Scripts\activate