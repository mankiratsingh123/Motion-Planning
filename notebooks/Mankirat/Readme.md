# Autonomous Driving RL Environment (CARLA)

This project implements a custom OpenAI Gym environment (`Enviornment_6.py`) for training autonomous driving agents using the CARLA simulator (Version 0.9.15). It integrates a Convolutional Neural Network (CNN) for visual state processing and uses a continuous action space for vehicle control.

## Features
* **Custom Gym Environment:** Fully compatible with OpenAI Gym API (`gym.Env`).
* **Visual Perception:** Uses a Semantic Segmentation camera processed via a pre-trained CNN.
* **Reward Function:** Incentivizes lane keeping, speed matching, and smooth control while penalizing collisions and drift.
* **Lead Car Logic:** Includes a scripted lead vehicle to practice distance keeping and overtaking logic.

## Prerequisites
* **Python 3.7.9**
* **CARLA Simulator:** Version 0.9.15 (Must be running in server mode)
* **Pre-trained CNN:** A `.h5` model file is required for the environment to initialize.

## Installation

1.  **Clone the repository:**
    ```bash
    git clone 
    ```

2.  **Install dependencies:**
    ```bash
    pip install numpy opencv-python gym tensorflow carla
    ```

3.  **Model Setup:**
    * Place your pre-trained CNN model (e.g., `model_saved_from_CNN.h5`) in the project directory.
    * **Crucial:** Update the path in `Enviornment_6.py` (line 74) to point to your local model file:
        ```python
        self.cnn_model = load_model('path/to/your/model.h5', compile=True)
        ```

##  Usage

### Running the Environment
Ensure the CARLA server is running on `localhost:2000`.

```python
from Enviornment_6 import CarEnv

env = CarEnv()
obs = env.reset()

done = False
while not done:
    # Action format: [Steer, Throttle, Brake]
    action = [0.0, 0.5, 0.0] 
    obs, reward, done, info = env.step(action)