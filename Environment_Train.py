"""Make Sure to run for only 50,000 steps to test reward structure and make sure carla is running."""

from stable_baselines3 import PPO
import os
from Enviornment_6 import CarEnv
import time

print("Starting 50,000-step test run...")

# -----------------------------
# Setup folders
# -----------------------------
timestamp = int(time.time())
models_dir = f"models/{timestamp}/"
logdir = f"logs/{timestamp}/"

os.makedirs(models_dir, exist_ok=True)
os.makedirs(logdir, exist_ok=True)

# -----------------------------
# Load Environment
# -----------------------------
env = CarEnv()
env.reset()

# -----------------------------
# PPO CONFIG (safe learning rate)
# -----------------------------
model = PPO(
    "MlpPolicy",
    env,
    verbose=1,
    learning_rate=1e-4,
    n_steps=4096,
    batch_size=1024,
    gamma=0.995,
    gae_lambda=0.95,
    clip_range=0.2,
    ent_coef=0.01,
    vf_coef=0.5,
    tensorboard_log=logdir
)
# -----------------------------
# ONLY 50,000 STEPS (for testing reward)
# -----------------------------
TIMESTEPS = 50_000

print("Training for 50,000 steps...")
model.learn(
    total_timesteps=TIMESTEPS,
    reset_num_timesteps=True,
    tb_log_name="PPO_50k"
)

# -----------------------------
# Save model
# -----------------------------
model_path = f"{models_dir}/50000"
model.save(model_path)

print(f"Training finished. Model saved to: {model_path}")