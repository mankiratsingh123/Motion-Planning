from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback  # <--- NEW IMPORT
import os
from env_6_stage6 import CarEnv
import time

print("Loading saved model to continue training...")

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
# LOAD SAVED MODEL
# -----------------------------
# Ensure this matches your best model path
model_path = "models/1765167697/ppo_traffic_stage6_1803248_step_safe_slow_model"  

print(f"Loading model from: {model_path}")
model = PPO.load(model_path, env=env, tensorboard_log=logdir)
# --- NEW: KILL THE NOISE ---
model.ent_coef = 0.0  # <--- FORCE SMOOTHNESS
# ---------------------------

# -----------------------------
# SETUP CHECKPOINT CALLBACK
# -----------------------------
# Save a model every 50,000 steps
checkpoint_callback = CheckpointCallback(
    save_freq=50000,
    save_path=models_dir,
    name_prefix="ppo_traffic_stage6"
)

# -----------------------------
# THE BIG RUN (500,000 Steps)
# -----------------------------
TIMESTEPS = 500_000 

print(f"Resuming training for {TIMESTEPS} steps...")

model.learn(
    total_timesteps=TIMESTEPS,
    reset_num_timesteps=False,
    tb_log_name="PPO_Final_Run",
    callback=checkpoint_callback  # <--- ENABLE CALLBACK HERE
)

# -----------------------------
# Save final model
# -----------------------------
final_path = f"{models_dir}/500k_finished"
model.save(final_path)

print(f"Training finished. Model saved to: {final_path}")