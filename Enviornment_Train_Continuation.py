from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
import os
import time
import carla 
from Enviornment_6 import CarEnv  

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
# Clean CARLA World
# -----------------------------
def clean_carla_world():
    """Remove ghost cars from previous runs"""
    try:
        client = carla.Client("localhost", 2000)
        client.set_timeout(10.0)
        world = client.get_world()
        
        # Destroy all vehicles and sensors
        actor_count = 0
        for actor in world.get_actors().filter('vehicle.*'):
            try: 
                actor.destroy()
                actor_count += 1
            except: 
                pass
        
        sensor_count = 0
        for actor in world.get_actors().filter('sensor.*'):
            try: 
                actor.destroy()
                sensor_count += 1
            except: 
                pass
        
        print(f"🧹 CARLA cleaned: {actor_count} vehicles, {sensor_count} sensors")
        time.sleep(2)
    except Exception as e:
        print(f"Cleanup warning: {e}")

# -----------------------------
# Load Environment
# -----------------------------
clean_carla_world()
env = CarEnv()
env.reset()

# -----------------------------
# LOAD SAVED MODEL
# -----------------------------
model_path = "models/1765344663/ppo_traffic_stage6_2653248_steps"  # Change As Needed

print(f"Loading model from: {model_path}")
model = PPO.load(model_path, env=env, tensorboard_log=logdir)

# -----------------------------
# Set Entropy Coefficient
# -----------------------------
model.ent_coef = 0.003  # Tiny exploration (keep as-is)
print(f"Entropy coefficient set to: {model.ent_coef}")

# -----------------------------
# SETUP CHECKPOINT CALLBACK
# -----------------------------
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
print(f"Starting from step: {model.num_timesteps}")

model.learn(
    total_timesteps=TIMESTEPS,
    reset_num_timesteps=False,
    tb_log_name="PPO_Final_Run",
    callback=checkpoint_callback
)

# -----------------------------
# Save final model
# -----------------------------
final_path = f"{models_dir}/ppo_traffic_stage6_final"
model.save(final_path)

print(f"\n{'='*60}")
print(f"Training finished!")
print(f"Model saved to: {final_path}")
print(f"Total steps trained: {model.num_timesteps}")
print(f"{'='*60}")