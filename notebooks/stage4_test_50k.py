import time
import gym
import numpy as np
from stable_baselines3 import PPO
from env_4_lane_speed_steeringsmooth_direction_alignment import CarEnv

print("\nLoading Stage-4 model...\n")

# -----------------------------
# Load trained model
# -----------------------------
model_path = "models/1764068092/50000"  # <-- put correct path
model = PPO.load(model_path)

env = CarEnv()
EPISODES = 5

lane_offsets = []
heading_errors = []
speeds = []
sideways_drifts = []

termination_stats = {
    "collision": 0,
    "lane_invasion": 0,
    "timeout": 0,
    "off_lane": 0
}

for ep in range(1, EPISODES + 1):
    print(f"\n--- EPISODE {ep} ---")
    obs = env.reset()
    done = False
    step = 0

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, info = env.step(action)

        step += 1

        # Collect metrics
        if info["lane_offset"] is not None:
            lane_offsets.append(info["lane_offset"])

        if "heading_error" in info:
            heading_errors.append(abs(info["heading_error"]))

        if "kmh" in info:
            speeds.append(info["kmh"])

        if "sideways_drift" in info:
            sideways_drifts.append(abs(info["sideways_drift"]))

        # Pretty logging every 50 steps
        if step % 50 == 0:
            print(f"[STEP {step}]  Speed: {info['kmh']} km/h | "
                  f"Lane offset: {info['lane_offset']:.2f} m | "
                  f"Heading error: {info.get('heading_error', 0):.1f}° | "
                  f"Reward: {reward:.2f}")

        # Episode termination
        if done:
            reason = info.get("termination_reason", "timeout")

            if reason in termination_stats:
                termination_stats[reason] += 1
            else:
                termination_stats["timeout"] += 1

            print(f"Episode ended. Reason: {reason}")
            break

# -----------------------------
# TEST SUMMARY
# -----------------------------
print("\n=== STAGE-4 TEST SUMMARY ===")

print(f"Average lane offset: {np.mean(lane_offsets):.3f} m")
centered_pct = sum(1 for x in lane_offsets if x < 0.30) / len(lane_offsets) * 100
print(f"Centered (<0.3 m): {centered_pct:.2f}%")

print(f"Avg heading error: {np.mean(heading_errors):.1f}°")
print(f"Avg speed: {np.mean(speeds):.1f} km/h")

if len(sideways_drifts) > 0:
    print(f"Avg sideways drift: {np.mean(sideways_drifts):.3f}")

print(f"\nTermination stats: {termination_stats}")
