import time
import gym
import numpy as np
from stable_baselines3 import PPO
from Enviornment_6 import CarEnv

print("\nLoading Stage-6 Traffic model (Flight Recorder Mode)...\n")

# --- UPDATE YOUR MODEL PATH HERE ---
model_path = "models/1765344663 ( Stage 6 Experiments)/ppo_traffic_stage6_2653248_steps" # Change As Needed
model = PPO.load(model_path)

env = CarEnv()
EPISODES = 10  # Reduced to 10 for a cleaner table, increase if needed

# Store summary results for the final table
episode_summaries = []

for ep in range(1, EPISODES + 1):
    print(f"\n--- EPISODE {ep} ---")
    obs = env.reset()
    
    # Wait for physics
    print("Waiting for world to settle...")
    time.sleep(2.0)
    
    done = False
    step = 0
    total_reward = 0
    
    # Data Collectors for this episode
    log_steer = []
    log_brake = []
    log_speed = []
    log_dist = []
    log_offset = []
    log_herror = []
    log_ferror = []
    
    while not done:
        action, _ = model.predict(obs, deterministic=False)
        obs, reward, done, info = env.step(action)
        step += 1
        total_reward += reward

        # --- 1. CAPTURE ACTIONS ---
        # Action space is [Steer, Throttle, Brake]
        # Steer is [-1, 1], Brake is [0, 1]
        steer_val = float(action[0])
        brake_val = np.clip(float(action[2]), 0.0, 1.0)
        
        log_steer.append(abs(steer_val)) # We care about magnitude (how hard it turns)
        log_brake.append(brake_val)

        # --- 2. CAPTURE SENSORS (Safe Get) ---
        speed = info.get('kmh', 0.0)
        dist = info.get('dist_to_lead', 0.0)
        offset = info.get('lane_offset', 0.0)
        herror = info.get('heading_error', 0.0)
        ferror = info.get('future_heading_error', 0.0) # Curve anticipation

        log_speed.append(speed)
        log_dist.append(dist)
        log_offset.append(abs(offset))
        log_herror.append(abs(herror))
        log_ferror.append(abs(ferror))

        # Live Print (Simplified)
        if step % 20 == 0:
            status = "TRAFFIC" if "dist_to_lead" in info else "OPEN ROAD"

            print(f"[Step {step}] {status} | Dist: {dist:.1f}m | Speed: {speed:.0f} | Brake: {brake_val:.2f} | Steer: {steer_val:.2f}")

        if done:
            reason = info.get('termination_reason', 'timeout')
            print(f">>> EPISODE ENDED: {reason.upper()}")
            
            status = "PASSED" if reason == "timeout" else "FAILED"

            # Save averages for this episode
            episode_summaries.append({
                "ep": ep,
                "status": status,
                "reason": reason,
                "avg_speed": np.mean(log_speed),
                "avg_brake": np.mean(log_brake),
                "avg_steer": np.mean(log_steer),
                "avg_offset": np.mean(log_offset),
                "avg_herror": np.mean(log_herror),
                "avg_ferror": np.mean(log_ferror)
            })
    
            break

# ==========================================
#           FLIGHT RECORDER SUMMARY
# ==========================================
print("\n" + "="*100)
print(f"{'EP':<3} | {'STATUS':<7} | {'REASON':<10} | {'SPD':<5} | {'BRK':<5} | {'STR':<5} | {'OFF':<5} | {'HERR':<5} | {'FERR':<5}")
print("-" * 100)

passed_count = 0
for res in episode_summaries:
    if res['status'] == "PASSED":
        passed_count += 1
        
    print(
        f"{res['ep']:<3} | "
        f"{res['status']:<7} | "
        f"{res['reason']:<10} | "
        f"{res['avg_speed']:<5.1f} | "
        f"{res['avg_brake']:<5.2f} | "
        f"{res['avg_steer']:<5.2f} | "
        f"{res['avg_offset']:<5.2f} | "
        f"{res['avg_herror']:<5.1f} | "
        f"{res['avg_ferror']:<5.1f}"
    )

print("-" * 100)
success_rate = (passed_count / EPISODES) * 100
print(f"TOTAL SUCCESS RATE: {success_rate:.1f}%")
print("="*100)
print("LEGEND:")
print("SPD: Avg Speed (km/h)  | BRK: Avg Brake (0-1) | STR: Avg Steer Magnitude (0-1)")
print("OFF: Avg Lane Offset (m)| HERR: Heading Err (deg)| FERR: Future/Curve Err (deg)")