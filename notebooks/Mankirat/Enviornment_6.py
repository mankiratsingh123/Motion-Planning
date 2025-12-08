# Added advanced reward shaping for Stage 6 environment
# Addded lead car spawning logic
# future steps-> add more traffic and then navigation

import random
import time
import numpy as np
import math
import cv2
import gym
from gym import spaces
import carla
from tensorflow.keras.models import load_model

SECONDS_PER_EPISODE = 25
HEIGHT = 240
WIDTH = 320
HEIGHT_REQUIRED_PORTION = 0.5
WIDTH_REQUIRED_PORTION = 0.9
SHOW_PREVIEW = True
SEED = 123


class CarEnv(gym.Env):
    SHOW_CAM = SHOW_PREVIEW
    im_width = WIDTH
    im_height = HEIGHT
    CAMERA_POS_Z = 1.3
    CAMERA_POS_X = 1.4

    def __init__(self):
        super(CarEnv, self).__init__()


        # -----------------------------
        # ACTION SPACE (Stage-5)
        # steer ∈ [-1, 1], throttle_raw ∈ [-1, 1] → throttle ∈ [0,1], brake ∈ [0,1]
        # -----------------------------
        self.action_space = spaces.Box(
            low=np.array([-1.0, -1.0, 0.0]),
            high=np.array([1.0, 1.0, 1.0]),
            dtype=np.float32
        )

        # -----------------------------
        # OBSERVATION SPACE (CNN embedding)
        # -----------------------------
        self.height_from = int(HEIGHT * (1 - HEIGHT_REQUIRED_PORTION))
        self.width_from = int((WIDTH - WIDTH * WIDTH_REQUIRED_PORTION) / 2)
        self.width_to = self.width_from + int(WIDTH_REQUIRED_PORTION * WIDTH)
        self.new_height = HEIGHT - self.height_from
        self.new_width = self.width_to - self.width_from

        # NOTE: this matches your CNN output shape
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(7, 18, 8), dtype=np.float32
        )

        # CARLA setup
        self.client = carla.Client("localhost", 2000)
        self.client.set_timeout(60.0)
        self.world = self.client.get_world()
        self.settings = self.world.get_settings()
        self.settings.no_rendering_mode = not self.SHOW_CAM
        self.world.apply_settings(self.settings)

        self.blueprint_library = self.world.get_blueprint_library()
        self.model_3 = self.blueprint_library.filter("model3")[0]

        self.cnn_model = load_model(
            r'D:\Data Science\project\SelfDrive\RL_Full_Tutorial\model_saved_from_CNN.h5',
            compile=True
        )

        if self.SHOW_CAM:
            self.spectator = self.world.get_spectator()

        self.front_camera = None

    # ---------------------------------------------------------
    # CLEANUP
    # ---------------------------------------------------------
    def cleanup(self):
        for sensor in self.world.get_actors().filter('*sensor*'):
            sensor.destroy()
        for actor in self.world.get_actors().filter('*vehicle*'):
            actor.destroy()
        # clean up the lead car (traffic)
        if hasattr(self, 'lead_car') and self.lead_car is not None and self.lead_car.is_alive:
            self.lead_car.destroy()
        cv2.destroyAllWindows()

    # ---------------------------------------------------------
    # CNN processing
    # ---------------------------------------------------------
    def apply_cnn(self, im):
        img = np.float32(im) / 255.0
        img = np.expand_dims(img, axis=0)
        out = self.cnn_model([img, 0], training=False)
        out = np.squeeze(out)
        # NaN guard
        if not np.isfinite(out).all():
            print("[WARN] CNN produced NaN, fixing with nan_to_num")
            out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
        return out

    # ---------------------------------------------------------
    # STEP
    # ---------------------------------------------------------
    def step(self, action):

        # === CAMERA / SPECTATOR ===
        trans = self.vehicle.get_transform()
        if self.SHOW_CAM:
            self.spectator.set_transform(
                carla.Transform(
                    trans.location + carla.Location(z=20),
                    carla.Rotation(yaw=-180, pitch=-90)
                )
            )

        self.step_counter += 1

        # ======================================================
        # ACTION DECODING (Continuous)
        # ======================================================
        steer = float(np.clip(action[0], -1.0, 1.0))

        raw_throttle = float(action[1])
        throttle = (raw_throttle + 1.0) / 2.0   # [-1,1] → [0,1]
        throttle = float(np.clip(throttle, 0.0, 1.0))

        brake = float(np.clip(action[2], 0.0, 1.0))
        # ======================================================
        # COLLECT STATE BEFORE ANY REWARD LOGIC
        # ======================================================
        current_loc = self.vehicle.get_location()
        v = self.vehicle.get_velocity()
        kmh = 3.6 * math.sqrt(v.x**2 + v.y**2 + v.z**2)

        # calculate distance to lead car (for reward shaping later)
        distance_to_lead = 100.0
        if hasattr(self,'lead_car') and self.lead_car.is_alive:
            lead_loc = self.lead_car.get_location()
            distance_to_lead = current_loc.distance(lead_loc)
        
        if self.front_camera is not None and self.SHOW_CAM:
            cv2.imshow('Sem Camera', self.front_camera)
            cv2.waitKey(1)

        # ======================================================
        # INITIALIZE REWARD + DONE
        # ======================================================
        reward = 0.0
        done = False
        termination_reason = None

        # ======================================================
        # SAFETY CHECKS
        # ======================================================
        if len(self.collision_hist) > 0:
            reward -= 200 # huge penalty for hitting the car
            done = True
            termination_reason = "collision"
            self.cleanup()
            return self.image_for_CNN, reward, done, {"termination_reason": termination_reason}

        if len(self.lane_invade_hist) > 0:
            reward -= 200
            done = True
            termination_reason = "lane_invasion"
            self.cleanup()
            return self.image_for_CNN, reward, done, {"termination_reason": termination_reason}
        
        
        # --- CRITICAL FIX: DEFINE YAW & WAYPOINT HERE ---
        car_yaw = self.vehicle.get_transform().rotation.yaw
        waypoint = self.world.get_map().get_waypoint(current_loc, project_to_road=True)
        
        # --------- CURVE PREDICTION (Future waypoint 3m ahead) ---------
        future_wps = waypoint.next(3.0)
        if future_wps:
            next_wp = future_wps[0]
            future_yaw = next_wp.transform.rotation.yaw
            future_heading_error = (car_yaw - future_yaw + 180) % 360 - 180
            curve_severity = abs(future_heading_error)
        else:
            future_heading_error = 0.0
            curve_severity = 0.0

        reward += max(0.0, 1.2 - 0.03 * abs(future_heading_error))
        
        # Traffic Logic(Adaptive Cruise Control)
        if distance_to_lead > 30.0:
                    
                    # CHECK: Is the road straight? (Severity < 5 degrees)
                    if curve_severity < 5.0:
                        # STRAIGHT ROAD: GO FAST!
                        if kmh < 20: 
                            reward -= 1.0 # Lazy penalty
                        # Massive reward for high speed (up to 30 km/h)
                        reward += (kmh / 40.0) * 8.0 
                    
                    else:
                        # CURVY ROAD: SLOW DOWN!
                        # Target speed drops based on curve
                        safe_speed = max(10.0, 25.0 - 0.5 * curve_severity)
                        
                        if kmh > safe_speed:
                            reward -= (kmh - safe_speed) * 0.5 # Penalty for cornering too fast
                        else:
                            reward += 1.0 # Good job slowing down
                            
        # Scenario 2: Braking Zone (15m - 30m) -> Match speed
        elif distance_to_lead <= 30.0 and distance_to_lead > 15.0: # <--- MATCHES DANGER ZONE START
            target_speed = 15.0
            
            # If faster than 15, get a ticket
            if kmh > target_speed:
                reward -= (kmh - target_speed) * 0.5 
            else:
                reward += 1.0 # Good job slowing down
                
        # Scenario 3: DANGER ZONE (< 15m) -> CONTINUOUS PAIN
        elif distance_to_lead <= 15.0: # <--- EXPANDED ZONE
            reward -= 5.0 # Hot Stove Rule
            
            if kmh > 5.0:
                reward -= (kmh / 2.0)
            
            if brake > 0.5:
                reward += 10.0 # <--- HUGE COOKIE
        # ======================================================
        # BASIC SPEED SHAPING + STEP DISTANCE
        # ======================================================
        if kmh < 1.0:
            reward -= 3.0
        if kmh < 5:
            reward -= 1.0

        # ---------- STEP DISTANCE (MUST ALWAYS RUN) ----------
        current_location = self.vehicle.get_location()

        if hasattr(self, "prev_location"):
            step_distance = current_location.distance(self.prev_location)
        else:
            step_distance = 0.0
        self.prev_location = current_location
        # Forward movement reward (drives learning)
        reward += step_distance * 10.0
        # ======================================================
        # WAYPOINT + LANE OFFSET + HEADING ERROR
        # ======================================================
        
        lane_center = waypoint.transform.location
        lane_offset = current_loc.distance(lane_center)

        wp_yaw = waypoint.transform.rotation.yaw
        car_yaw = self.vehicle.get_transform().rotation.yaw
        heading_error = (car_yaw - wp_yaw + 180) % 360 - 180

        # Alignment reward
        reward += max(0.0, 1.5 - 0.03 * abs(heading_error))

        # Heading penalties
        if abs(heading_error) > 25: reward -= 1
        if abs(heading_error) > 45: reward -= 3
        if abs(heading_error) > 90: reward -= 10

        # Drift penalty
        lat_vel = abs(
            v.y * math.cos(math.radians(car_yaw)) -
            v.x * math.sin(math.radians(car_yaw))
        )
        if lat_vel > 0.5:
            reward -= 0.02 * lat_vel

        # ======================================================
        # LANE KEEPING
        # ======================================================
        if lane_offset < 0.3:
            reward += 2
        elif lane_offset < 0.6:
            reward += 1
        elif lane_offset < 1.0:
            reward += 0.5
        elif lane_offset > 1.5:
            reward -= 2

        if lane_offset > 2.5:
            reward -= 200
            done = True
            termination_reason = "off_lane"
            self.cleanup()
            return self.image_for_CNN, reward, done, {
                "kmh": kmh, "lane_offset": lane_offset,
                "step_distance": step_distance,
                "termination_reason": termination_reason,
                "heading_error": heading_error,
                "sideways_drift": lat_vel
            }

        # ======================================================
        #                   STAGE 5 LOGIC
        # ======================================================
        # --------- SAFE SPEED MODEL ---------
        safe_speed = max(12.0, 32.0 - 0.35 * curve_severity)
        speed_error = abs(kmh - safe_speed)

        reward += max(0.0, 3.0 - 0.1 * speed_error)
        if kmh > safe_speed:
            reward -= 0.2 * (kmh - safe_speed)

        # if abs(heading_error) > 90:
        #     brake = 1.0

        # if curve_severity > 20 and lane_offset > 0.6:
        #     reward -= 1.0 + 0.05 * (curve_severity - 20)

        # --------- FINAL MERGE ---------
        throttle = throttle * (1.0 - brake)
        if brake > 0.7:
            throttle = 0.0

        # ======================================================
        # APPLY FINAL CONTROL (THIS IS THE ONLY APPLY_CONTROL)
        # ======================================================
        self.vehicle.apply_control(
            carla.VehicleControl(
                throttle=throttle,
                steer=steer,
                brake=brake
            )
        )

        # ======================================================
        # TIMEOUT HANDLING
        # ======================================================
        if self.episode_start + SECONDS_PER_EPISODE < time.time():
            done = True
            termination_reason = termination_reason or "timeout"
            self.cleanup()
            return self.image_for_CNN, reward, done, {
                "kmh": kmh,
                "lane_offset": lane_offset,
                "heading_error": heading_error,
                "future_heading_error": future_heading_error,
                "curve_severity": curve_severity,
                "step_distance": step_distance,
                "termination_reason": termination_reason,
                "sideways_drift": lat_vel
            }

        # ======================================================
        # CNN OBSERVATION
        # ======================================================
        cropped = self.front_camera[self.height_from:, self.width_from:self.width_to]
        self.image_for_CNN = self.apply_cnn(cropped)

        # ======================================================
        # DEBUG PRINTING
        # ======================================================
        if self.step_counter % 50 == 0:
            print(f"[STEP {self.step_counter}]")
            print(f"  Steer: {steer:+.2f} | Throttle: {throttle:.2f} | Brake: {brake:.2f} | Speed: {kmh:.1f} km/h")
            print(f"  Offset: {lane_offset:.2f} | Curve: {curve_severity:.1f} | HErr: {heading_error:.1f} | FHErr: {future_heading_error:.1f}")
            print(f"  Reward: {reward:.2f}")

        return self.image_for_CNN, reward, done, {
            "kmh": kmh,
            "dist_to_lead": distance_to_lead,
            "lane_offset": lane_offset,
            "heading_error": heading_error,
            "future_heading_error": future_heading_error,
            "curve_severity": curve_severity,
            "step_distance": step_distance,
            "termination_reason": termination_reason,
            "sideways_drift": lat_vel
        }


    # ---------------------------------------------------------
    # RESET
    # ---------------------------------------------------------
    def reset(self, seed=SEED):

        # Histories & actor tracking
        self.collision_hist = []
        self.lane_invade_hist = []
        self.actor_list = []
        self.step_counter = 0

    # === SPAWN LOOP ===
        # Try finding a valid spawn point until BOTH cars spawn successfully
        while True:
            # 1. Try to spawn Ego Vehicle
            spawn_points = self.world.get_map().get_spawn_points()
            spawn_point = random.choice(spawn_points)
            
            # Use try_spawn_actor (Safe Mode)
            self.vehicle = self.world.try_spawn_actor(self.model_3, spawn_point)
            
            if self.vehicle is None:
                # Spawn point blocked, try again
                continue 
            
            self.actor_list.append(self.vehicle)

            # 2. Try to spawn Lead Vehicle
            lead_transform = carla.Transform(
                spawn_point.transform(carla.Location(x=15, z=0.5)),
                spawn_point.rotation
            )
            self.lead_car = self.world.try_spawn_actor(self.model_3, lead_transform)

            if self.lead_car is not None:
                # SUCCESS! Both cars exist.
                self.lead_car.set_autopilot(True) 
                tm = self.client.get_trafficmanager()
                tm.set_desired_speed(self.lead_car, 15.0) 
                tm.ignore_lights_percentage(self.lead_car, 100.0)
                break # Exit the loop and start the episode
            else:
                # FAIL: Lead car couldn't spawn. Destroy Ego and try again.
                self.vehicle.destroy()
                self.actor_list.remove(self.vehicle)
                continue
        # Semantic camera
        sem_cam_bp = self.blueprint_library.find('sensor.camera.semantic_segmentation')
        sem_cam_bp.set_attribute("image_size_x", f"{self.im_width}")
        sem_cam_bp.set_attribute("image_size_y", f"{self.im_height}")
        sem_cam_bp.set_attribute("fov", "90")

        cam_transform = carla.Transform(
            carla.Location(z=self.CAMERA_POS_Z, x=self.CAMERA_POS_X)
        )

        self.sensor = self.world.spawn_actor(sem_cam_bp, cam_transform, attach_to=self.vehicle)
        self.actor_list.append(self.sensor)
        self.sensor.listen(lambda data: self.process_img(data))

        # Give initial push
        self.vehicle.apply_control(carla.VehicleControl(throttle=0.4, brake=0.0))
        time.sleep(0.4)
        self.vehicle.apply_control(carla.VehicleControl(throttle=0.0, brake=0.0))

        # Random small yaw so agent can't just memorize "straight"
        angle = random.randrange(-10, 10)
        trans = self.vehicle.get_transform()
        trans.rotation.yaw += angle
        self.vehicle.set_transform(trans)

        # Collision sensor
        col_bp = self.blueprint_library.find("sensor.other.collision")
        col_sensor = self.world.spawn_actor(col_bp, cam_transform, attach_to=self.vehicle)
        self.actor_list.append(col_sensor)
        col_sensor.listen(lambda e: self.collision_hist.append(e))

        # Lane invasion sensor
        lane_bp = self.blueprint_library.find("sensor.other.lane_invasion")
        lane_sensor = self.world.spawn_actor(lane_bp, cam_transform, attach_to=self.vehicle)
        self.actor_list.append(lane_sensor)
        lane_sensor.listen(lambda e: self.lane_invade_hist.append(e))

        # Wait for first camera frame
        self.front_camera = None
        while self.front_camera is None:
            time.sleep(0.01)

        # Episode state
        self.step_counter = 0
        self.prev_location = self.vehicle.get_location()
        self.episode_start = time.time()

        # Initial CNN observation
        cropped = self.front_camera[self.height_from:, self.width_from:self.width_to]
        self.image_for_CNN = self.apply_cnn(cropped)

        return self.image_for_CNN

    # ---------------------------------------------------------
    # SENSORS
    # ---------------------------------------------------------
    def process_img(self, image):
        image.convert(carla.ColorConverter.CityScapesPalette)
        i = np.array(image.raw_data).reshape(
            (self.im_height, self.im_width, 4)
        )[:, :, :3]
        self.front_camera = i

    def collision_data(self, event):
        self.collision_hist.append(event)

    def lane_data(self, event):
        self.lane_invade_hist.append(event)