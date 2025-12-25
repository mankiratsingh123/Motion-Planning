"""
    This module defines a custom OpenAI Gym environment for autonomous driving
    using the CARLA simulator. It includes a CNN for processing camera images
    and a detailed step function that handles vehicle control, state updates,
    reward calculation, and termination conditions.
    
    Important Note: 
        1) Ensure CARLA simulator( CARLA_0_9_15 ) is running and accessible.
        2) Update the CNN model path in the _load_cnn method as needed.
        3) There are still some bugs which we need to fix like distance from lead car ( it may show 0 in test)
        4) Agent Right now drives slow if you are using my pretained model of 2653k steps.
        5) Agent still get confused in intersections and may sometimes over take the lead car
        6) Brakes are still not used optimally by agent so it may hit lead car sometimes.
        7) Future update-> Use Gymnasium instead of Gym and add more traffic and navigation tasks.
        
        -> You can use Environment_6_Train.py to further train the model and analyze.
        -> You can use Environment_6_Test.py to test the model and see performance.
        -> Make sure to have the required packages installed and CARLA server running.
"""
# =========================
# IMPORTS
# =========================
import random
import time
import numpy as np
import math
import cv2
import gym
from gym import spaces
import carla
from tensorflow.keras.models import load_model


# =========================
# GLOBAL CONFIG
# =========================
SECONDS_PER_EPISODE = 25
HEIGHT = 240
WIDTH = 320
HEIGHT_REQUIRED_PORTION = 0.5
WIDTH_REQUIRED_PORTION = 0.9
SHOW_PREVIEW = True
SEED = 123


# =========================
# MAIN ENV CLASS
# =========================
class CarEnv(gym.Env):
    
    SHOW_CAM = SHOW_PREVIEW
    im_width = WIDTH       
    im_height = HEIGHT     
    CAMERA_POS_Z = 1.3
    CAMERA_POS_X = 1.4

    def __init__(self):
        super(CarEnv, self).__init__()

        self._setup_spaces()
        self._connect_carla()
        self._load_cnn()

        if SHOW_PREVIEW:
            self.spectator = self.world.get_spectator()

        self.front_camera = None
        self.actor_list = []


    # =========================
    # SPACE SETUP
    # =========================
    def _setup_spaces(self):
        self.im_width = WIDTH    # ADD
        self.im_height = HEIGHT  # ADD
        self.action_space = spaces.Box(
            low=np.array([-1.0, -1.0, 0.0]),
            high=np.array([1.0, 1.0, 1.0]),
            dtype=np.float32
        )

        self.height_from = int(HEIGHT * (1 - HEIGHT_REQUIRED_PORTION))
        self.width_from = int((WIDTH - WIDTH * WIDTH_REQUIRED_PORTION) / 2)
        self.width_to = self.width_from + int(WIDTH_REQUIRED_PORTION * WIDTH)

        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(7, 18, 8), dtype=np.float32
        )


    # =========================
    # CARLA CONNECTION
    # =========================
    def _connect_carla(self):
        self.client = carla.Client("localhost", 2000)
        self.client.set_timeout(60.0)
        self.world = self.client.get_world()

        self.settings = self.world.get_settings()
        self.settings.synchronous_mode = True
        self.settings.fixed_delta_seconds = 0.05
        self.settings.no_rendering_mode = not SHOW_PREVIEW
        self.world.apply_settings(self.settings)

        self.blueprint_library = self.world.get_blueprint_library()
        self.model_3 = self.blueprint_library.filter("model3")[0]


    # =========================
    # LOAD CNN
    # =========================
    def _load_cnn(self):
        self.cnn_model = load_model(
            r'D:\batch-15-motion-planning-algorithms\notebooks\Mankirat\model_saved_from_CNN.h5', # Change As Needed
            compile=True
        )


    # =========================
    # CLEANUP
    # =========================
    def cleanup(self):
        try:
            if hasattr(self, "sensor") and self.sensor and self.sensor.is_alive:
                self.sensor.stop(); self.sensor.destroy()
            if hasattr(self, "col_sensor") and self.col_sensor and self.col_sensor.is_alive:
                self.col_sensor.stop(); self.col_sensor.destroy()
            if hasattr(self, "lane_sensor") and self.lane_sensor and self.lane_sensor.is_alive:
                self.lane_sensor.stop(); self.lane_sensor.destroy()
        except:
            pass

        for actor in list(self.actor_list):
            try:
                if actor and actor.is_alive:
                    actor.destroy()
            except:
                pass

        self.actor_list = []
        cv2.destroyAllWindows()


    # =========================
    # CNN INFERENCE
    # =========================
    def apply_cnn(self, im):
        img = np.float32(im) / 255.0
        img = np.expand_dims(img, axis=0)
        out = self.cnn_model([img, 0], training=False)
        out = np.squeeze(out)

        if not np.isfinite(out).all():
            out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

        return out


    # =========================
    # TARGET SPEED LOGIC
    # =========================
    def _get_target_speed(self, dist_to_lead, curve_severity):
        if dist_to_lead < 12.0:
            return 0.0

        if dist_to_lead < 25.0:
            return 12.0

        corner_limit = max(14.0, 32.0 - 0.5 * curve_severity)
        return corner_limit
    # ==========================================================
    # STEP FUNCTION — CLEAN, PROFESSIONAL STRUCTURE
    # ==========================================================
    def step(self, action):

        # --------------------------------------------------
        # 1. SIMULATION TICK
        # --------------------------------------------------
        self.world.tick()
        self.step_counter += 1


        # --------------------------------------------------
        # 2. ACTION DECODING
        # --------------------------------------------------
        steer = float(np.clip(action[0], -1.0, 1.0))

        raw_throttle = float(action[1])
        throttle = (raw_throttle + 1.0) / 2.0
        throttle = float(np.clip(throttle, 0.0, 1.0))

        brake = float(np.clip(action[2], 0.0, 1.0))


        # --------------------------------------------------
        # 3. VEHICLE STATE
        # --------------------------------------------------
        t = self.vehicle.get_transform()
        v = self.vehicle.get_velocity()
        kmh = 3.6 * math.sqrt(v.x**2 + v.y**2 + v.z**2)
        current_loc = t.location


        # --------------------------------------------------
        # 4. LEAD CAR DISTANCE (UNCHANGED LOGIC)
        # --------------------------------------------------
        dist_to_lead = 100.0

        if hasattr(self, 'lead_car') and self.lead_car and self.lead_car.is_alive:
            lead_loc = self.lead_car.get_location()
            wp = self.world.get_map().get_waypoint(current_loc, project_to_road=True)
            road_dir = wp.transform.get_forward_vector()

            rel = lead_loc - current_loc
            dist_to_lead = rel.x * road_dir.x + rel.y * road_dir.y + rel.z * road_dir.z
            dist_to_lead = max(dist_to_lead, 0.0)


        # --------------------------------------------------
        #  5. LANE + HEADING + CURVE
        # --------------------------------------------------
        waypoint = self.world.get_map().get_waypoint(current_loc, project_to_road=True)
        lane_offset = current_loc.distance(waypoint.transform.location)

        car_yaw = t.rotation.yaw
        wp_yaw = waypoint.transform.rotation.yaw
        heading_error = (car_yaw - wp_yaw + 180) % 360 - 180

        future_wps = waypoint.next(3.0)
        curve_severity = 0.0
        if future_wps:
            future_yaw = future_wps[0].transform.rotation.yaw
            curve_severity = abs((car_yaw - future_yaw + 180) % 360 - 180)


        # --------------------------------------------------
        #  6. TERMINATION CHECKS
        # --------------------------------------------------
        reward = 0.0
        done = False
        termination_reason = None

        # A. Fatal Errors
        if len(self.collision_hist) > 0:
            reward = -10.0; done = True; termination_reason = "collision"
        elif lane_offset > 2.0:
            reward = -10.0; done = True; termination_reason = "off_road"
        if done:
            self.cleanup()
            return self.image_for_CNN, reward, done, {"termination_reason": termination_reason}
        
        # Lane invasion: soft penalty, no termination
        if len(self.lane_invade_hist) > 0:
            reward -= 5.0
            self.lane_invade_hist = []

        # --------------------------------------------------
        # 7. FORWARD PROGRESS REWARD
        # --------------------------------------------------
        if hasattr(self, 'prev_location'):
            step_distance = current_loc.distance(self.prev_location)
            reward += step_distance * 10.0

            if kmh < 5.0 and dist_to_lead > 15.0:
                reward -= 8.0

            if kmh > 15.0 and dist_to_lead > 20.0:
                reward += 1.5

        self.prev_location = current_loc


        # --------------------------------------------------
        # 8. LANE KEEPING
        # --------------------------------------------------
        r_lane = max(0.0, 2.0 - lane_offset)
        reward += r_lane * 0.3


        # --------------------------------------------------
        # 9. ALIGNMENT
        # --------------------------------------------------
        r_align = max(0.0, 1.0 - (abs(heading_error) / 30.0))
        reward += r_align * 0.3


        # --------------------------------------------------
        # 10. SPEED MATCHING
        # --------------------------------------------------
        target_speed = self._get_target_speed(dist_to_lead, curve_severity)

        if target_speed > 5.0:
            speed_error = abs(kmh - target_speed) / target_speed
            r_speed = max(0.0, 1.0 - speed_error)
            reward += r_speed * 1.0
        else:
            if kmh < 2.0:
                reward += 2.0
            elif kmh < 8.0:
                reward += 0.0
            else:
                reward -= (kmh / 10.0)


        # --------------------------------------------------
        # 11. SMOOTHNESS (ANTI-TWITCH)
        # --------------------------------------------------
        if self.prev_steer is not None:
            jerk = abs(steer - self.prev_steer)
            if jerk > 0.2:
                reward -= jerk * 2.0

        self.prev_steer = steer


        # --------------------------------------------------
        # 12. DRIFT PENALTY
        # --------------------------------------------------
        lat_vel = abs(
            v.y * math.cos(math.radians(car_yaw)) -
            v.x * math.sin(math.radians(car_yaw))
        )

        if lat_vel > 0.5:
            reward -= 0.02 * lat_vel


        # --------------------------------------------------
        # 13. APPLY CONTROL
        # --------------------------------------------------
        self.vehicle.apply_control(
            carla.VehicleControl(throttle=throttle, steer=steer, brake=brake)
        )


        # --------------------------------------------------
        # 14. SPECTATOR CAMERA
        # --------------------------------------------------
        if self.SHOW_CAM:
            self.spectator.set_transform(
                carla.Transform(
                    current_loc + carla.Location(z=20),
                    carla.Rotation(yaw=-180, pitch=-90)
                )
            )


        # --------------------------------------------------
        # 15. TIMEOUT
        # --------------------------------------------------
        if self.episode_start + SECONDS_PER_EPISODE < time.time():
            done = True
            termination_reason = "timeout"
            self.cleanup()


        # --------------------------------------------------
        # 16. IMAGE PIPELINE
        # --------------------------------------------------
        if self.front_camera is not None:
            cropped = self.front_camera[self.height_from:, self.width_from:self.width_to]
            self.image_for_CNN = self.apply_cnn(cropped)

            if self.SHOW_CAM:
                cv2.imshow('Camera', self.front_camera)
                cv2.waitKey(1)


        # --------------------------------------------------
        # 17. DEBUG PRINT
        # --------------------------------------------------
        if self.step_counter % 50 == 0:
            r_forward = step_distance * 10.0 if hasattr(self, 'prev_location') else 0
            r_lazy = -8.0 if (kmh < 5.0 and dist_to_lead > 15.0) else 0
            r_speed_val = r_speed * 1.0 if target_speed > 5.0 else (2.0 if kmh < 2.0 else 0)

            print(
                f"[{self.step_counter:4d}] "
                f"D:{dist_to_lead:5.1f}m L:{lane_offset:.2f}m | "
                f"V:{kmh:5.1f}/{target_speed:5.1f} "
                f"H:{heading_error:+5.1f}° C:{curve_severity:4.1f}° | "
                f"S:{steer:+.2f} T:{throttle:.2f} B:{brake:.2f} | "
                f"Reward:{reward:+6.2f} "
                f"(F:{r_forward:+4.1f} Sp:{r_speed_val:+4.1f} "
                f"La:{r_lane*0.3:+4.1f} Lz:{r_lazy:+4.1f})"
            )


        # --------------------------------------------------
        # 18. EPISODE TRACKING
        # --------------------------------------------------
        if not hasattr(self, 'episode_rewards'):
            self.episode_rewards = []
            self.episode_speeds = []
            self.episode_distances = []

        self.episode_rewards.append(reward)
        self.episode_speeds.append(kmh)
        self.episode_distances.append(dist_to_lead)


        # --------------------------------------------------
        # 19. EPISODE SUMMARY
        # --------------------------------------------------
        if done:
            avg_reward = np.mean(self.episode_rewards) if self.episode_rewards else 0
            avg_speed = np.mean(self.episode_speeds) if self.episode_speeds else 0
            min_dist = np.min(self.episode_distances) if self.episode_distances else 100

            print(f"\n{'='*80}")
            print(f"EPISODE END | Steps: {self.step_counter} | Reason: {termination_reason}")
            print(f"   Avg Reward: {avg_reward:+.2f}/step | Total: {sum(self.episode_rewards):+.1f}")
            print(f"   Avg Speed: {avg_speed:.1f} km/h | Min Dist: {min_dist:.1f}m")
            print(
                f"   Result: "
                f"{'SUCCESS (timeout)' if termination_reason == 'timeout' else 'FAIL (' + str(termination_reason) + ')'}"
            )
            print(f"{'='*80}\n")


        # --------------------------------------------------
        # 20. RETURN
        # --------------------------------------------------
        return self.image_for_CNN, reward, done, {
            "kmh": kmh,
            "dist": dist_to_lead,
            "target": target_speed
        }
# ==================================================
    # RESET FUNCTION 
    # ==================================================
    def reset(self, seed=SEED):
        self.cleanup()
        
        # Reset Histories
        self.collision_hist = []
        self.lane_invade_hist = []
        self.actor_list = []
        self.step_counter = 0
        self.prev_steer = None
        self.prev_location = None
        
        # Reset Episode Tracking
        self.episode_rewards = []
        self.episode_speeds = []
        self.episode_distances = []

        # ----------------------------------------------
        # 1. SPAWN VEHICLES (Robust Waypoint Logic)
        # ----------------------------------------------
        while True:
            spawn_points = self.world.get_map().get_spawn_points()
            spawn_point = random.choice(spawn_points)
            
            # Find a valid point 15m ahead on the road
            ego_wp = self.world.get_map().get_waypoint(spawn_point.location)
            future_wps = ego_wp.next(15.0)
            
            if len(future_wps) == 0: 
                continue # End of road, retry

            lead_transform = future_wps[0].transform
            lead_transform.location.z += 0.5

            # Spawn Ego
            self.vehicle = self.world.try_spawn_actor(self.model_3, spawn_point)
            if not self.vehicle: 
                continue

            # Spawn Lead
            self.lead_car = self.world.try_spawn_actor(self.model_3, lead_transform)
            if not self.lead_car:
                self.vehicle.destroy()
                continue
            
            # Success
            self.actor_list.append(self.vehicle)
            self.actor_list.append(self.lead_car)
            
            # Setup Traffic Manager for Lead Car
            self.lead_car.set_autopilot(True)
            tm = self.client.get_trafficmanager()
            tm.set_desired_speed(self.lead_car, 12.0)
            tm.ignore_lights_percentage(self.lead_car, 100.0)
            break

        # ----------------------------------------------
        # 2. SETUP SENSORS
        # ----------------------------------------------
        # Camera
        cam_bp = self.blueprint_library.find('sensor.camera.semantic_segmentation')
        cam_bp.set_attribute("image_size_x", str(WIDTH))
        cam_bp.set_attribute("image_size_y", str(HEIGHT))
        cam_bp.set_attribute("fov", "90")
        self.sensor = self.world.spawn_actor(cam_bp, carla.Transform(carla.Location(x=1.4, z=1.3)), attach_to=self.vehicle)
        self.actor_list.append(self.sensor)
        self.sensor.listen(lambda data: self.process_img(data))

        # Collision
        col_bp = self.blueprint_library.find("sensor.other.collision")
        self.col_sensor = self.world.spawn_actor(col_bp, carla.Transform(), attach_to=self.vehicle)
        self.actor_list.append(self.col_sensor)
        self.col_sensor.listen(lambda e: self.collision_hist.append(e))

        # Lane Invasion
        lane_bp = self.blueprint_library.find("sensor.other.lane_invasion")
        self.lane_sensor = self.world.spawn_actor(lane_bp, carla.Transform(), attach_to=self.vehicle)
        self.actor_list.append(self.lane_sensor)
        self.lane_sensor.listen(lambda e: self.lane_invade_hist.append(e))

        # ----------------------------------------------
        # 3. KICKSTART PHYSICS
        # ----------------------------------------------
        self.vehicle.apply_control(carla.VehicleControl(throttle=1.0, brake=0.0))
        for _ in range(10): 
            self.world.tick()
        self.vehicle.apply_control(carla.VehicleControl(throttle=0.0, brake=0.0))

        # ----------------------------------------------
        # 4. WAIT FOR CAMERA
        # ----------------------------------------------
        self.front_camera = None
        while self.front_camera is None:
            self.world.tick()
            time.sleep(0.001)

        # ----------------------------------------------
        # 5. INITIALIZE STATE
        # ----------------------------------------------
        self.episode_start = time.time()
        self.prev_location = self.vehicle.get_location()
        
        cropped = self.front_camera[self.height_from:, self.width_from:self.width_to]
        self.image_for_CNN = self.apply_cnn(cropped)
        
        return self.image_for_CNN

    # =========================
    # SENSOR CALLBACKS
    # =========================
    def process_img(self, image):
        image.convert(carla.ColorConverter.CityScapesPalette)
        i = np.array(image.raw_data).reshape((self.im_height, self.im_width, 4))[:, :, :3]
        self.front_camera = i