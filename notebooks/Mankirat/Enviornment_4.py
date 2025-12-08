import random
import time
import numpy as np
import math
import cv2
import gym
from gym import spaces
import carla
from tensorflow.keras.models import load_model

SECONDS_PER_EPISODE = 15
N_CHANNELS = 3
HEIGHT = 240
WIDTH = 320
SPIN = 10  # angle of random spin
HEIGHT_REQUIRED_PORTION = 0.5  # bottom share, e.g. 0.1 is take lowest 10% of rows
WIDTH_REQUIRED_PORTION = 0.9
SHOW_PREVIEW = True
SEED = 123


class CarEnv(gym.Env):
    SHOW_CAM = SHOW_PREVIEW
    STEER_AMT = 1.0
    im_width = WIDTH
    im_height = HEIGHT
    front_camera = None
    CAMERA_POS_Z = 1.3
    CAMERA_POS_X = 1.4
    PREFERRED_SPEED = 30  # what it says
    SPEED_THRESHOLD = 2  # defines when we get close to desired speed so we drop the

    def __init__(self):
        super(CarEnv, self).__init__()
        # Define action and observation space
        # They must be gym.spaces objects
        # Example when using continous actions:
        # self.action_space = spaces.Box(low=-1, high=1,shape=(2,),dtype=np.uint8)
        # now we use descrete actions
        self.action_space = spaces.MultiDiscrete([9, 3])  # discrete variable with 9 possible actions for steering with middle being straight
        # REMOVED Second discrete variable with 4 possible actions for throttle/braking - removed

        self.height_from = int(HEIGHT * (1 - HEIGHT_REQUIRED_PORTION))
        self.width_from = int((WIDTH - WIDTH * WIDTH_REQUIRED_PORTION) / 2)
        self.width_to = self.width_from + int(WIDTH_REQUIRED_PORTION * WIDTH)
        self.new_height = HEIGHT - self.height_from
        self.new_width = self.width_to - self.width_from
        self.image_for_CNN = None
        # Example for using image as input normalised to 0..1 (channel-first; channel-last also works):
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(7, 18, 8), dtype=np.float32)
        self.client = carla.Client("localhost", 2000)
        self.client.set_timeout(4.0)
        self.world = self.client.get_world()
        # self.client.load_world('Town04')
        self.settings = self.world.get_settings()
        self.settings.no_rendering_mode = not self.SHOW_CAM
        self.world.apply_settings(self.settings)
        self.blueprint_library = self.world.get_blueprint_library()
        self.model_3 = self.blueprint_library.filter("model3")[0]
        self.cnn_model = load_model('D:\Data Science\project\SelfDrive\RL_Full_Tutorial\model_saved_from_CNN.h5', compile=True)
        self.cnn_model.compile()
        if self.SHOW_CAM:
            self.spectator = self.world.get_spectator()
    def cleanup(self):
        for sensor in self.world.get_actors().filter('*sensor*'):
            sensor.destroy()
        for actor in self.world.get_actors().filter('*vehicle*'):
            actor.destroy()
        cv2.destroyAllWindows()
    def maintain_speed(self, s):
        '''
        this is a very simple function to maintan desired speed s
        arg is actual current speed
        '''
        if s >= self.PREFERRED_SPEED:
            return 0
        elif s < self.PREFERRED_SPEED - self.SPEED_THRESHOLD:
            return 0.7  # think of it as % of "full gas"
        else:
            return 0.3  # tweak this if the car is way over or under preferred speed
    def apply_cnn(self, im):
        img = np.float32(im)
        img = img / 255
        img = np.expand_dims(img, axis=0)
        cnn_applied = self.cnn_model([img, 0], training=False)
        cnn_applied = np.squeeze(cnn_applied)
        return cnn_applied  # [0][0]
    def step(self, action):
        trans = self.vehicle.get_transform()  # trans → the car’s current 3D position and rotation.
        if self.SHOW_CAM:
            self.spectator.set_transform(carla.Transform(trans.location + carla.Location(z=20), carla.Rotation(yaw=-180, pitch=-90)))  # you move CARLA’s spectator camera above the car (like a drone view).
        self.step_counter += 1  # how many steps have been taken so far in the episode
        steer = action[0]  # map steering actions
        if steer == 0:
            steer = - 0.9  # hard left
        elif steer == 1:
            steer = -0.25
        elif steer == 2:
            steer = -0.1
        elif steer == 3:
            steer = -0.05
        elif steer == 4:  # straight
            steer = 0.0
        elif steer == 5:
            steer = 0.05
        elif steer == 6:
            steer = 0.1
        elif steer == 7:
            steer = 0.25
        elif steer == 8:  # hard right
            steer = 0.9
        # ----Throttle/Brake mapping-----
        speed_action = action[1]
        if speed_action == 0:
            throttle = 0.0
            brake = 0.0  # coasting, not braking
        elif speed_action == 1:
            throttle = 0.3
            brake = 0.0  # light accel
        elif speed_action == 2:
            throttle = 0.45
            brake = 0.0  # full accel
        current_location = self.vehicle.get_location()
        v = self.vehicle.get_velocity()
        # This converts the car’s 3D velocity vector into km/h.
        kmh = int(3.6 * math.sqrt(v.x**2 + v.y**2 + v.z**2))
        # estimated_throttle = self.maintain_speed(kmh) # returns throttle values depending on whether the car is below or above PREFERRED_SPEED (≈30 km/h).
        # map throttle and apply steer and throttle
        # self.vehicle.apply_control(carla.VehicleControl(throttle=estimated_throttle, steer=steer, brake = 0.0))
        self.vehicle.apply_control(carla.VehicleControl(throttle=throttle, steer=steer, brake=brake))
        # storing camera to return at the end in case the clean-up function destroys it
        cam = self.front_camera
        # showing image
        if self.SHOW_CAM:
            cv2.imshow('Sem Camera', cam)
            cv2.waitKey(1)
        # track steering lock duration to prevent "chasing its tail"
        lock_duration = 0
        if self.steering_lock == False:
            if steer < -0.6 or steer > 0.6:
                self.steering_lock = True
                self.steering_lock_start = time.time()
        else:
            if steer < -0.6 or steer > 0.6:
                lock_duration = time.time() - self.steering_lock_start
        # start defining reward from each step
        # ------------------- REWARD -------------------
        reward = 0.0
        done = False
        termination_reason = None  # track why episode ended

        # ---- SAFETY ----
        if len(self.collision_hist) != 0:
            reward -= 50
            done = True
            termination_reason = "collision"
            self.cleanup()
            info = {
                "kmh": kmh,
                "lane_offset": None,
                "step_distance": 0.0,
                "termination_reason": termination_reason
            }
            return self.image_for_CNN, reward, done, info
        if len(self.lane_invade_hist) != 0:
            reward -= 30
            done = True
            termination_reason = "lane_invasion"
            self.cleanup()
            info = {
                "kmh": kmh,
                "lane_offset": None,
                "step_distance": 0.0,
                "termination_reason": termination_reason
            }
            return self.image_for_CNN, reward, done, info
        # ---- ANTI-IDLE ----
        if kmh < 2:
            reward -= 1.0
        # ---- DISTANCE REWARD ----
        step_distance = self.prev_location.distance(current_location)
        self.prev_location = current_location
        reward += 0.1 * step_distance
        # ---- SPEED SHAPING (Stage-2) ----
        target_speed = 22  # km/h
        speed_diff = abs(kmh - target_speed)
        speed_reward = max(0.0, 6.0 - 0.20 * speed_diff)
        reward += speed_reward
        if kmh > 18:
            reward += 0.2
        # ----------------------------------
        # STAGE-3: OVERSPEED PENALTY
        # ----------------------------------
        if kmh > 30:  # strong penalty for dumb high speeds
            reward -= 2.0
        # ----------------------------------
        # STAGE-3: STEERING SMOOTHING
        # ----------------------------------
        # A: penalty for big steering jumps between steps
        if hasattr(self, "prev_steer"):
            steer_change = abs(steer - self.prev_steer)
            reward -= 0.05 * steer_change  # tune later if needed
        self.prev_steer = steer

        # B: penalty for staying in extreme steering too long (lock_duration computed above)
        if lock_duration > 1.0:
            reward -= 0.1 * lock_duration

        # ---- LANE WAYPOINT (compute once) ----
        waypoint = self.world.get_map().get_waypoint(
            self.vehicle.get_location(), project_to_road=True
        )
        lane_center_loc = waypoint.transform.location

        # ----------------------------------
        # STAGE-4: DIRECTION / HEADING ALIGNMENT
        # ----------------------------------
        # 1. Waypoint yaw vs vehicle yaw
        wp_yaw = waypoint.transform.rotation.yaw
        car_yaw = self.vehicle.get_transform().rotation.yaw
        # normalize to [-180, 180]
        heading_error = (car_yaw - wp_yaw + 180) % 360 - 180

        # A: alignment reward
        reward += max(0.0, 1.5 - 0.03 * abs(heading_error))

        # B: penalize large heading error
        if abs(heading_error) > 25:
            reward -= 1.0
        if abs(heading_error) > 45:
            reward -= 3.0
        if abs(heading_error) > 90:
            reward -= 10.0
        # C: dot product forward alignment
        vehicle_forward = self.vehicle.get_transform().get_forward_vector()
        lane_forward = waypoint.transform.get_forward_vector()
        dot = (vehicle_forward.x * lane_forward.x + vehicle_forward.y * lane_forward.y + vehicle_forward.z * lane_forward.z)
        reward += max(0.0, dot) * 1.0
        # D: sideways drift penalty
        lat_vel = abs(v.y * math.cos(math.radians(car_yaw)) - v.x * math.sin(math.radians(car_yaw)))
        if lat_vel > 0.5:
            reward -= 0.02 * lat_vel
        # ----------------------------------
        # LANE KEEPING (Stage-1)
        # ----------------------------------
        lane_offset = self.vehicle.get_location().distance(lane_center_loc)
        if lane_offset < 0.3:
            reward += 2.0
        elif lane_offset < 0.6:
            reward += 1.0
        elif lane_offset < 1.0:
            reward += 0.5
        elif lane_offset > 1.5:
            reward -= 5.0
        if lane_offset > 3.0:
            reward -= 20
            done = True
            termination_reason = "off_lane"
            self.cleanup()
            
        # check for episode duration
        if self.episode_start + SECONDS_PER_EPISODE < time.time():
            done = True
            if termination_reason is None:
                termination_reason = "timeout"
            self.cleanup()
        # apply CNN on cropped semantic image
        self.image_for_CNN = self.apply_cnn(
            self.front_camera[self.height_from:, self.width_from:self.width_to]
        )
        if self.step_counter % 50 == 0:
            print(f"[STEP {self.step_counter}] Control Inputs:")
            print(f"   → Steer: {steer:+.2f} | Throttle: {throttle:.2f} | Brake: {brake:.2f} | Speed: {kmh} km/h")
            print(f"   ↳ Step Distance: {step_distance:.2f} m | Lane offset: {lane_offset:.2f} m | Reward: {reward:.2f}")
        info = {
            "kmh": kmh,
            "lane_offset": lane_offset,
            "step_distance": step_distance,
            "termination_reason": termination_reason,
            "heading_error": heading_error,
            "sideways_drift": lat_vel,

        }
        return self.image_for_CNN, reward, done, info

    def reset(self, seed=SEED):
        self.collision_hist = []
        self.lane_invade_hist = []
        self.actor_list = []
        self.transform = random.choice(self.world.get_map().get_spawn_points())
        self.vehicle = None
        while self.vehicle is None:
            try:
                # connect
                self.vehicle = self.world.spawn_actor(self.model_3, self.transform)
            except:
                pass
        self.actor_list.append(self.vehicle)
        self.initial_location = self.vehicle.get_location()
        self.sem_cam = self.blueprint_library.find('sensor.camera.semantic_segmentation')
        self.prev_location = self.initial_location
        self.sem_cam.set_attribute("image_size_x", f"{self.im_width}")
        self.sem_cam.set_attribute("image_size_y", f"{self.im_height}")
        self.sem_cam.set_attribute("fov", f"90")
        camera_init_trans = carla.Transform(carla.Location(z=self.CAMERA_POS_Z, x=self.CAMERA_POS_X))
        self.sensor = self.world.spawn_actor(self.sem_cam, camera_init_trans, attach_to=self.vehicle)
        self.actor_list.append(self.sensor)
        self.sensor.listen(lambda data: self.process_img(data))
        # give small initial push to avoid starting from 0 speed
        self.vehicle.apply_control(carla.VehicleControl(throttle=0.3, brake=0.0))
        time.sleep(0.5)
        self.vehicle.apply_control(carla.VehicleControl(throttle=0.0, brake=0.0))

        # now apply random yaw so the RL does not guess to go straight
        angle_adj = random.randrange(-SPIN, SPIN, 1)
        trans = self.vehicle.get_transform()
        trans.rotation.yaw = trans.rotation.yaw + angle_adj
        self.vehicle.set_transform(trans)

        colsensor = self.blueprint_library.find("sensor.other.collision")
        self.colsensor = self.world.spawn_actor(colsensor, camera_init_trans, attach_to=self.vehicle)
        self.actor_list.append(self.colsensor)
        self.colsensor.listen(lambda event: self.collision_data(event))

        lanesensor = self.blueprint_library.find("sensor.other.lane_invasion")
        self.lanesensor = self.world.spawn_actor(lanesensor, camera_init_trans, attach_to=self.vehicle)
        self.actor_list.append(self.lanesensor)
        self.lanesensor.listen(lambda event: self.lane_data(event))

        while self.front_camera is None:
            time.sleep(0.01)

        self.episode_start = time.time()
        self.steering_lock = False
        self.steering_lock_start = None  # this is to count time in steering lock and start penalising for long time in steering lock
        self.step_counter = 0
        self.prev_steer = 0.0  # for Stage-3 steering smoothness
        self.vehicle.apply_control(carla.VehicleControl(throttle=0.0, brake=0.0))
        self.image_for_CNN = self.apply_cnn(self.front_camera[self.height_from:, self.width_from:self.width_to])
        return self.image_for_CNN
    
    def process_img(self, image):
        image.convert(carla.ColorConverter.CityScapesPalette)
        i = np.array(image.raw_data)
        # this is to ignore the 4th Alpha channel - up to 3
        i = i.reshape((self.im_height, self.im_width, 4))[:, :, :3]
        self.front_camera = i

    def collision_data(self, event):
        self.collision_hist.append(event)

    def lane_data(self, event):
        self.lane_invade_hist.append(event)