import cv2
import os

from isaacgym import gymapi
from legged_gym.envs import *
from legged_gym.utils import  get_args, export_policy_as_jit, task_registry, Logger
from isaacgym import gymtorch, gymapi, gymutil

import numpy as np
import torch
from legged_gym import LEGGED_GYM_ROOT_DIR

from PIL import Image as im

import cv2
from collections import deque
import statistics
import faulthandler
from copy import deepcopy
import matplotlib.pyplot as plt
from time import time, sleep
from legged_gym.utils import webviewer

import pygame

# 初始化手柄
pygame.init()
pygame.joystick.init()

# 读取手柄设备
if pygame.joystick.get_count() > 0:
    joystick = pygame.joystick.Joystick(0)
    joystick.init()
    print(f"Using joystick: {joystick.get_name()}")
else:
    joystick = None
    print("No joystick detected!")

# 设置手柄死区，避免小抖动
JOYSTICK_DEADZONE = 0.1

def get_joystick_commands():
    """ 读取手柄输入并返回 (x, y, yaw) 速度 """
    pygame.event.pump()  # 更新手柄状态

    if joystick is None:
        return 0, 0, 0  # 无手柄则返回0
    # num_axes = joystick.get_numaxes()
    # num_buttons = joystick.get_numbuttons()

    # print("\nJoystick Axes:")
    # for i in range(num_axes):
    #     print(f"  Axis {i}: {joystick.get_axis(i):.3f}")

    # print("\nJoystick Buttons:")
    # for i in range(num_buttons):
    #     print(f"  Button {i}: {joystick.get_button(i)}")

    # 读取左摇杆 (X, Y) 作为机器人的 x, y 速度
    axis_x = -joystick.get_axis(1)  # 左摇杆 X
    axis_y = -joystick.get_axis(0)  # 左摇杆 Y（Y 轴通常是反的）

    # 读取右摇杆 X 作为机器人的 yaw 速度
    axis_yaw = -joystick.get_axis(3)  # 右摇杆 X 控制转向

    # 处理死区
    if abs(axis_x) < JOYSTICK_DEADZONE:
        axis_x = 0
    if abs(axis_y) < JOYSTICK_DEADZONE:
        axis_y = 0
    if abs(axis_yaw) < JOYSTICK_DEADZONE:
        axis_yaw = 0

    # 映射速度（根据实际需要调整）
    max_speed = 1.0  # 机器人最大速度
    max_yaw_speed = 3  # 机器人最大转向速度

    return axis_x * max_speed, axis_y * max_speed, axis_yaw * max_yaw_speed


def delete_files_in_directory(directory_path):
   try:
     files = os.listdir(directory_path)
     for file in files:
       file_path = os.path.join(directory_path, file)
       if os.path.isfile(file_path):
         os.remove(file_path)
     print("All files deleted successfully.")
   except OSError:
     print("Error occurred while deleting files.")
     

def play(args):
    
    log_pth = "/home/rl-4090/workspace/RL/extreme-parkour/legged_gym/logs/go1_test/go1_new_test_terminal"

    env_cfg, train_cfg = task_registry.get_cfgs(name=args.task)
    # override some parameters for testing
    env_cfg.env.num_envs = min(env_cfg.env.num_envs, 1)
    env_cfg.terrain.num_rows = 5
    env_cfg.terrain.num_cols = 5
    
    if args.nodelay:
        env_cfg.domain_rand.action_delay_view = 0
    env_cfg.terrain.curriculum = False
    env_cfg.noise.add_noise = False
    
    #env_cfg.terrain.mesh_type = 'plane'
    env_cfg.domain_rand.push_robots = False
    # env_cfg.domain_rand.randomize_friction = False
    env_cfg.domain_rand.randomize_base_com = False
    env_cfg.domain_rand.randomize_base_mass = False
    env_cfg.domain_rand.randomize_motor = False
    env_cfg.domain_rand.randomize_lag_timesteps = False
    env_cfg.noise.add_noise = False
    env_cfg.domain_rand.randomize_friction = False
    env_cfg.domain_rand.randomize_restitution = False
    env_cfg.control.use_filter = True
    env_cfg.domain_rand.disturbance = False
    env_cfg.domain_rand.randomize_kpkd = False
    
    
    # prepare environment
    env: LeggedRobot

    env, _ = task_registry.make_env(name=args.task, args=args, env_cfg=env_cfg)
    obs = env.get_observations()
    
    
    
    # load policy partial_checkpoint_load
    train_cfg.runner.resume = True
    ppo_runner, train_cfg, log_pth = task_registry.make_alg_runner(log_root = log_pth, env=env, name=args.task, args=args, train_cfg=train_cfg, return_log_dir=True)
    
    policy = ppo_runner.get_inference_policy(device=env.device)
    estimator = ppo_runner.get_estimator_inference_policy(device=env.device)
    
    if env.cfg.depth.use_camera:
        depth_encoder = ppo_runner.get_depth_encoder_inference_policy(device=env.device)
        
    actions = torch.zeros(env.num_envs, 12, device=env.device, requires_grad=False)
    infos = {}
    infos["depth"] = env.depth_buffer.clone().to(ppo_runner.device)[:, -1] if ppo_runner.if_depth else None


    # # # set rgba camera sensor for debug and doudle check
    # camera_local_transform = gymapi.Transform()
    # camera_local_transform.p = gymapi.Vec3(-0.5, -1, 0.1)
    # camera_local_transform.r = gymapi.Quat.from_axis_angle(gymapi.Vec3(0,0,1), np.deg2rad(90))
    # camera_props = gymapi.CameraProperties()
    # camera_props.width = 512
    # camera_props.height = 512

    # cam_handle = env.gym.create_camera_sensor(env.envs[0], camera_props)
    # body_handle = env.gym.get_actor_rigid_body_handle(env.envs[0], env.actor_handles[0], 0)
    # env.gym.attach_camera_to_body(cam_handle, env.envs[0], body_handle, camera_local_transform, gymapi.FOLLOW_TRANSFORM)
    
    # img_idx = 0
    # video_duration = 20
    # num_frames = int(video_duration / env.dt)
    # print(f'gathering {num_frames} frames')
    # video = None

    config = env.cfg.depth
    camera_props = gymapi.CameraProperties()
    camera_props.width = env.cfg.depth.original[0]
    camera_props.height = env.cfg.depth.original[1]
    camera_props.enable_tensors = True
    camera_horizontal_fov = env.cfg.depth.horizontal_fov
    camera_props.horizontal_fov = camera_horizontal_fov
    
    camera_handle = env.gym.create_camera_sensor(env.envs[0], camera_props)

    local_transform = gymapi.Transform()

    camera_position = np.copy(config.position)
    camera_angle = np.random.uniform(config.angle[0],config.angle[1])

    local_transform.p = gymapi.Vec3(*camera_position)
    local_transform.r = gymapi.Quat.from_euler_zyx(0, np.radians(camera_angle), 0)
    root_handle = env.gym.get_actor_root_rigid_body_handle(env.envs[0],  env.actor_handles[0])
    env.gym.attach_camera_to_body(camera_handle, env.envs[0], root_handle, local_transform, gymapi.FOLLOW_TRANSFORM)

    while True:

        if env.cfg.depth.use_camera:
            if infos["depth"] is not None:
                obs_student = obs[:, :env.cfg.env.n_proprio].clone()
                obs_student[:, 6:8] = 0
                depth_latent_and_yaw = depth_encoder(infos["depth"], obs_student)
                depth_latent = depth_latent_and_yaw[:, :-2]
                yaw = depth_latent_and_yaw[:, -2:]
            obs[:, 6:8] = 1.5*yaw
                    
        else:
            depth_latent = None

        x_cmd, y_cmd, yaw_cmd = get_joystick_commands()
        env.commands[:, 0] = x_cmd  # x 方向速度
        env.commands[:, 1] = y_cmd  # y 方向速度
        env.commands[:, 2] = 0  # yaw 旋转速度
        env.commands[:,3] = yaw_cmd
            
        if hasattr(ppo_runner.alg, "depth_actor"):
            actions = ppo_runner.alg.depth_actor(obs.detach(), hist_encoding=True, scandots_latent=depth_latent)
        else:
            actions = policy(obs.detach(), hist_encoding=True, scandots_latent=depth_latent)
            
        
        obs, _, rews, dones, infos = env.step(actions.detach())

        env.gym.step_graphics(env.sim) # required to render in headless mode  
        
        
        env.gym.render_all_camera_sensors(env.sim)
        env.gym.start_access_image_tensors(env.sim)
        
        
        depth_image_ = env.gym.get_camera_image_gpu_tensor(env.sim, 
                                                    env.envs[0], 
                                                    env.actor_handles[0],
                                                    gymapi.IMAGE_DEPTH)
        depth_image = gymtorch.wrap_tensor(depth_image_)
        depth_image = env.process_depth_image(depth_image, 0)
        
        
        env.gym.end_access_image_tensors(env.sim)

        
        window_name = "Depth Image"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.imshow("Depth Image", depth_image.cpu().numpy() + 0.5)
        cv2.waitKey(1)      


        # env.gym.render_all_camera_sensors(env.sim)
        # if RECORD_FRAMES:
        #     img = env.gym.get_camera_image(env.sim, env.envs[0], cam_handle, gymapi.IMAGE_COLOR).reshape((512,512,4))[:,:,:3]
        #     if video is None:
        #         video = cv2.VideoWriter('record.mp4', cv2.VideoWriter_fourcc(*'MP4V'), int(1 / env.dt), (img.shape[1],img.shape[0]))
        #     video.write(img)
        #     img_idx += 1 
    print("action rate:",action_rate/num_frames)
    print("z vel:",z_vel/num_frames)
    print("xy_vel:",xy_vel/num_frames)
    print("feet air reward",feet_air_time/num_frames)

    # video.release()

    #test model profile
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as prof:
         for i in range(1000):
            with torch.no_grad():
              actions = policy.act_teacher(obs.half())
    print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=10))

if __name__ == '__main__':  
    RECORD_FRAMES = False
    args = get_args()
    args.task = 'go1_np3o'
    play(args)







