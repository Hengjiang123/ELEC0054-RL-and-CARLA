import gymnasium as gym
import highway_env
from stable_baselines3 import DQN
import pprint
import torch as th
from torchviz import make_dot
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import EvalCallback

def train():
    # Create the environment
    env = gym.make("highway-fast-v0", render_mode='rgb_array',)  # env mode: 'highway-v0' or 'highway-fast-v0'  # render mode : 'human' or 'rgb_array'
    env.unwrapped.configure({
    # # action space and control
    # 'action': {'type': 'DiscreteMetaAction'},
    # 'controlled_vehicles': 1,
    # 'manual_control': False,  # use keyboard to control the agent
    # 'policy_frequency': 1,   # 1 action per frame

    # rewards settings
    'collision_reward': -1,
    'lane_change_reward': 0, 
    'right_lane_reward': 0.1,
    'high_speed_reward': 0.4,
    'reward_speed_range': [20, 30],
    'normalize_reward': True,

    # # rendering settings
    # 'render_agent': True,
    # 'screen_height': 150,
    # 'screen_width': 600,
    # 'scaling': 5.5,
    # 'show_trajectories': False,
    # 'offscreen_rendering': False,
    # 'real_time_rendering': False,

    # # env settings
    'lanes_count': 4,
    'vehicles_count': 50, # number of vehicles in the environment
    # 'vehicles_density': 1, 
    # 'ego_spacing': 2,     # initial spacing between the ego and the nearest vehicle in the same lane
    # 'initial_lane_id': None,
    # 'centering_position': [0.3, 0.5],
    
    # # simulation settings
    # 'simulation_frequency': 5,  # simulat flames in 1 second
    'duration': 200,             # every episode lasts 500 simulation frames
    "observation": {
        "type": "Kinematics",
        "vehicles_count": 8,  # number of vehicles to observe, including the ego vehicle
        "features": ["presence", "x", "y", "vx", "vy", "heading","cos_h", "sin_h"],
        "features_range": {
            "x": [-100, 100],
            "y": [-100, 100],
            "vx": [-20, 20],
            "vy": [-20, 20]
        },
        "absolute": False,
        "order": "sorted"
    },
    # 'offroad_terminal': False,
    # 'other_vehicles_type': 'highway_env.vehicle.behavior.IDMVehicle',
    })
    pprint.pprint(env.unwrapped.config)
    env.reset()

    # Wrap in Monitor first!
    env = Monitor(env)
    # Wrap the environment in a DummyVecEnv for compatibility with Stable Baselines3
    env = DummyVecEnv([lambda: env])

    model = DQN('MlpPolicy', env,
                policy_kwargs=dict(net_arch=[256, 256]),  # neural network architecture：2 hidden layers with 256 units each
                learning_rate=5e-4,
                buffer_size=100000, # was 15000 
                learning_starts=200, # start learning after 200 steps
                batch_size=32,
                gamma=0.95, # was 0.8
                train_freq=1, # train every step
                gradient_steps=1,
                target_update_interval=500,  # was 50, update target network every 50 steps
                verbose=1,
                tensorboard_log="highway_log_dqn/")
    
    # # visualize the network architecture
    # print("Model architecture:\n", model.q_net.q_net)
    # print(f"Input observation shape: {model.observation_space.shape}")
    # print(f"Output (num actions): {model.action_space.n}")

    #     ## Dummy forward
    # dummy_obs = th.as_tensor(model.observation_space.sample()).float().unsqueeze(0).to(model.device)
    # dummy_obs.requires_grad = True
    # q_values = model.q_net(dummy_obs)

    # print(f"Dummy input shape: {dummy_obs.shape}")
    # print(f"Output Q-values shape: {q_values.shape}")

    #     ## visualize the model architecture using torchviz
    # dot = make_dot(q_values, params=dict(model.q_net.named_parameters()))
    # dot.format = "png"
    # dot.render("image/dqn_model_architecture")
    # print("the net arch has been saved as: dqn_model_architecture.png")
    
    # evaluate and save the best model
    eval_callback = EvalCallback(
        eval_env=env,  
        best_model_save_path="highway_model_dqn/sb3_model_3",
        log_path="highway_log_dqn/",
        eval_freq=1000,  # evaluate every 1000 steps
        deterministic=True,
        render=False,
        n_eval_episodes=5,
    )

    # Train and save the model
    model.learn(int(5e4), callback=eval_callback) # 2e4 = 20000 steps in total
    # model.save("highway_model_dqn/sb3_model_3") # save the model after training



def test():
    # Load and test saved model
    env_test = gym.make("highway-v0", render_mode='human',)
    env_test.unwrapped.configure({
    # action space and control
    'action': {'type': 'DiscreteMetaAction'},
    'controlled_vehicles': 1,
    'manual_control': False,  # use keyboard to control the agent
    'policy_frequency': 1,   # 1 action per frame

    # # rewards settings
    # 'collision_reward': -1,
    # 'lane_change_reward': 0,
    # 'right_lane_reward': 0.1,
    # 'high_speed_reward': 0.4,
    # 'reward_speed_range': [20, 30],
    # 'normalize_reward': True,

    # rendering settings
    'render_agent': True,
    'screen_height': 150,
    'screen_width': 600,
    'scaling': 5.5,
    'show_trajectories': False,
    'offscreen_rendering': False,
    'real_time_rendering': False,

    # env settings
    'lanes_count': 4,
    'vehicles_count': 50, # number of vehicles in the environment
    'vehicles_density': 1, # should be locked
    'ego_spacing': 2,     # initial spacing between the ego and the nearest vehicle in the same lane
    'initial_lane_id': None,
    'centering_position': [0.3, 0.5],
    
    # simulation settings
    'simulation_frequency': 15,  # simulat flames in 1 second
    'duration': 500,             # every episode lasts 500 simulation frames
    "observation": {
        "type": "Kinematics",
        # "vehicles_count": 8,  # number of vehicles to observe, including the ego vehicle
        # "features": ["presence", "x", "y", "vx", "vy", "heading","cos_h", "sin_h"],
        # "features_range": {
        #     "x": [-100, 100],
        #     "y": [-100, 100],
        #     "vx": [-20, 20],
        #     "vy": [-20, 20]
        # },
        # "absolute": False,
        # "order": "sorted"
    },
    'offroad_terminal': False,
    'other_vehicles_type': 'highway_env.vehicle.behavior.IDMVehicle',
    })
    pprint.pprint(env_test.unwrapped.config)
    env_test.reset()
    
    model_test = DQN.load("highway_model_dqn/sb3_model_2.zip", env=env_test)  
    while True:
      done = truncated = False
      obs, info = env_test.reset()
      while not (done or truncated):
        action, _states = model_test.predict(obs, deterministic=True)
        obs, reward, done, truncated, info = env_test.step(action)
        # print("Observation:", obs)


# train()
test()
