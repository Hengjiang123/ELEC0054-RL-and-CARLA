import gymnasium
import highway_env
from matplotlib import pyplot as plt
import pprint

env = gymnasium.make('highway-v0', render_mode='human')
# pprint.pprint(env.unwrapped.config)
env.unwrapped.configure({
    # action space and control
    'action': {'type': 'DiscreteMetaAction'},
    'controlled_vehicles': 1,
    'manual_control': False,  # use keyboard to control the agent
    'policy_frequency': 1,   # 1 action per frame

    # rewards settings
    'collision_reward': -1,
    'lane_change_reward': 0,
    'right_lane_reward': 0.1,
    'high_speed_reward': 0.4,
    'reward_speed_range': [20, 30],
    'normalize_reward': True,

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
    'duration': 50,             # every episode lasts 500 simulation frames
    'observation': {'type': 'Kinematics'},
    'offroad_terminal': False,
    'other_vehicles_type': 'highway_env.vehicle.behavior.IDMVehicle',
    })

"""
{'action': {'type': 'DiscreteMetaAction'},
 'centering_position': [0.3, 0.5],
 'collision_reward': -1,
 'controlled_vehicles': 1,
 'duration': 40,
 'ego_spacing': 2,
 'high_speed_reward': 0.4,
 'initial_lane_id': None,
 'lane_change_reward': 0,
 'lanes_count': 4,
 'manual_control': False,
 'normalize_reward': True,
 'observation': {'type': 'Kinematics'},
 'offroad_terminal': False,
 'offscreen_rendering': False,
 'other_vehicles_type': 'highway_env.vehicle.behavior.IDMVehicle',
 'policy_frequency': 1,
 'real_time_rendering': False,
 'render_agent': True,
 'reward_speed_range': [20, 30],
 'right_lane_reward': 0.1,
 'scaling': 5.5,
 'screen_height': 150,
 'screen_width': 600,
 'show_trajectories': False,
 'simulation_frequency': 15,
 'vehicles_count': 50,
 'vehicles_density': 1}
"""
env.unwrapped.config["lanes_count"] = 4
env.reset()

while True:
    done = truncated = False
    obs, info = env.reset()

    while not (done or truncated):
        action = env.unwrapped.action_type.actions_indexes["IDLE"]
        obs, reward, done, truncated, info = env.step(action)



# tensorboard --logdir=highway_log_dqn/