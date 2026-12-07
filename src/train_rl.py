"""Archived training script recovered from the 2024 dissertation appendix.
PDF wrapping/indentation repaired and machine-specific paths parameterised.
Original algorithm settings retained; not runtime-tested or fully reproducible.
See docs/recovery-notes.md before attempting to execute.
"""

import os
import sys
import gym
import gym_donkeycar
import torch
import torch.nn as nn
import numpy as np
from stable_baselines3 import PPO, SAC, TD3
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecTransposeImage
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.buffers import ReplayBuffer

# Add the aae-train-donkeycar directory to the Python module search path
sys.path.append(os.environ["AAE_SOURCE_PATH"])
from ae.autoencoder import Autoencoder

# Enable anomaly detection
torch.autograd.set_detect_anomaly(True)

# Set up paths
donkey_path = os.environ.get("DONKEY_OUTPUT_PATH", "outputs")
tensorboard_log_path = f"{donkey_path}/tensorboard_logs"
os.makedirs(tensorboard_log_path, exist_ok=True)

# Load the trained AAE
aae_path = os.environ["AE_PATH"]
aae = Autoencoder.load(aae_path)

# Create the donkey environment
def make_env():
    env = gym.make("donkey-mountain-track-v0")
    env = DummyVecEnv([lambda: env])
    env = VecTransposeImage(env)
    return env

# Create a custom feature extractor using the AAE
class CustomCNN(BaseFeaturesExtractor):
    def __init__(self, observation_space, features_dim=64):
        super(CustomCNN, self).__init__(observation_space, features_dim)
        self.aae = aae
        self.flatten = nn.Flatten()
        self.linear = nn.Linear(640 * 8, features_dim)

    def forward(self, observations):
        features = self.aae.encoder(observations)


        features = self.flatten(features)
        features = self.linear(features)
        return features

# Custom replay buffer with compressed observations
class CompressedReplayBuffer(ReplayBuffer):
    def add(self, obs, next_obs, action, reward, done, infos):
        compressed_obs = obs.mean(axis=3, keepdims=True).astype(np.uint8)
        compressed_next_obs = next_obs.mean(axis=3, keepdims=True).astype(np.uint8)
        super().add(compressed_obs, compressed_next_obs, action, reward, done, infos)

# Common hyperparameters
common_params = {
    "total_timesteps": 1000,
    "features_dim": 64,
}

# PPO specific hyperparameters
ppo_params = {
    "n_steps": 2048,
    "batch_size": 128,
    "learning_rate": 3e-4,
    "gamma": 0.98,
    "ent_coef": 0.01,
    "clip_range": 0.2,
    "vf_coef": 0.5,
    "max_grad_norm": 0.5,
    "gae_lambda": 0.95,
}

# SAC specific hyperparameters
sac_params = {
    "batch_size": 256,
    "learning_rate": 3e-4,
    "buffer_size": 300000,
    "learning_starts": 1000,
    "train_freq": 4,
    "gradient_steps": 1,
    "gamma": 0.99,
    "ent_coef": "auto",
    "tau": 0.005,
}

# TD3 specific hyperparameters
td3_params = {
    "batch_size": 128,
    "learning_rate": 3e-4,
    "buffer_size": 300000,
    "learning_starts": 1000,


    "train_freq": 4,
    "gradient_steps": 1,
    "gamma": 0.99,
    "tau": 0.005,
    "policy_delay": 2,
    "target_policy_noise": 0.2,
    "target_noise_clip": 0.5,
}

def train_ppo(env):
    policy_kwargs = dict(
        features_extractor_class=CustomCNN,
        features_extractor_kwargs=dict(features_dim=common_params["features_dim"]),
        net_arch=[dict(pi=[128, 128], vf=[128, 128])],
        activation_fn=nn.ReLU,
    )

    model = PPO("CnnPolicy", env, **ppo_params, verbose=1,
        tensorboard_log=tensorboard_log_path, policy_kwargs=policy_kwargs)

    eval_callback = EvalCallback(env, best_model_save_path=tensorboard_log_path,
        log_path=tensorboard_log_path,
        eval_freq=10000, deterministic=True, render=False,
        n_eval_episodes=5)

    model.learn(total_timesteps=common_params["total_timesteps"], callback=eval_callback)
    model.save(f"{donkey_path}/ppo_donkey_mountain_track")

def train_sac(env):
    policy_kwargs = dict(
        features_extractor_class=CustomCNN,
        features_extractor_kwargs=dict(features_dim=common_params["features_dim"]),
        net_arch=[128, 128],
    )

    model = SAC("CnnPolicy", env, **sac_params, verbose=1,
        tensorboard_log=tensorboard_log_path,
        policy_kwargs=policy_kwargs, replay_buffer_class=CompressedReplayBuffer)

    eval_callback = EvalCallback(env, best_model_save_path=tensorboard_log_path,
        log_path=tensorboard_log_path,
        eval_freq=10000, deterministic=True, render=False,
        n_eval_episodes=5)

    model.learn(total_timesteps=common_params["total_timesteps"], callback=eval_callback)
    model.save(f"{donkey_path}/sac_donkey_mountain_track")

def train_td3(env):
    policy_kwargs = dict(


        features_extractor_class=CustomCNN,
        features_extractor_kwargs=dict(features_dim=common_params["features_dim"]),
        net_arch=[128, 128],
    )

    model = TD3("CnnPolicy", env, **td3_params, verbose=1,
        tensorboard_log=tensorboard_log_path,
        policy_kwargs=policy_kwargs, replay_buffer_class=CompressedReplayBuffer)

    eval_callback = EvalCallback(env, best_model_save_path=tensorboard_log_path,
        log_path=tensorboard_log_path,
        eval_freq=10000, deterministic=True, render=False,
        n_eval_episodes=5)

    model.learn(total_timesteps=common_params["total_timesteps"], callback=eval_callback)
    model.save(f"{donkey_path}/td3_donkey_mountain_track")

# Main training loop
for algorithm in ["PPO", "SAC", "TD3"]:
    print(f"Starting {algorithm} training...")
    env = make_env()

    if algorithm == "PPO":
        train_ppo(env)
    elif algorithm == "SAC":
        train_sac(env)
    elif algorithm == "TD3":
        train_td3(env)

    env.close()
    print(f"{algorithm} training completed and model saved.")
    print("Resetting environment for next algorithm...")

print("All training completed!")
print(f"To view the training results, run: tensorboard --logdir {tensorboard_log_path}")
