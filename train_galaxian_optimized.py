#!/usr/bin/env python3
"""
train_galaxian_optimized.py
Optimized Double-DQN with Dueling Architecture and Prioritized Replay
Based on working code, enhanced with modern techniques
"""
import argparse
import random
import time
from collections import deque, namedtuple
from pathlib import Path
import numpy as np
import cv2
import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import trange

# Register ALE environments
try:
    import ale_py
    gym.register_envs(ale_py)
except ImportError:
    pass

# ========== Configuration ==========
DEFAULTS = {
    "env": "ALE/Galaxian-v5",
    "seed": 42,
    "lr": 6.25e-5,  # Optimized learning rate
    "gamma": 0.99,
    "batch_size": 64,  # Larger batch for stability
    "replay_size": 200000,  # Larger buffer
    "min_replay_size": 10000,  # More warmup
    "train_freq": 4,
    "target_update_freq": 8000,  # More frequent updates
    "save_every": 50000,
    "log_every": 2000,
    "img_size": 84,
    "stack_frames": 4,
    "eps_start": 1.0,
    "eps_end": 0.01,  # Lower final epsilon
    "eps_decay": 1_000_000,  # Faster decay
    "max_frames": 5_000_000,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "checkpoint_dir": "./checkpoints",
    "use_dueling": True,  # Use Dueling DQN
    "use_per": True,  # Prioritized Experience Replay
    "per_alpha": 0.6,
    "per_beta_start": 0.4,
    "per_beta_frames": 1_000_000,
}

# ========== Utilities ==========
def preprocess_frame(frame, size=84):
    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    frame = cv2.resize(frame, (size, size), interpolation=cv2.INTER_AREA)
    return frame.astype(np.uint8)

def epsilon_by_frame(frame_idx, eps_start, eps_end, eps_decay):
    fraction = min(float(frame_idx) / float(eps_decay), 1.0)
    return eps_end + (eps_start - eps_end) * (1.0 - fraction)

def beta_by_frame(frame_idx, beta_start, beta_frames):
    return min(1.0, beta_start + frame_idx * (1.0 - beta_start) / beta_frames)

# ========== Prioritized Replay Buffer ==========
class PrioritizedReplayBuffer:
    def __init__(self, capacity, obs_shape, stack_frames, device, alpha=0.6):
        self.capacity = capacity
        self.stack = stack_frames
        self.device = device
        self.alpha = alpha
        self.pos = 0
        self.full = False
        
        self.frames = np.empty((capacity, *obs_shape), dtype=np.uint8)
        self.actions = np.empty((capacity,), dtype=np.int64)
        self.rewards = np.empty((capacity,), dtype=np.float32)
        self.dones = np.empty((capacity,), dtype=np.bool_)
        self.priorities = np.ones((capacity,), dtype=np.float32)
    
    def add(self, frame, action, reward, done):
        max_prio = self.priorities[:self.size()].max() if self.size() > 0 else 1.0
        
        self.frames[self.pos] = frame
        self.actions[self.pos] = action
        self.rewards[self.pos] = reward
        self.dones[self.pos] = done
        self.priorities[self.pos] = max_prio
        
        self.pos = (self.pos + 1) % self.capacity
        if self.pos == 0:
            self.full = True
    
    def size(self):
        return self.capacity if self.full else self.pos
    
    def _get_index(self, idx):
        indices = [(idx - i) % self.capacity for i in reversed(range(self.stack))]
        return self.frames[indices]
    
    def sample(self, batch_size, beta=0.4):
        size = self.size()
        
        if self.alpha == 0:
            # Uniform sampling (standard replay)
            probs = np.ones(size) / size
        else:
            priorities = self.priorities[:size] ** self.alpha
            probs = priorities / priorities.sum()
        
        # Sample indices
        indices = np.random.choice(size, batch_size, p=probs, replace=False)
        
        # Calculate importance sampling weights
        weights = (size * probs[indices]) ** (-beta)
        weights /= weights.max()
        
        # Filter valid indices
        valid_idxs = []
        for idx in indices:
            if idx >= self.stack - 1 and idx < size - 1:
                if not self.dones[(idx - self.stack + 1):idx+1].any():
                    valid_idxs.append(idx)
        
        # Fallback if not enough valid indices
        while len(valid_idxs) < batch_size:
            idx = random.randint(self.stack, size - 2)
            if not self.dones[(idx - self.stack + 1):idx+1].any():
                valid_idxs.append(idx)
        
        valid_idxs = valid_idxs[:batch_size]
        
        states = np.stack([self._get_index(i) for i in valid_idxs])
        next_states = np.stack([self._get_index(i+1) for i in valid_idxs])
        
        return (
            torch.from_numpy(states).float().unsqueeze(1).to(self.device) / 255.0,
            torch.from_numpy(self.actions[valid_idxs]).long().to(self.device),
            torch.from_numpy(self.rewards[valid_idxs]).float().to(self.device),
            torch.from_numpy(next_states).float().unsqueeze(1).to(self.device) / 255.0,
            torch.from_numpy(self.dones[valid_idxs].astype(np.uint8)).float().to(self.device),
            torch.from_numpy(weights[:len(valid_idxs)]).float().to(self.device),
            np.array(valid_idxs)
        )
    
    def update_priorities(self, indices, priorities):
        for idx, priority in zip(indices, priorities):
            self.priorities[idx] = priority + 1e-6

# ========== Standard Replay Buffer ==========
class ReplayBuffer:
    def __init__(self, capacity, obs_shape, stack_frames, device):
        self.capacity = capacity
        self.stack = stack_frames
        self.device = device
        self.pos = 0
        self.full = False
        
        self.frames = np.empty((capacity, *obs_shape), dtype=np.uint8)
        self.actions = np.empty((capacity,), dtype=np.int64)
        self.rewards = np.empty((capacity,), dtype=np.float32)
        self.dones = np.empty((capacity,), dtype=np.bool_)
    
    def add(self, frame, action, reward, done):
        self.frames[self.pos] = frame
        self.actions[self.pos] = action
        self.rewards[self.pos] = reward
        self.dones[self.pos] = done
        self.pos += 1
        if self.pos >= self.capacity:
            self.pos = 0
            self.full = True
    
    def size(self):
        return self.capacity if self.full else self.pos
    
    def _get_index(self, idx):
        indices = [(idx - i) % self.capacity for i in reversed(range(self.stack))]
        return self.frames[indices]
    
    def sample(self, batch_size):
        max_idx = self.size() - 1
        
        idxs = []
        while len(idxs) < batch_size:
            idx = random.randint(self.stack - 1, max_idx - 1)
            if self.dones[(idx - self.stack + 1):idx+1].any():
                continue
            idxs.append(idx)
        
        states = np.stack([self._get_index(i) for i in idxs])
        next_states = np.stack([self._get_index(i+1) for i in idxs])
        
        return (
            torch.from_numpy(states).float().unsqueeze(1).to(self.device) / 255.0,
            torch.from_numpy(self.actions[idxs]).long().to(self.device),
            torch.from_numpy(self.rewards[idxs]).float().to(self.device),
            torch.from_numpy(next_states).float().unsqueeze(1).to(self.device) / 255.0,
            torch.from_numpy(self.dones[idxs].astype(np.uint8)).float().to(self.device)
        )

# ========== Dueling DQN ==========
class DuelingDQN(nn.Module):
    def __init__(self, in_frames, n_actions):
        super().__init__()
        
        # Shared feature extraction
        self.features = nn.Sequential(
            nn.Conv2d(in_frames, 32, kernel_size=8, stride=4), nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2), nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1), nn.ReLU(),
            nn.Flatten()
        )
        
        # Value stream
        self.value_stream = nn.Sequential(
            nn.Linear(7*7*64, 512), nn.ReLU(),
            nn.Linear(512, 1)
        )
        
        # Advantage stream
        self.advantage_stream = nn.Sequential(
            nn.Linear(7*7*64, 512), nn.ReLU(),
            nn.Linear(512, n_actions)
        )
    
    def forward(self, x):
        if x.dim() == 5:
            x = x.squeeze(1)
        
        features = self.features(x)
        value = self.value_stream(features)
        advantage = self.advantage_stream(features)
        
        # Combine value and advantage
        q_values = value + (advantage - advantage.mean(dim=1, keepdim=True))
        return q_values

# ========== Standard DQN ==========
class ConvDQN(nn.Module):
    def __init__(self, in_frames, n_actions):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_frames, 32, kernel_size=8, stride=4), nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2), nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1), nn.ReLU(),
            nn.Flatten(),
            nn.Linear(7*7*64, 512), nn.ReLU(),
            nn.Linear(512, n_actions)
        )
    
    def forward(self, x):
        if x.dim() == 5:
            x = x.squeeze(1)
        return self.net(x)

# ========== Training Loop ==========
def train(args):
    # Setup
    Path(args.checkpoint_dir).mkdir(parents=True, exist_ok=True)
    
    env = gym.make(args.env, render_mode=None)
    if hasattr(env, 'seed'):
        env.seed(args.seed)
    
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    
    n_actions = env.action_space.n
    obs_shape = (args.img_size, args.img_size)
    device = torch.device(args.device)
    
    # Networks
    ModelClass = DuelingDQN if args.use_dueling else ConvDQN
    online = ModelClass(args.stack_frames, n_actions).to(device)
    target = ModelClass(args.stack_frames, n_actions).to(device)
    target.load_state_dict(online.state_dict())
    target.eval()
    
    optimizer = optim.Adam(online.parameters(), lr=args.lr, eps=1.5e-4)
    
    # Replay buffer
    if args.use_per:
        rb = PrioritizedReplayBuffer(
            args.replay_size, obs_shape, args.stack_frames, 
            device, alpha=args.per_alpha
        )
    else:
        rb = ReplayBuffer(args.replay_size, obs_shape, args.stack_frames, device)
    
    # Helper function
    def make_initial_stack(frame):
        processed = preprocess_frame(frame, args.img_size)
        return deque([processed] * args.stack_frames, maxlen=args.stack_frames)
    
    # Initialize
    frame = env.reset()
    if isinstance(frame, tuple):
        frame = frame[0]
    
    state_stack = make_initial_stack(frame)
    episode_reward = 0.0
    all_rewards = []
    losses = []
    frame_idx = 0
    episode = 0
    
    # Warmup
    print(f"Warming up replay buffer to {args.min_replay_size} samples...")
    while rb.size() < args.min_replay_size:
        action = env.action_space.sample()
        step = env.step(action)
        
        if isinstance(step, tuple) and len(step) == 5:
            next_frame, reward, terminated, truncated, info = step
            done = terminated or truncated
        else:
            next_frame, reward, done, info = step
        
        next_processed = preprocess_frame(next_frame, args.img_size)
        rb.add(next_processed, action, reward, done)
        
        if done:
            frame = env.reset()
            if isinstance(frame, tuple):
                frame = frame[0]
        else:
            frame = next_frame
    
    print("Starting training...")
    env.reset()
    frame = env.reset()
    if isinstance(frame, tuple):
        frame = frame[0]
    
    state_stack = make_initial_stack(frame)
    episode_reward = 0.0
    
    pbar = trange(args.max_frames)
    
    for _ in pbar:
        frame_idx += 1
        
        # Select action
        eps = epsilon_by_frame(frame_idx, args.eps_start, args.eps_end, args.eps_decay)
        
        if random.random() < eps:
            action = env.action_space.sample()
        else:
            state_arr = np.stack(state_stack, axis=0)
            state_t = torch.from_numpy(state_arr).unsqueeze(0).to(device).float() / 255.0
            with torch.no_grad():
                q_vals = online(state_t)
            action = int(q_vals.argmax().item())
        
        # Execute action
        step = env.step(action)
        if isinstance(step, tuple) and len(step) == 5:
            next_frame_raw, reward, terminated, truncated, info = step
            done = terminated or truncated
        else:
            next_frame_raw, reward, done, info = step
        
        next_processed = preprocess_frame(next_frame_raw, args.img_size)
        rb.add(next_processed, action, np.clip(reward, -1, 1), done)
        
        state_stack.append(next_processed)
        episode_reward += reward
        
        # Training step
        if frame_idx % args.train_freq == 0 and rb.size() >= args.min_replay_size:
            if args.use_per:
                beta = beta_by_frame(frame_idx, args.per_beta_start, args.per_beta_frames)
                states, actions, rewards, next_states, dones, weights, indices = rb.sample(args.batch_size, beta)
            else:
                states, actions, rewards, next_states, dones = rb.sample(args.batch_size)
                weights = torch.ones_like(rewards)
                indices = None
            
            states = states.squeeze(1)
            next_states = next_states.squeeze(1)
            
            # Double DQN
            with torch.no_grad():
                next_q_online = online(next_states)
                next_actions = next_q_online.argmax(dim=1, keepdim=True)
                next_q_target = target(next_states).gather(1, next_actions).squeeze(1)
                target_q = rewards + (1.0 - dones) * args.gamma * next_q_target
            
            q_values = online(states).gather(1, actions.unsqueeze(1)).squeeze(1)
            td_error = q_values - target_q
            loss = (weights * td_error.pow(2)).mean()
            
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(online.parameters(), 10.0)
            optimizer.step()
            
            losses.append(loss.item())
            
            # Update priorities
            if args.use_per and indices is not None:
                priorities = td_error.abs().detach().cpu().numpy()
                rb.update_priorities(indices, priorities)
        
        # Update target network
        if frame_idx % args.target_update_freq == 0:
            target.load_state_dict(online.state_dict())
        
        # Logging
        if frame_idx % args.log_every == 0:
            avg_loss = np.mean(losses[-100:]) if losses else 0
            avg_reward = np.mean(all_rewards[-10:]) if all_rewards else 0
            pbar.set_description(
                f"Ep {episode} | Fr {frame_idx} | "
                f"R {avg_reward:.1f} | L {avg_loss:.4f} | eps {eps:.3f}"
            )
        
        # Save checkpoint
        if frame_idx % args.save_every == 0:
            torch.save({
                'frame': frame_idx,
                'model': online.state_dict(),
                'optimizer': optimizer.state_dict(),
                'rewards': all_rewards,
            }, f"{args.checkpoint_dir}/checkpoint_{frame_idx}.pth")
        
        # Episode end
        if done:
            all_rewards.append(episode_reward)
            episode_reward = 0.0
            episode += 1
            
            frame = env.reset()
            if isinstance(frame, tuple):
                frame = frame[0]
            state_stack = make_initial_stack(frame)
    
    env.close()
    print(f"\nTraining complete! Avg reward (last 100): {np.mean(all_rewards[-100:]):.2f}")

# ========== Main ==========
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--env", type=str, default=DEFAULTS["env"])
    p.add_argument("--train-steps", type=int, default=DEFAULTS["max_frames"])
    p.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    p.add_argument("--lr", type=float, default=DEFAULTS["lr"])
    p.add_argument("--batch-size", type=int, default=DEFAULTS["batch_size"])
    p.add_argument("--device", type=str, default=DEFAULTS["device"])
    p.add_argument("--no-dueling", action="store_true", help="Disable Dueling DQN")
    p.add_argument("--no-per", action="store_true", help="Disable PER")
    return p.parse_args()

if __name__ == "__main__":
    args = parse_args()
    
    class Config: pass
    cfg = Config()
    
    for k, v in DEFAULTS.items():
        setattr(cfg, k, v)
    
    cfg.env = args.env
    cfg.max_frames = args.train_steps
    cfg.seed = args.seed
    cfg.lr = args.lr
    cfg.batch_size = args.batch_size
    cfg.device = args.device
    cfg.use_dueling = not args.no_dueling
    cfg.use_per = not args.no_per
    
    print("=" * 60)
    print(f"Training Configuration:")
    print(f"  Environment: {cfg.env}")
    print(f"  Dueling DQN: {cfg.use_dueling}")
    print(f"  Prioritized Replay: {cfg.use_per}")
    print(f"  Device: {cfg.device}")
    print(f"  Batch Size: {cfg.batch_size}")
    print(f"  Learning Rate: {cfg.lr}")
    print("=" * 60)
    
    train(cfg)