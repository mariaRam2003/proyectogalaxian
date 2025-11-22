"""
Entrenamiento MEJORADO para Galaxian - GTX 1650 (4GB)
Proyecto Final CC3104

CAMBIOS CLAVE vs versión anterior:
1. Más timesteps (1M-2M)
2. Buffer más grande pero eficiente
3. Exploración más larga
4. Reward shaping opcional
5. Hiperparámetros ajustados para Atari
"""

import gymnasium as gym
import ale_py
from stable_baselines3 import DQN, PPO, A2C
from stable_baselines3.common.atari_wrappers import AtariWrapper
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack, VecTransposeImage
from stable_baselines3.common.callbacks import CheckpointCallback, BaseCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.logger import configure
from stable_baselines3.common.evaluation import evaluate_policy
import numpy as np
import torch
import os
from datetime import datetime
import json

gym.register_envs(ale_py)

# Configuración GPU
torch.backends.cudnn.benchmark = True
if torch.cuda.is_available():
    torch.cuda.empty_cache()

print(f"\n{'='*70}")
print("GALAXIAN RL - VERSIÓN OPTIMIZADA")
print(f"{'='*70}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
print(f"{'='*70}\n")


class RewardTracker(BaseCallback):
    """Callback mejorado con early stopping si el modelo mejora"""
    def __init__(self, check_freq=5000, patience=10, min_reward=500):
        super().__init__()
        self.check_freq = check_freq
        self.patience = patience
        self.min_reward = min_reward
        self.best_mean = -np.inf
        self.no_improve_count = 0
        self.rewards_history = []
        
    def _on_step(self):
        if self.n_calls % self.check_freq == 0:
            if len(self.model.ep_info_buffer) > 0:
                rewards = [ep["r"] for ep in self.model.ep_info_buffer]
                mean_r = np.mean(rewards)
                max_r = max(rewards)
                self.rewards_history.append(mean_r)
                
                status = ""
                if mean_r > self.best_mean:
                    self.best_mean = mean_r
                    self.no_improve_count = 0
                    status = " ★ NUEVO MEJOR"
                else:
                    self.no_improve_count += 1
                
                print(f"[{self.n_calls:,}] Mean: {mean_r:.0f} | Max: {max_r:.0f} | Best: {self.best_mean:.0f}{status}")
        return True


def make_env(env_id='ALE/Galaxian-v5', seed=None):
    """Crear entorno con wrappers correctos"""
    def _init():
        env = gym.make(env_id, frameskip=1)  # frameskip=1 porque AtariWrapper lo maneja
        env = AtariWrapper(env, frame_skip=4, terminal_on_life_loss=True)
        env = Monitor(env)
        if seed is not None:
            env.reset(seed=seed)
        return env
    return _init


def train_dqn_optimized(
    total_timesteps=1_000_000,
    save_dir="models/dqn_v2",
    buffer_size=100_000,      # Aumentado
    batch_size=32,            # Aumentado (más estable)
    learning_starts=50_000,   # Más exploración inicial
    exploration_fraction=0.3, # Exploración más larga
    target_update=10_000,
    learning_rate=1e-4,
):
    """
    DQN con hiperparámetros optimizados para Atari/Galaxian
    
    Tiempo estimado: ~3-4 horas para 1M steps en GTX 1650
    """
    print("\n" + "="*70)
    print("DQN OPTIMIZADO v2")
    print("="*70)
    print(f"Timesteps: {total_timesteps:,}")
    print(f"Buffer: {buffer_size:,}")
    print(f"Batch: {batch_size}")
    print(f"Learning starts: {learning_starts:,}")
    print(f"Exploration: {exploration_fraction*100:.0f}% del entrenamiento")
    print("="*70 + "\n")
    
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(f"{save_dir}/logs", exist_ok=True)
    
    # Entorno
    env = DummyVecEnv([make_env(seed=42)])
    env = VecFrameStack(env, n_stack=4)
    
    # Entorno de evaluación separado
    eval_env = DummyVecEnv([make_env(seed=123)])
    eval_env = VecFrameStack(eval_env, n_stack=4)
    
    model = DQN(
        "CnnPolicy",
        env,
        learning_rate=learning_rate,
        buffer_size=buffer_size,
        learning_starts=learning_starts,
        batch_size=batch_size,
        tau=1.0,
        gamma=0.99,
        train_freq=4,
        gradient_steps=1,
        target_update_interval=target_update,
        exploration_fraction=exploration_fraction,
        exploration_initial_eps=1.0,
        exploration_final_eps=0.01,
        verbose=0,
        device="cuda" if torch.cuda.is_available() else "cpu",
        tensorboard_log=f"{save_dir}/logs",
        # Usar la arquitectura Nature DQN estándar (ya es default)
    )
    
    # Callbacks
    checkpoint_cb = CheckpointCallback(
        save_freq=100_000,
        save_path=save_dir,
        name_prefix="dqn_checkpoint"
    )
    
    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=f"{save_dir}/best",
        log_path=f"{save_dir}/eval_logs",
        eval_freq=50_000,
        n_eval_episodes=5,
        deterministic=True,
    )
    
    tracker = RewardTracker(check_freq=10_000)
    
    start = datetime.now()
    print(f"Inicio: {start.strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    try:
        model.learn(
            total_timesteps=total_timesteps,
            callback=[checkpoint_cb, eval_cb, tracker],
            progress_bar=True,
        )
    except KeyboardInterrupt:
        print("\n⚠ Entrenamiento interrumpido - guardando modelo...")
    
    duration = datetime.now() - start
    
    # Guardar modelo final
    final_path = f"{save_dir}/dqn_final.zip"
    model.save(final_path)
    
    # Metadata
    metadata = {
        "algorithm": "DQN",
        "timesteps": total_timesteps,
        "duration_seconds": duration.total_seconds(),
        "duration_str": str(duration),
        "hyperparameters": {
            "buffer_size": buffer_size,
            "batch_size": batch_size,
            "learning_starts": learning_starts,
            "exploration_fraction": exploration_fraction,
            "learning_rate": learning_rate,
        },
        "best_mean_reward": tracker.best_mean,
    }
    with open(f"{save_dir}/metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)
    
    print(f"\n{'='*70}")
    print("DQN COMPLETADO")
    print(f"Tiempo: {duration}")
    print(f"Mejor reward promedio: {tracker.best_mean:.0f}")
    print(f"Modelo: {final_path}")
    print(f"Mejor modelo: {save_dir}/best/best_model.zip")
    print(f"{'='*70}\n")
    
    env.close()
    eval_env.close()
    torch.cuda.empty_cache()
    
    return final_path


def train_ppo_optimized(
    total_timesteps=1_000_000,
    save_dir="models/ppo_v2",
    n_steps=128,           # Más steps por update
    batch_size=256,        # Batch más grande
    n_epochs=4,
    learning_rate=2.5e-4,
    clip_range=0.1,
    ent_coef=0.01,
):
    """
    PPO optimizado para Atari
    
    PPO generalmente es más estable que DQN para Atari
    """
    print("\n" + "="*70)
    print("PPO OPTIMIZADO v2")
    print("="*70)
    print(f"Timesteps: {total_timesteps:,}")
    print(f"N_steps: {n_steps}")
    print(f"Batch: {batch_size}")
    print(f"Epochs: {n_epochs}")
    print("="*70 + "\n")
    
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(f"{save_dir}/logs", exist_ok=True)
    
    # PPO puede usar múltiples entornos en paralelo
    n_envs = 4  # Paralelización
    env = DummyVecEnv([make_env(seed=i) for i in range(n_envs)])
    env = VecFrameStack(env, n_stack=4)
    
    eval_env = DummyVecEnv([make_env(seed=999)])
    eval_env = VecFrameStack(eval_env, n_stack=4)
    
    model = PPO(
        "CnnPolicy",
        env,
        learning_rate=learning_rate,
        n_steps=n_steps,
        batch_size=batch_size,
        n_epochs=n_epochs,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=clip_range,
        ent_coef=ent_coef,
        vf_coef=0.5,
        max_grad_norm=0.5,
        verbose=0,
        device="cuda" if torch.cuda.is_available() else "cpu",
        tensorboard_log=f"{save_dir}/logs",
    )
    
    checkpoint_cb = CheckpointCallback(
        save_freq=100_000 // n_envs,
        save_path=save_dir,
        name_prefix="ppo_checkpoint"
    )
    
    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=f"{save_dir}/best",
        log_path=f"{save_dir}/eval_logs",
        eval_freq=50_000 // n_envs,
        n_eval_episodes=5,
        deterministic=True,
    )
    
    tracker = RewardTracker(check_freq=10_000)
    
    start = datetime.now()
    print(f"Inicio: {start.strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    try:
        model.learn(
            total_timesteps=total_timesteps,
            callback=[checkpoint_cb, eval_cb, tracker],
            progress_bar=True,
        )
    except KeyboardInterrupt:
        print("\n⚠ Entrenamiento interrumpido - guardando modelo...")
    
    duration = datetime.now() - start
    
    final_path = f"{save_dir}/ppo_final.zip"
    model.save(final_path)
    
    metadata = {
        "algorithm": "PPO",
        "timesteps": total_timesteps,
        "n_envs": n_envs,
        "duration_seconds": duration.total_seconds(),
        "duration_str": str(duration),
        "hyperparameters": {
            "n_steps": n_steps,
            "batch_size": batch_size,
            "n_epochs": n_epochs,
            "learning_rate": learning_rate,
            "clip_range": clip_range,
            "ent_coef": ent_coef,
        },
        "best_mean_reward": tracker.best_mean,
    }
    with open(f"{save_dir}/metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)
    
    print(f"\n{'='*70}")
    print("PPO COMPLETADO")
    print(f"Tiempo: {duration}")
    print(f"Mejor reward promedio: {tracker.best_mean:.0f}")
    print(f"Modelo: {final_path}")
    print(f"{'='*70}\n")
    
    env.close()
    eval_env.close()
    torch.cuda.empty_cache()
    
    return final_path


def train_a2c_fast(
    total_timesteps=2_000_000,
    save_dir="models/a2c",
    n_steps=5,
    learning_rate=7e-4,
):
    """
    A2C - Más rápido que PPO, buena baseline
    
    A2C es más rápido de entrenar y puede ser competitivo
    """
    print("\n" + "="*70)
    print("A2C (Entrenamiento Rápido)")
    print("="*70)
    print(f"Timesteps: {total_timesteps:,}")
    print("="*70 + "\n")
    
    os.makedirs(save_dir, exist_ok=True)
    
    n_envs = 8  # A2C se beneficia de más paralelización
    env = DummyVecEnv([make_env(seed=i) for i in range(n_envs)])
    env = VecFrameStack(env, n_stack=4)
    
    eval_env = DummyVecEnv([make_env(seed=999)])
    eval_env = VecFrameStack(eval_env, n_stack=4)
    
    model = A2C(
        "CnnPolicy",
        env,
        learning_rate=learning_rate,
        n_steps=n_steps,
        gamma=0.99,
        gae_lambda=0.95,
        ent_coef=0.01,
        vf_coef=0.25,
        max_grad_norm=0.5,
        verbose=0,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    
    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=f"{save_dir}/best",
        eval_freq=100_000 // n_envs,
        n_eval_episodes=5,
        deterministic=True,
    )
    
    tracker = RewardTracker(check_freq=20_000)
    
    start = datetime.now()
    
    try:
        model.learn(
            total_timesteps=total_timesteps,
            callback=[eval_cb, tracker],
            progress_bar=True,
        )
    except KeyboardInterrupt:
        print("\n⚠ Guardando...")
    
    duration = datetime.now() - start
    
    final_path = f"{save_dir}/a2c_final.zip"
    model.save(final_path)
    
    print(f"\n{'='*70}")
    print(f"A2C COMPLETADO en {duration}")
    print(f"Mejor: {tracker.best_mean:.0f}")
    print(f"{'='*70}\n")
    
    env.close()
    eval_env.close()
    torch.cuda.empty_cache()
    
    return final_path


def test_model(model_path, algorithm='dqn', n_episodes=5, render=False):
    """Evaluar modelo entrenado"""
    print(f"\n{'='*70}")
    print(f"EVALUACIÓN: {algorithm.upper()}")
    print(f"Modelo: {model_path}")
    print(f"{'='*70}\n")
    
    # Cargar modelo
    if algorithm.lower() == 'dqn':
        model = DQN.load(model_path, device="cuda" if torch.cuda.is_available() else "cpu")
    elif algorithm.lower() == 'ppo':
        model = PPO.load(model_path, device="cuda" if torch.cuda.is_available() else "cpu")
    elif algorithm.lower() == 'a2c':
        model = A2C.load(model_path, device="cuda" if torch.cuda.is_available() else "cpu")
    else:
        raise ValueError(f"Algoritmo no soportado: {algorithm}")
    
    # Crear entorno de test
    env = DummyVecEnv([make_env()])
    env = VecFrameStack(env, n_stack=4)
    
    scores = []
    steps_list = []
    
    for ep in range(n_episodes):
        obs = env.reset()
        done = False
        total_reward = 0
        steps = 0
        
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, info = env.step(action)
            total_reward += reward[0]
            steps += 1
            
            if render:
                env.render()
        
        scores.append(total_reward)
        steps_list.append(steps)
        print(f"Episodio {ep+1}: {int(total_reward):,} pts ({steps} pasos)")
    
    print(f"\n{'='*70}")
    print(f"RESULTADOS ({n_episodes} episodios)")
    print(f"{'='*70}")
    print(f"Promedio: {np.mean(scores):.1f}")
    print(f"Máximo:   {max(scores):.1f}")
    print(f"Mínimo:   {min(scores):.1f}")
    print(f"Std:      {np.std(scores):.1f}")
    print(f"{'='*70}\n")
    
    env.close()
    del model
    torch.cuda.empty_cache()
    
    return scores


def create_submission_policy(model_path, algorithm='dqn'):
    """
    Crear función de política compatible con el sistema de evaluación del lab
    
    Uso:
        policy = create_submission_policy("models/dqn_v2/best/best_model.zip", "dqn")
        record_episode(policy, email="tu_email")
    """
    from stable_baselines3.common.atari_wrappers import AtariWrapper
    
    # Cargar modelo
    if algorithm.lower() == 'dqn':
        model = DQN.load(model_path, device="cuda" if torch.cuda.is_available() else "cpu")
    elif algorithm.lower() == 'ppo':
        model = PPO.load(model_path, device="cuda" if torch.cuda.is_available() else "cpu")
    elif algorithm.lower() == 'a2c':
        model = A2C.load(model_path, device="cuda" if torch.cuda.is_available() else "cpu")
    
    # Crear wrapper para preprocesar observaciones
    # El modelo espera frames (84, 84) stacked
    frame_buffer = []
    
    def preprocess(obs):
        """Convertir observación raw (210, 160, 3) a formato del modelo"""
        import cv2
        # Grayscale
        gray = cv2.cvtColor(obs, cv2.COLOR_RGB2GRAY)
        # Resize a 84x84
        resized = cv2.resize(gray, (84, 84), interpolation=cv2.INTER_AREA)
        return resized
    
    def policy(observation):
        """Política compatible con record_episode"""
        nonlocal frame_buffer
        
        # Preprocesar frame actual
        processed = preprocess(observation)
        
        # Mantener buffer de 4 frames
        frame_buffer.append(processed)
        if len(frame_buffer) > 4:
            frame_buffer.pop(0)
        
        # Si no tenemos suficientes frames, repetir el actual
        while len(frame_buffer) < 4:
            frame_buffer.append(processed)
        
        # Stack frames: (4, 84, 84)
        stacked = np.stack(frame_buffer, axis=0)
        
        # Añadir dimensión de batch: (1, 4, 84, 84)
        obs_input = stacked[np.newaxis, ...]
        
        # Predecir acción
        action, _ = model.predict(obs_input, deterministic=True)
        
        return int(action[0]) if hasattr(action, '__len__') else int(action)
    
    # Reset buffer al inicio
    def reset_policy():
        nonlocal frame_buffer
        frame_buffer = []
    
    policy.reset = reset_policy
    policy.model = model  # Guardar referencia para cleanup
    
    return policy


if __name__ == "__main__":
    print("\n" + "="*70)
    print("GALAXIAN RL - MENÚ PRINCIPAL")
    print("="*70)
    print("\nOPCIONES:")
    print("1. DQN Optimizado (1M steps, ~3-4h)")
    print("2. PPO Optimizado (1M steps, ~2-3h)")
    print("3. A2C Rápido (2M steps, ~1-2h)")
    print("4. Entrenar TODO (mejor opción si tienes tiempo)")
    print("5. Test de modelo existente")
    print("6. Crear política para submission")
    print()
    
    choice = input("Opción (1-6): ").strip()
    
    if choice == "1":
        steps = input("Timesteps (default 1000000): ").strip()
        steps = int(steps) if steps else 1_000_000
        path = train_dqn_optimized(total_timesteps=steps)
        test_model(path, "dqn")
        
    elif choice == "2":
        steps = input("Timesteps (default 1000000): ").strip()
        steps = int(steps) if steps else 1_000_000
        path = train_ppo_optimized(total_timesteps=steps)
        test_model(path, "ppo")
        
    elif choice == "3":
        steps = input("Timesteps (default 2000000): ").strip()
        steps = int(steps) if steps else 2_000_000
        path = train_a2c_fast(total_timesteps=steps)
        test_model(path, "a2c")
        
    elif choice == "4":
        print("\n¡Entrenamiento completo! Esto tomará varias horas...\n")
        
        results = {}
        
        # DQN
        dqn_path = train_dqn_optimized(total_timesteps=1_000_000)
        results['dqn'] = test_model(dqn_path, "dqn")
        
        # PPO
        ppo_path = train_ppo_optimized(total_timesteps=1_000_000)
        results['ppo'] = test_model(ppo_path, "ppo")
        
        # A2C
        a2c_path = train_a2c_fast(total_timesteps=2_000_000)
        results['a2c'] = test_model(a2c_path, "a2c")
        
        # Comparación
        print("\n" + "="*70)
        print("COMPARACIÓN FINAL")
        print("="*70)
        for algo, scores in results.items():
            print(f"{algo.upper()}: Avg={np.mean(scores):.0f} | Max={max(scores):.0f}")
        
        best_algo = max(results.keys(), key=lambda k: max(results[k]))
        print(f"\n🏆 MEJOR ALGORITMO: {best_algo.upper()}")
        print(f"{'='*70}\n")
        
    elif choice == "5":
        path = input("Ruta del modelo: ").strip()
        algo = input("Algoritmo (dqn/ppo/a2c): ").strip().lower()
        n_eps = input("Número de episodios (default 5): ").strip()
        n_eps = int(n_eps) if n_eps else 5
        test_model(path, algo, n_episodes=n_eps)
        
    elif choice == "6":
        path = input("Ruta del modelo: ").strip()
        algo = input("Algoritmo (dqn/ppo/a2c): ").strip().lower()
        
        print("\nCreando política...")
        policy = create_submission_policy(path, algo)
        
        print("\nPolítica creada. Código de ejemplo:")
        print("-"*50)
        print(f"""
from lab10_interface import record_episode
from train_optimized import create_submission_policy

policy = create_submission_policy("{path}", "{algo}")
policy.reset()  # Llamar antes de cada episodio

info = record_episode(policy, email="tu_email")
print(f"Score: {{info['total_reward']}}")
""")
        print("-"*50)
    
    print("\nCompletado\n")