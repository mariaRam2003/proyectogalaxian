#!/usr/bin/env python3
"""
generate_galaxian_videos.py
Script para generar videos de modelos Galaxian entrenados
Modo interactivo con menú - SOLO guarda los 3 mejores episodios
"""
import glob
import os
import re
from pathlib import Path
import numpy as np
import cv2
import gymnasium as gym
import torch
import torch.nn as nn
from collections import deque

# Registrar entornos ALE
try:
    import ale_py
    gym.register_envs(ale_py)
except ImportError:
    pass

# ========== Configuración ==========
CONFIG = {
    "env": "ALE/Galaxian-v5",
    "img_size": 84,
    "stack_frames": 4,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "checkpoint_dir": "./checkpoints",
    "video_dir": "./videos_final",
    "test_episodes": 10,  # Jugar más episodios para encontrar los mejores
    "max_steps": 10000,
}

# ========== Modelos ==========
class DuelingDQN(nn.Module):
    def __init__(self, in_frames, n_actions):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_frames, 32, kernel_size=8, stride=4), nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2), nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1), nn.ReLU(),
            nn.Flatten()
        )
        self.value_stream = nn.Sequential(
            nn.Linear(7*7*64, 512), nn.ReLU(),
            nn.Linear(512, 1)
        )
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
        return value + (advantage - advantage.mean(dim=1, keepdim=True))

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

# ========== Utilidades ==========
def preprocess_frame(frame, size=84):
    """Preprocesar frame para el modelo"""
    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    frame = cv2.resize(frame, (size, size), interpolation=cv2.INTER_AREA)
    return frame.astype(np.uint8)

def get_checkpoint_files(checkpoint_dir):
    """Obtener lista de checkpoints ordenados por número"""
    pattern = os.path.join(checkpoint_dir, "checkpoint_*.pth")
    files = glob.glob(pattern)
    
    checkpoint_list = []
    for f in files:
        match = re.search(r'checkpoint_(\d+)\.pth', f)
        if match:
            num = int(match.group(1))
            checkpoint_list.append((num, f))
    
    checkpoint_list.sort(key=lambda x: x[0])
    return checkpoint_list

def load_model(checkpoint_path, device, use_dueling=True):
    """Cargar modelo desde checkpoint"""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    env = gym.make(CONFIG["env"], render_mode=None)
    n_actions = env.action_space.n
    env.close()
    
    ModelClass = DuelingDQN if use_dueling else ConvDQN
    model = ModelClass(CONFIG["stack_frames"], n_actions).to(device)
    
    model.load_state_dict(checkpoint['model'])
    model.eval()
    
    return model, checkpoint.get('frame', 0)

def play_episode(model, device, render_mode='rgb_array', max_steps=10000):
    """Jugar un episodio con el modelo"""
    env = gym.make(CONFIG["env"], render_mode=render_mode)
    
    frame = env.reset()
    if isinstance(frame, tuple):
        frame = frame[0]
    
    processed = preprocess_frame(frame, CONFIG["img_size"])
    state_stack = deque([processed] * CONFIG["stack_frames"], maxlen=CONFIG["stack_frames"])
    
    episode_reward = 0.0
    frames = []
    steps = 0
    done = False
    
    while not done and steps < max_steps:
        if render_mode == 'rgb_array':
            rgb_frame = env.render()
            frames.append(rgb_frame)
        
        state_arr = np.stack(state_stack, axis=0)
        state_t = torch.from_numpy(state_arr).unsqueeze(0).to(device).float() / 255.0
        
        with torch.no_grad():
            q_vals = model(state_t)
        action = int(q_vals.argmax().item())
        
        step_result = env.step(action)
        
        if isinstance(step_result, tuple) and len(step_result) == 5:
            next_frame, reward, terminated, truncated, info = step_result
            done = terminated or truncated
        else:
            next_frame, reward, done, info = step_result
        
        next_processed = preprocess_frame(next_frame, CONFIG["img_size"])
        state_stack.append(next_processed)
        
        episode_reward += reward
        steps += 1
    
    env.close()
    return frames, episode_reward, steps

def save_video(frames, output_path, fps=30):
    """Guardar frames como video"""
    if len(frames) == 0:
        print(f"⚠️  No hay frames para guardar")
        return
    
    height, width = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    for frame in frames:
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        out.write(frame_bgr)
    
    out.release()
    print(f"✅ Video guardado: {output_path}")

def evaluate_checkpoint(checkpoint_path, checkpoint_num, device, test_episodes):
    """Evaluar un checkpoint jugando múltiples episodios y guardar resultados"""
    print(f"\n{'='*60}")
    print(f"Evaluando checkpoint_{checkpoint_num}.pth")
    print(f"{'='*60}")
    
    try:
        model, frame_idx = load_model(checkpoint_path, device)
        print(f"✓ Modelo cargado (frame {frame_idx})")
    except Exception as e:
        print(f"❌ Error: {e}")
        return []
    
    results = []
    
    print(f"\nJugando {test_episodes} episodios de prueba...")
    
    for ep in range(test_episodes):
        frames, reward, steps = play_episode(model, device, render_mode='rgb_array', max_steps=CONFIG["max_steps"])
        
        results.append({
            'checkpoint_num': checkpoint_num,
            'episode': ep + 1,
            'reward': reward,
            'steps': steps,
            'frames': frames
        })
        
        print(f"  Episodio {ep+1}/{test_episodes}: Reward={reward:.1f}, Steps={steps}")
    
    # Calcular estadísticas
    rewards = [r['reward'] for r in results]
    avg_reward = np.mean(rewards)
    max_reward = np.max(rewards)
    min_reward = np.min(rewards)
    
    print(f"\n📊 Estadísticas:")
    print(f"  Promedio: {avg_reward:.1f}")
    print(f"  Máximo: {max_reward:.1f}")
    print(f"  Mínimo: {min_reward:.1f}")
    
    return results

def mode_liga(checkpoint_dir, device, video_dir, user_email, test_episodes):
    """Modo Liga: Evaluar los 3 últimos modelos y guardar SOLO los 3 mejores episodios"""
    print("\n" + "="*70)
    print("🏆 MODO LIGA - Top 3 Episodios con Mejores Puntuaciones")
    print("="*70)
    
    checkpoints = get_checkpoint_files(checkpoint_dir)
    
    if len(checkpoints) == 0:
        print("❌ No se encontraron checkpoints")
        return
    
    # Tomar los últimos 3 checkpoints
    top_3_checkpoints = checkpoints[-3:] if len(checkpoints) >= 3 else checkpoints
    
    print(f"\n📦 Checkpoints a evaluar:")
    for num, _ in top_3_checkpoints:
        print(f"  • checkpoint_{num}.pth")
    
    # Evaluar todos los checkpoints
    all_results = []
    
    for num, path in top_3_checkpoints:
        checkpoint_results = evaluate_checkpoint(path, num, device, test_episodes)
        all_results.extend(checkpoint_results)
    
    if not all_results:
        print("❌ No se obtuvieron resultados")
        return
    
    # Ordenar TODOS los episodios por reward (de mayor a menor)
    all_results.sort(key=lambda x: x['reward'], reverse=True)
    
    # Tomar solo los 3 mejores
    top_3_episodes = all_results[:3]
    
    print("\n" + "="*70)
    print("🥇 TOP 3 MEJORES EPISODIOS:")
    print("="*70)
    
    for i, result in enumerate(top_3_episodes, 1):
        print(f"\n#{i} - Checkpoint {result['checkpoint_num']}, Episodio {result['episode']}")
        print(f"    Reward: {result['reward']:.1f}")
        print(f"    Steps: {result['steps']}")
    
    # Guardar solo los 3 mejores videos
    print("\n" + "="*70)
    print("💾 Guardando videos de los 3 mejores episodios...")
    print("="*70)
    
    for i, result in enumerate(top_3_episodes, 1):
        video_name = f"top{i}_checkpoint{result['checkpoint_num']}_reward{int(result['reward'])}_{user_email.split('@')[0]}.mp4"
        video_path = os.path.join(video_dir, video_name)
        
        print(f"\n🎬 Guardando Top #{i}...")
        save_video(result['frames'], video_path)
    
    print("\n" + "="*70)
    print("✅ Modo Liga completado!")
    print(f"Videos guardados en: {video_dir}")
    print("="*70)

def mode_single(checkpoint_num, checkpoint_dir, device, video_dir, user_email, test_episodes):
    """Modo Single: Evaluar UN modelo y guardar los 3 mejores episodios"""
    print("\n" + "="*70)
    print(f"🎯 MODO SINGLE - Checkpoint {checkpoint_num}")
    print("="*70)
    
    checkpoint_path = os.path.join(checkpoint_dir, f"checkpoint_{checkpoint_num}.pth")
    
    if not os.path.exists(checkpoint_path):
        print(f"❌ No se encontró el checkpoint")
        return
    
    # Evaluar el checkpoint
    results = evaluate_checkpoint(checkpoint_path, checkpoint_num, device, test_episodes)
    
    if not results:
        print("❌ No se obtuvieron resultados")
        return
    
    # Ordenar por reward
    results.sort(key=lambda x: x['reward'], reverse=True)
    
    # Tomar los 3 mejores
    top_3 = results[:3]
    
    print("\n" + "="*70)
    print("🥇 TOP 3 MEJORES EPISODIOS:")
    print("="*70)
    
    for i, result in enumerate(top_3, 1):
        print(f"\n#{i} - Episodio {result['episode']}")
        print(f"    Reward: {result['reward']:.1f}")
        print(f"    Steps: {result['steps']}")
    
    # Guardar videos
    print("\n" + "="*70)
    print("💾 Guardando videos...")
    print("="*70)
    
    for i, result in enumerate(top_3, 1):
        video_name = f"top{i}_checkpoint{checkpoint_num}_reward{int(result['reward'])}_{user_email.split('@')[0]}.mp4"
        video_path = os.path.join(video_dir, video_name)
        
        print(f"\n🎬 Guardando Top #{i}...")
        save_video(result['frames'], video_path)
    
    print("\n" + "="*70)
    print("✅ Modo Single completado!")
    print(f"Videos guardados en: {video_dir}")
    print("="*70)

# ========== Menú Interactivo ==========
def print_header():
    print("\n" + "="*70)
    print("     🎮 GENERADOR DE VIDEOS GALAXIAN - MEJORES EPISODIOS 🎮")
    print("="*70)

def show_available_checkpoints(checkpoint_dir):
    checkpoints = get_checkpoint_files(checkpoint_dir)
    
    if len(checkpoints) == 0:
        print("\n❌ No se encontraron checkpoints en:", checkpoint_dir)
        return []
    
    print(f"\n📁 Checkpoints disponibles ({len(checkpoints)} encontrados):")
    print("-" * 50)
    
    for i, (num, path) in enumerate(checkpoints[-10:], 1):
        print(f"  {i}. checkpoint_{num}.pth")
    
    if len(checkpoints) > 10:
        print(f"  ... y {len(checkpoints) - 10} más")
    
    print("-" * 50)
    
    if len(checkpoints) >= 3:
        print("\n🏆 Top 3 más recientes (para modo liga):")
        for num, _ in checkpoints[-3:]:
            print(f"  • checkpoint_{num}.pth")
    
    return checkpoints

def get_user_email():
    while True:
        email = input("\n📧 Ingresa tu correo electrónico: ").strip()
        
        if not email:
            print("⚠️  El correo no puede estar vacío")
            continue
        
        if '@' not in email:
            print("⚠️  Por favor ingresa un correo válido")
            continue
        
        return email

def get_mode_selection():
    print("\n" + "="*70)
    print("SELECCIONA EL MODO:")
    print("="*70)
    print("\n1️⃣  MODO LIGA")
    print("   → Evalúa los 3 checkpoints más recientes")
    print("   → Guarda SOLO los 3 MEJORES episodios de todos")
    print()
    print("2️⃣  MODO SINGLE")
    print("   → Evalúa UN checkpoint específico")
    print("   → Guarda los 3 MEJORES episodios de ese modelo")
    print()
    
    while True:
        choice = input("Selecciona una opción (1 o 2): ").strip()
        
        if choice == '1':
            return 'liga'
        elif choice == '2':
            return 'single'
        else:
            print("⚠️  Opción inválida. Por favor ingresa 1 o 2")

def get_checkpoint_selection(checkpoints):
    print("\n" + "="*70)
    print("SELECCIONA UN CHECKPOINT:")
    print("="*70)
    
    recent = checkpoints[-5:] if len(checkpoints) >= 5 else checkpoints
    print("\nCheckpoints recientes:")
    for i, (num, _) in enumerate(recent, 1):
        print(f"  {i}. checkpoint_{num}.pth")
    
    print("\nOpciones:")
    print("  • Ingresa el número del checkpoint (ej: 450000)")
    print("  • O ingresa el número de la lista (1-{})".format(len(recent)))
    
    while True:
        choice = input("\nTu selección: ").strip()
        
        if not choice:
            print("⚠️  Debes ingresar un valor")
            continue
        
        try:
            if choice.isdigit() and int(choice) <= len(recent):
                idx = int(choice) - 1
                if 0 <= idx < len(recent):
                    return recent[idx][0]
            
            checkpoint_num = int(choice)
            
            if any(num == checkpoint_num for num, _ in checkpoints):
                return checkpoint_num
            else:
                print(f"⚠️  El checkpoint {checkpoint_num} no existe")
        
        except ValueError:
            print("⚠️  Por favor ingresa un número válido")

def get_test_episodes():
    print("\n" + "="*70)
    default = CONFIG["test_episodes"]
    
    choice = input(f"¿Cuántos episodios de prueba por modelo? [default: {default}]: ").strip()
    
    if not choice:
        return default
    
    try:
        episodes = int(choice)
        if episodes <= 0:
            print(f"⚠️  Usando default: {default}")
            return default
        return episodes
    except ValueError:
        print(f"⚠️  Usando default: {default}")
        return default

def confirm_settings(email, mode, checkpoint_num=None, test_episodes=10):
    print("\n" + "="*70)
    print("CONFIRMA TU CONFIGURACIÓN:")
    print("="*70)
    print(f"📧 Email: {email}")
    print(f"🎮 Modo: {mode.upper()}")
    
    if mode == 'single':
        print(f"📦 Checkpoint: {checkpoint_num}")
    
    print(f"🎬 Episodios de prueba: {test_episodes}")
    print(f"💾 Se guardarán los 3 MEJORES episodios en: {CONFIG['video_dir']}")
    print(f"🖥️  Dispositivo: {CONFIG['device']}")
    print("="*70)
    
    while True:
        confirm = input("\n¿Continuar? (s/n): ").strip().lower()
        
        if confirm in ['s', 'si', 'yes', 'y']:
            return True
        elif confirm in ['n', 'no']:
            return False
        else:
            print("⚠️  Por favor responde 's' o 'n'")

def main():
    Path(CONFIG["video_dir"]).mkdir(parents=True, exist_ok=True)
    
    print_header()
    
    checkpoints = show_available_checkpoints(CONFIG["checkpoint_dir"])
    
    if len(checkpoints) == 0:
        print("\n❌ No se pueden generar videos sin checkpoints")
        return
    
    email = get_user_email()
    mode = get_mode_selection()
    test_episodes = get_test_episodes()
    
    checkpoint_num = None
    if mode == 'single':
        checkpoint_num = get_checkpoint_selection(checkpoints)
    
    CONFIG["test_episodes"] = test_episodes
    
    if not confirm_settings(email, mode, checkpoint_num, test_episodes):
        print("\n❌ Operación cancelada")
        return
    
    device = torch.device(CONFIG["device"])
    
    print("\n" + "="*70)
    print("🚀 INICIANDO EVALUACIÓN Y GENERACIÓN DE VIDEOS...")
    print("="*70)
    
    try:
        if mode == 'liga':
            mode_liga(CONFIG["checkpoint_dir"], device, CONFIG["video_dir"], email, test_episodes)
        else:
            mode_single(checkpoint_num, CONFIG["checkpoint_dir"], device, CONFIG["video_dir"], email, test_episodes)
        
        print("\n" + "="*70)
        print("🎉 ¡PROCESO COMPLETADO!")
        print("="*70)
        print(f"\n📁 Videos guardados en: {CONFIG['video_dir']}")
        
    except KeyboardInterrupt:
        print("\n\n⚠️  Proceso interrumpido")
    except Exception as e:
        print(f"\n\n❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()