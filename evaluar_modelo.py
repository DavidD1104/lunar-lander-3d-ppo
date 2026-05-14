# -*- coding: utf-8 -*-
"""
Evaluación del modelo PPO entrenado para alunizaje 3D

Script independiente que carga el modelo guardado (ppo_lunar3d.zip)
y ejecuta 3 episodios de evaluación con gráficas y animación 3D.
No requiere reentrenar.

Las gráficas generadas por este script son las que empiezan por eval_...
Permite evaluar múltiples veces el modelo sobre puntos aleatorios.

Uso: python evaluar_modelo.py
Requisito: tener ppo_lunar3d.zip en el mismo directorio
"""
import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from gymnasium import spaces
from stable_baselines3 import PPO
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import os
import warnings
warnings.filterwarnings('ignore')
os.makedirs('img', exist_ok=True)

# =====================================================================
# 1. DEFINICION DEL ENTORNO (necesaria para que PPO.load funcione)
# =====================================================================
class LunarLander3DDiscreto(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(self, render_mode=None):
        super().__init__()
        self.render_mode = render_mode
        self.observation_space = spaces.Box(low=-20, high=20, shape=(6,), dtype=np.float32)
        self.action_space = spaces.Discrete(7)
        self.gravity = -0.02
        self.thrust_xy = 0.04
        self.thrust_z = 0.08
        self.target_radius = 1.0
        self.max_steps = 400
        self.current_step = 0
        self.prev_shaping = None

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.state = np.array([
            self.np_random.uniform(-4, 4),
            self.np_random.uniform(-4, 4),
            10.0, 0.0, 0.0, 0.0
        ], dtype=np.float32)
        self.wind = self.np_random.uniform(-0.008, 0.008, size=2)
        self.current_step = 0
        self.prev_shaping = None
        return self.state, {}

    def step(self, action):
        x, y, z, vx, vy, vz = self.state
        ax, ay, az = self.wind[0], self.wind[1], self.gravity
        fired = False

        if action == 1:
            ax += self.thrust_xy; fired = True
        elif action == 2:
            ax -= self.thrust_xy; fired = True
        elif action == 3:
            ay += self.thrust_xy; fired = True
        elif action == 4:
            ay -= self.thrust_xy; fired = True
        elif action == 5:
            az += self.thrust_z; fired = True
        elif action == 6:
            az -= self.thrust_z; fired = True

        vx += ax; vy += ay; vz += az
        x += vx; y += vy; z += vz

        self.state = np.array([
            np.clip(x, -20, 20), np.clip(y, -20, 20), np.clip(z, -1, 20),
            np.clip(vx, -20, 20), np.clip(vy, -20, 20), np.clip(vz, -20, 20)
        ], dtype=np.float32)

        x, y, z, vx, vy, vz = self.state
        self.current_step += 1

        terminated = False
        truncated = False
        landed = z <= 0.0
        out_of_bounds = abs(x) > 15 or abs(y) > 15
        if self.current_step >= self.max_steps:
            truncated = True
        if landed or out_of_bounds:
            terminated = True

        dist_xy = np.sqrt(x**2 + y**2)
        dist_total = np.sqrt(x**2 + y**2 + z**2)
        speed = np.sqrt(vx**2 + vy**2 + vz**2)
        shaping = -100 * dist_total - 100 * speed

        if self.prev_shaping is not None:
            reward = shaping - self.prev_shaping
        else:
            reward = 0.0
        self.prev_shaping = shaping

        if fired:
            reward -= 0.3

        if z < 5.0:
            reward -= 8.0 * abs(vz) * (1.0 - z / 5.0)

        if terminated:
            if landed:
                in_zone = abs(x) <= self.target_radius and abs(y) <= self.target_radius
                impact_speed = speed
                if in_zone and impact_speed < 0.2:
                    reward += 300.0
                elif in_zone and impact_speed < 0.4:
                    reward += 150.0
                elif in_zone:
                    reward += 30.0
                else:
                    reward -= 100.0
                if in_zone:
                    bonus = max(0.0, 400.0 * (1.0 - impact_speed / 1.0))
                    reward += bonus
            elif out_of_bounds:
                reward -= 200.0
        if truncated:
            reward -= 50.0

        return self.state, reward, terminated, truncated, {}


# =====================================================================
# 2. CARGAR MODELO ENTRENADO
# =====================================================================
print("=" * 60)
print("  EVALUACION - ALUNIZAJE 3D CON PPO")
print("=" * 60)

MODEL_PATH = "ppo_lunar3d.zip"
if not os.path.exists(MODEL_PATH):
    print(f"\n  ERROR: No se encuentra '{MODEL_PATH}'")
    print("  Ejecuta primero aterrizaje.py para entrenar el modelo.")
    exit(1)

print(f"\n[1] Cargando modelo desde '{MODEL_PATH}'...")
model = PPO.load(MODEL_PATH)
print("    Modelo cargado correctamente.")

# =====================================================================
# 3. SIMULAR 3 EPISODIOS
# =====================================================================
print("\n[2] Simulando 3 episodios de evaluacion...\n")

N_EPISODIOS = 3
eval_env = LunarLander3DDiscreto()
trajectories = []
actions_log = []   # Registrar acciones para analisis
results = []

for ep in range(N_EPISODIOS):
    obs, _ = eval_env.reset()  # Sin seed: episodios aleatorios cada ejecucion
    trajectory = [obs.copy()]
    ep_actions = []
    total_reward = 0
    done = False

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, _ = eval_env.step(action)
        trajectory.append(obs.copy())
        ep_actions.append(int(action))
        total_reward += reward
        done = terminated or truncated

    trajectory = np.array(trajectory)
    trajectories.append(trajectory)
    actions_log.append(ep_actions)

    # Clasificar resultado
    x_f, y_f, z_f = trajectory[-1, 0], trajectory[-1, 1], trajectory[-1, 2]
    speed_f = np.sqrt(trajectory[-1, 3]**2 + trajectory[-1, 4]**2 + trajectory[-1, 5]**2)
    in_zone = abs(x_f) <= 1.0 and abs(y_f) <= 1.0
    landed = z_f <= 0.0

    if landed and in_zone and speed_f < 0.5:
        resultado = "ATERRIZAJE PERFECTO"
    elif landed and in_zone and speed_f < 1.0:
        resultado = "ATERRIZAJE EN ZONA (suave)"
    elif landed and in_zone:
        resultado = "ATERRIZAJE EN ZONA (fuerte)"
    elif landed:
        resultado = "ATERRIZO FUERA DE ZONA"
    else:
        resultado = "NO ATERRIZO (timeout/fuera)"

    results.append(resultado)
    print(f"  Episodio {ep+1}:")
    print(f"    Recompensa total: {total_reward:.1f}")
    print(f"    Pasos:            {len(trajectory)-1}")
    print(f"    Posicion final:   ({x_f:.3f}, {y_f:.3f}, {z_f:.3f})")
    print(f"    Velocidad final:  {speed_f:.3f}")
    print(f"    Resultado:        {resultado}\n")

# =====================================================================
# 4. GRAFICA: TRAYECTORIAS 3D ESTATICAS
# =====================================================================
print("[3] Generando graficas...")

colores_ep = ['steelblue', 'tomato', 'forestgreen']
fig = plt.figure(figsize=(18, 6))

for i, traj in enumerate(trajectories):
    ax = fig.add_subplot(1, 3, i+1, projection='3d')

    # Zona de aterrizaje
    r = 1.0
    vertices = [[-r, -r, 0], [r, -r, 0], [r, r, 0], [-r, r, 0]]
    zona = Poly3DCollection([vertices], alpha=0.4, facecolor='red', edgecolor='red')
    ax.add_collection3d(zona)

    # Trayectoria coloreada por progreso temporal
    xs, ys, zs = traj[:, 0], traj[:, 1], traj[:, 2]
    colors = plt.cm.viridis(np.linspace(0, 1, len(xs)))
    for j in range(len(xs) - 1):
        ax.plot(xs[j:j+2], ys[j:j+2], zs[j:j+2], color=colors[j], lw=1.5)

    ax.scatter(*traj[0, :3], color='green', s=80, marker='^', label='Inicio', zorder=5)
    ax.scatter(*traj[-1, :3], color='red', s=80, marker='v', label='Fin', zorder=5)
    ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
    ax.set_title(f'Episodio {i+1}\n{results[i]}', fontsize=11, fontweight='bold')
    ax.legend(fontsize=8)
    ax.set_xlim(-6, 6); ax.set_ylim(-6, 6); ax.set_zlim(0, 12)

plt.suptitle('Trayectorias 3D - Evaluacion', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('img/eval_trayectorias_3d.png', dpi=150, bbox_inches='tight')
plt.close()
print("    Guardada: 'eval_trayectorias_3d.png'")

# =====================================================================
# 5. GRAFICA: EVOLUCION TEMPORAL
# =====================================================================
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
labels_pos = ['X', 'Y', 'Z']
labels_vel = ['Vx', 'Vy', 'Vz']

for i, traj in enumerate(trajectories):
    pasos = range(len(traj))
    for j in range(3):
        axes[0, j].plot(pasos, traj[:, j], color=colores_ep[i],
                       lw=1.5, label=f'Ep. {i+1}', alpha=0.8)
        axes[1, j].plot(pasos, traj[:, j+3], color=colores_ep[i],
                       lw=1.5, label=f'Ep. {i+1}', alpha=0.8)

for j in range(3):
    axes[0, j].set_title(f'Posicion {labels_pos[j]}', fontsize=12, fontweight='bold')
    axes[0, j].set_xlabel('Paso'); axes[0, j].set_ylabel(labels_pos[j])
    axes[0, j].legend(fontsize=9); axes[0, j].grid(True, linestyle='--', alpha=0.4)
    if j < 2:
        axes[0, j].axhline(1.0, color='red', ls=':', lw=1, alpha=0.5)
        axes[0, j].axhline(-1.0, color='red', ls=':', lw=1, alpha=0.5)
    else:
        axes[0, j].axhline(0.0, color='red', ls=':', lw=1, alpha=0.5)

    axes[1, j].set_title(f'Velocidad {labels_vel[j]}', fontsize=12, fontweight='bold')
    axes[1, j].set_xlabel('Paso'); axes[1, j].set_ylabel(labels_vel[j])
    axes[1, j].legend(fontsize=9); axes[1, j].grid(True, linestyle='--', alpha=0.4)
    axes[1, j].axhline(0.0, color='gray', ls=':', lw=1, alpha=0.5)

plt.suptitle('Evolucion temporal - Evaluacion', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('img/eval_evolucion_temporal.png', dpi=150, bbox_inches='tight')
plt.close()
print("    Guardada: 'eval_evolucion_temporal.png'")

# =====================================================================
# 6. GRAFICA: DISTRIBUCION DE ACCIONES
# =====================================================================
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
action_names = ['Nada', '+X', '-X', '+Y', '-Y', '+Z', '-Z']

for i, actions in enumerate(actions_log):
    counts = [actions.count(a) for a in range(7)]
    bars = axes[i].bar(action_names, counts, color=colores_ep[i], alpha=0.8, edgecolor='white')
    axes[i].set_title(f'Episodio {i+1} ({len(actions)} pasos)', fontsize=12, fontweight='bold')
    axes[i].set_ylabel('Veces usada')
    axes[i].grid(True, linestyle='--', alpha=0.3, axis='y')
    for bar, count in zip(bars, counts):
        if count > 0:
            axes[i].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                        str(count), ha='center', fontsize=9)

plt.suptitle('Distribucion de acciones por episodio', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('img/eval_acciones.png', dpi=150, bbox_inches='tight')
plt.close()
print("    Guardada: 'eval_acciones.png'")

# =====================================================================
# 7. ANIMACION 3D (FuncAnimation, 3 episodios, repetitiva)
# =====================================================================
print("\n[4] Generando animacion 3D...")

fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')

# Animacion solo con los 3 primeros episodios (como pide el enunciado)
traj_anim = trajectories[:3]
colores_anim = ['steelblue', 'tomato', 'forestgreen']
max_len = max(len(t) for t in traj_anim)

lines = []
points = []
for i, color in enumerate(colores_anim):
    line, = ax.plot([], [], [], color=color, lw=1.5, alpha=0.7, label=f'Episodio {i+1}')
    point, = ax.plot([], [], [], 'o', color=color, ms=8)
    lines.append(line)
    points.append(point)

# Zona de aterrizaje
r = 1.0
vertices = [[-r, -r, 0], [r, -r, 0], [r, r, 0], [-r, r, 0]]
zona = Poly3DCollection([vertices], alpha=0.3, facecolor='red', edgecolor='red')
ax.add_collection3d(zona)

ax.set_xlim(-6, 6); ax.set_ylim(-6, 6); ax.set_zlim(0, 12)
ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
ax.set_title('Animacion 3D - Alunizaje PPO', fontsize=14, fontweight='bold')
ax.legend(fontsize=10, loc='upper left')

def init():
    for line in lines:
        line.set_data([], []); line.set_3d_properties([])
    for point in points:
        point.set_data([], []); point.set_3d_properties([])
    return lines + points

def update(frame):
    for i, traj in enumerate(traj_anim):
        idx = min(frame, len(traj) - 1)
        lines[i].set_data(traj[:idx+1, 0], traj[:idx+1, 1])
        lines[i].set_3d_properties(traj[:idx+1, 2])
        points[i].set_data([traj[idx, 0]], [traj[idx, 1]])
        points[i].set_3d_properties([traj[idx, 2]])
    return lines + points

anim = FuncAnimation(fig, update, init_func=init,
                     frames=max_len, interval=30, blit=False, repeat=True)

anim.save('img/eval_animacion_3d.gif', writer='pillow', fps=30)
plt.close()
print("    Guardada: 'eval_animacion_3d.gif'")

# =====================================================================
# 8. RESUMEN
# =====================================================================
print("\n" + "=" * 60)
print("  RESUMEN DE EVALUACION")
print("=" * 60)
for i in range(N_EPISODIOS):
    print(f"  Episodio {i+1}: {results[i]}")
print(f"\n  Graficas generadas:")
print(f"    - eval_trayectorias_3d.png")
print(f"    - eval_evolucion_temporal.png")
print(f"    - eval_acciones.png")
print(f"    - eval_animacion_3d.gif")
print("=" * 60)
