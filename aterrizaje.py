# -*- coding: utf-8 -*-
"""
Control nave espacial - Alunizaje 3D con PPO

Ejercicio de Aprendizaje por Refuerzo: entrenar un agente PPO para aterrizar
un modulo espacial en 3D sobre una zona objetivo, compensando viento lateral
estocastico y gestionando combustible limitado.

Modelo elegido: PPO (Proximal Policy Optimization)
- Espacio de accion discreto (7 acciones) -> PPO lo soporta nativamente
- Estable y robusto, requiere menos ajuste de hiperparametros que DQN
- Alternativa descartada: DQN seria viable pero PPO converge mejor en
  entornos con reward shaping denso como este

@author: David Domingo Hermoso 

"""
import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import os
import warnings
warnings.filterwarnings('ignore')
os.makedirs('img', exist_ok=True)

# =====================================================================
# 1. DEFINICION DEL ENTORNO (FISICA Y REGLAS DEL JUEGO)
# =====================================================================
class LunarLander3DDiscreto(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(self, render_mode=None):
        super().__init__()
        self.render_mode = render_mode

        # Observacion: [x, y, z, vx, vy, vz] en rango [-20, 20]
        self.observation_space = spaces.Box(
            low=-20, high=20, shape=(6,), dtype=np.float32
        )

        # 7 acciones discretas:
        # 0: Nada, 1: +X, 2: -X, 3: +Y, 4: -Y, 5: +Z (frenar caida), 6: -Z
        self.action_space = spaces.Discrete(7)

        # --- Parametros fisicos ---
        self.gravity = -0.02       # Aceleracion gravitatoria (eje Z)
        self.thrust_xy = 0.04      # Potencia motores laterales
        self.thrust_z = 0.08       # Potencia motor principal (> |gravity| para poder subir)

        # --- Parametros de evaluacion ---
        self.target_radius = 1.0   # Zona de aterrizaje: cuadrado [-1, 1] en X e Y
        self.max_steps = 400       # Maximo de pasos por episodio

        self.current_step = 0
        self.prev_shaping = None

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # Posicion inicial: x,y aleatorios en [-4, 4], z=10, velocidades=0
        self.state = np.array([
            self.np_random.uniform(-4, 4),
            self.np_random.uniform(-4, 4),
            10.0, 0.0, 0.0, 0.0
        ], dtype=np.float32)

        # Viento lateral constante durante el episodio (afecta a vx, vy)
        self.wind = self.np_random.uniform(-0.008, 0.008, size=2)

        self.current_step = 0
        self.prev_shaping = None
        return self.state, {}

    def step(self, action):
        """
        Aplica las leyes de Newton para actualizar el estado de la nave,
        calcula la recompensa (reward shaping denso) y determina si el
        episodio ha terminado.
        """
        x, y, z, vx, vy, vz = self.state

        # ---------------------------------------------------------------
        # FISICA: Aplicar aceleraciones segun la accion elegida
        # ---------------------------------------------------------------
        # Aceleracion base: gravedad en Z + viento en X,Y
        ax, ay, az = self.wind[0], self.wind[1], self.gravity

        # Según la accion, se añade empuje del motor correspondiente
        fired = False  # Para saber si se gasto combustible
        if action == 1:    # Propulsor +X
            ax += self.thrust_xy
            fired = True
        elif action == 2:  # Propulsor -X
            ax -= self.thrust_xy
            fired = True
        elif action == 3:  # Propulsor +Y
            ay += self.thrust_xy
            fired = True
        elif action == 4:  # Propulsor -Y
            ay -= self.thrust_xy
            fired = True
        elif action == 5:  # Propulsor +Z (frenar caida / subir)
            az += self.thrust_z
            fired = True
        elif action == 6:  # Propulsor -Z (empujar hacia abajo)
            az -= self.thrust_z
            fired = True
        # action == 0: no hacer nada

        # Actualizar velocidades (Newton: v = v + a*dt, con dt=1)
        vx += ax
        vy += ay
        vz += az

        # Actualizar posiciones (cinematica: pos = pos + v*dt)
        x += vx
        y += vy
        z += vz

        # Clipear (restringir) posición para mantenerla dentro del observation_space
        # z se clipea a mínimo -1, ya que el suelo es sólido y la nave no puede traspasarlo
        # Se usa -1 en vez de 0 para tener algo de margen,
        # ya que con 0 el sistema no conseguía aterrizar bien
        self.state = np.array([
            np.clip(x, -20, 20),
            np.clip(y, -20, 20),
            np.clip(z, -1, 20),
            np.clip(vx, -20, 20),
            np.clip(vy, -20, 20),
            np.clip(vz, -20, 20)
        ], dtype=np.float32)

        x, y, z, vx, vy, vz = self.state
        self.current_step += 1

        # ---------------------------------------------------------------
        # CONDICIONES DE FINALIZACIÓN
        # ---------------------------------------------------------------
        terminated = False
        truncated = False

        # Si la nave ha tocado el suelo (z <= 0)
        landed = z <= 0.0

        # Se ha salido de los límites laterales
        out_of_bounds = abs(x) > 15 or abs(y) > 15

        # Se han agotado los pasos
        if self.current_step >= self.max_steps:
            truncated = True

        # La nave ha tocado el suelo o se ha salido de los límites
        if landed or out_of_bounds:
            terminated = True

        # ---------------------------------------------------------------
        # REWARD SHAPING DENSO

        # Basado en el enfoque de LunarLander, se utiliza una recompensa diferencial
        # en la cual se premia la mejora respecto al paso anterior (potential-based)
        # ---------------------------------------------------------------

        # Distancia horizontal al centro de la zona de aterrizaje (0, 0)
        # En este caso se ha optado por no usarla pero se podría incluir como
        # condición adicional
        dist_xy = np.sqrt(x**2 + y**2)
        # Distancia total al punto de aterrizaje (0, 0, 0)
        dist_total = np.sqrt(x**2 + y**2 + z**2)
        # Velocidad total
        speed = np.sqrt(vx**2 + vy**2 + vz**2)

        # Función de potencial basada en distancia y velocidad.
        # Se busca que la recompensa sea lo menos negativa posible,
        # es decir, la menor distancia y velocidad
        # Se ha probado a utilizar la distancia horizontal y vertical por separado,
        # con el mismo objetivo que las recompensas relacionadas con la velocidad 
        # de llegada al objetivo. No obstante, puede resultar redundante y el resultado
        # no era mejor que usando la distancia total.
        shaping = -100 * dist_total - 100 * speed

        # Recompensa diferencial: mejora respecto al paso anterior
        if self.prev_shaping is not None:
            reward = shaping - self.prev_shaping
        else:
            reward = 0.0
        self.prev_shaping = shaping # Se actualiza el valor para el siguiente paso

        # Penalización por uso de combustible (evita disparar motores sin necesidad)
        # Resulta algo baja respecto al resto de recompensas
        # Se podría ajustar según necesidades
        if fired:
            reward -= 0.3

        # Se ha añadido una penalización progresiva por ir a una velocidad
        # elevada cerca del suelo, debido a que la nave tendía a llegar a velocidades
        # elevadas.
        # Cuanto más cerca de z = 0 y más rapido, mayor es la penalizacion, obligando
        # a frenar cerca del objetivo
        # Factor (1 - z/5): a z=0 penaliza al 100%, a z=5 ya no penaliza
        if z < 5.0:
            reward -= 8.0 * abs(vz) * (1.0 - z / 5.0)

        # ---------------------------------------------------------------
        # RECOMPENSAS/PENALIZACIONES TERMINALES
        # ---------------------------------------------------------------
        if terminated:
            if landed:
                in_zone = abs(x) <= self.target_radius and abs(y) <= self.target_radius
                impact_speed = speed

                # Recompensas escalonadas según la calidad del aterrizaje
                if in_zone and impact_speed < 0.2:
                    reward += 300.0   # Aterrizaje perfecto
                    # En posteriores iteraciones se podría ajustar más la velocidad de impacto
                    # y la recompensa obtenida por ello con el fin de seguir ajustando la 
                    # problemática con el aterrizaje.
                elif in_zone and impact_speed < 0.4:
                    reward += 150.0   # Aterrizaje bueno pero a velocidad mayor
                elif in_zone:
                    reward += 30.0    # Aterrizaje en zona pero con impacto fuerte
                else:
                    reward -= 100.0   # Fuera de la zona

                # Bonus continuo adicional: siempre compensa frenar más
                # Al igual que la penalización progresiva, incentiva que la velocidad
                # sea lo menor posible al acercarse al objetivo
                # vel=0 -> +400, vel=0.5 -> +200, vel>=1.0 -> +0
                if in_zone:
                    bonus = max(0.0, 400.0 * (1.0 - impact_speed / 1.0))
                    reward += bonus

            elif out_of_bounds:
                # Penaliza por salir de los límites laterales
                reward -= 200.0

        if truncated:
            # Timeout: penalizar por no haber aterrizado
            reward -= 50.0

        return self.state, reward, terminated, truncated, {}


# =====================================================================
# 2. CALLBACK PARA REGISTRAR RECOMPENSAS DURANTE EL ENTRENAMIENTO
# =====================================================================
class RewardLoggerCallback(BaseCallback):
    """
    Registra la recompensa media por episodio para poder graficar
    la curva de aprendizaje del agente.
    """
    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.episode_rewards = []
        self.current_rewards = []

    def _on_step(self):
        # Acumular recompensas del episodio actual
        # infos contiene datos de cada entorno paralelo
        for info in self.locals.get("infos", []):
            if "episode" in info:
                self.episode_rewards.append(info["episode"]["r"])
        return True


# =====================================================================
# 3. ENTRENAMIENTO DEL AGENTE CON PPO
# =====================================================================
print("=" * 60)
print("  ALUNIZAJE 3D CON PPO (Stable-Baselines3)")
print("=" * 60)

# Crear entorno con Monitor para registrar recompensas por episodio
from stable_baselines3.common.monitor import Monitor
env = Monitor(LunarLander3DDiscreto())

# Configuracion del agente PPO
# - MlpPolicy: red neuronal MLP (perceptron multicapa), adecuada para
#   observaciones vectoriales (no imagenes)
# - learning_rate: tasa de aprendizaje del optimizador Adam
# - n_steps: pasos antes de cada actualizacion de politica
# - batch_size: tamano de minibatch para SGD
# - n_epochs: pasadas sobre los datos recolectados por actualizacion
# - gamma: factor de descuento (0.99 = valora recompensas futuras)
# - gae_lambda: para calculo de ventajas generalizado (GAE)
# - clip_range: limite de cambio de politica (clave de PPO)
# - ent_coef: coeficiente de entropia (fomenta exploracion)

print("\n[1] Configurando agente PPO...")

# Definición del modelo
model = PPO(
    "MlpPolicy",
    env,
    verbose=1,
    learning_rate=3e-4,
    n_steps=2048,
    batch_size=64,
    n_epochs=10, 
    gamma=0.99,
    gae_lambda=0.95,
    clip_range=0.2,
    ent_coef=0.01,
    policy_kwargs=dict(net_arch=[64, 64])  # 2 capas ocultas de 64 neuronas
)

# Entrenar el agente
TOTAL_TIMESTEPS = 500_000 
print(f"\n[2] Entrenando durante {TOTAL_TIMESTEPS} pasos...")
print("    (esto puede tardar unos minutos)\n")

callback = RewardLoggerCallback()
# Se entrena el modelo durante los pasos definidos 
# y en función del callback de las recompensas
model.learn(total_timesteps=TOTAL_TIMESTEPS, callback=callback)

# Guardar modelo entrenado como .zip
model.save("ppo_lunar3d")
print("\n[3] Modelo guardado en 'ppo_lunar3d.zip'")


# =====================================================================
# 4. GRAFICA 1: CURVA DE APRENDIZAJE (RECOMPENSA POR EPISODIO)
# =====================================================================
print("\n[4] Generando grafica de entrenamiento...")

# Extraer recompensas del Monitor
episode_rewards = env.get_episode_rewards()
episode_lengths = env.get_episode_lengths()

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Recompensa por episodio con media movil
ax = axes[0]
ax.plot(episode_rewards, alpha=0.3, color='steelblue', label='Recompensa por episodio')
# Media movil de 50 episodios para ver tendencia
if len(episode_rewards) >= 50:
    window = 50
    media_movil = np.convolve(episode_rewards, np.ones(window)/window, mode='valid')
    ax.plot(range(window-1, len(episode_rewards)), media_movil,
            color='tomato', lw=2, label=f'Media movil ({window} ep.)')
ax.set_title('Curva de aprendizaje - Recompensa', fontsize=13, fontweight='bold')
ax.set_xlabel('Episodio')
ax.set_ylabel('Recompensa total')
ax.legend(fontsize=10)
ax.grid(True, linestyle='--', alpha=0.5)

# Duracion de episodios
ax = axes[1]
ax.plot(episode_lengths, alpha=0.3, color='steelblue', label='Duracion por episodio')
if len(episode_lengths) >= 50:
    media_movil_l = np.convolve(episode_lengths, np.ones(window)/window, mode='valid')
    ax.plot(range(window-1, len(episode_lengths)), media_movil_l,
            color='tomato', lw=2, label=f'Media movil ({window} ep.)')
ax.set_title('Duracion de episodios', fontsize=13, fontweight='bold')
ax.set_xlabel('Episodio')
ax.set_ylabel('Pasos')
ax.legend(fontsize=10)
ax.grid(True, linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig('img/entrenamiento_ppo.png', dpi=150, bbox_inches='tight')
plt.close()
print("    Guardada: 'entrenamiento_ppo.png'")


# =====================================================================
# 5. EVALUACIÓN: SIMULAR 3 EPISODIOS Y REGISTRAR TRAYECTORIAS
# =====================================================================
print("\n[5] Simulando 3 episodios de evaluacion...")

eval_env = LunarLander3DDiscreto()
trajectories = []  # Lista de trayectorias (una por episodio)
results = []       # Resultados de cada episodio

for ep in range(3):
    obs, _ = eval_env.reset(seed=42 + ep) # Episodios fijos para que sean reproducibles
    # En el script de evaluar_modelo.py se emplean puntos de origen 
    # aleatorios para evaluarlo
    trajectory = [obs.copy()]
    total_reward = 0
    done = False

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, _ = eval_env.step(action)
        trajectory.append(obs.copy())
        total_reward += reward
        done = terminated or truncated

    trajectory = np.array(trajectory)
    trajectories.append(trajectory)

    # Determinar resultado del episodio
    final_pos = trajectory[-1]
    x_f, y_f, z_f = final_pos[0], final_pos[1], final_pos[2]
    speed_f = np.sqrt(final_pos[3]**2 + final_pos[4]**2 + final_pos[5]**2)
    in_zone = abs(x_f) <= 1.0 and abs(y_f) <= 1.0
    landed = z_f <= 0.0

    if landed and in_zone and speed_f < 0.5:
        resultado = "ATERRIZAJE PERFECTO"
    elif landed and in_zone:
        resultado = "ATERRIZAJE EN ZONA"
    elif landed:
        resultado = "ATERRIZO FUERA DE ZONA"
    else:
        resultado = "NO ATERRIZO (timeout/fuera)"

    results.append(resultado)
    print(f"    Episodio {ep+1}: Recompensa={total_reward:.1f}, "
          f"Pasos={len(trajectory)-1}, Pos final=({x_f:.2f}, {y_f:.2f}, {z_f:.2f}), "
          f"Vel={speed_f:.3f} -> {resultado}")


# =====================================================================
# 6. GRAFICA 2: TRAYECTORIAS 3D ESTATICAS (una por episodio)
# =====================================================================
print("\n[6] Generando grafica de trayectorias 3D...")

fig = plt.figure(figsize=(18, 6))

for i, traj in enumerate(trajectories):
    ax = fig.add_subplot(1, 3, i+1, projection='3d')

    # Dibujar zona de aterrizaje (cuadrado rojo en z=0)
    r = 1.0
    vertices = [[-r, -r, 0], [r, -r, 0], [r, r, 0], [-r, r, 0]]
    zona = Poly3DCollection([vertices], alpha=0.4, facecolor='red', edgecolor='red')
    ax.add_collection3d(zona)

    # Dibujar trayectoria coloreada por altura
    xs, ys, zs = traj[:, 0], traj[:, 1], traj[:, 2]
    colors = plt.cm.viridis(np.linspace(0, 1, len(xs)))
    for j in range(len(xs) - 1):
        ax.plot(xs[j:j+2], ys[j:j+2], zs[j:j+2], color=colors[j], lw=1.5)

    # Marcar inicio y fin
    ax.scatter(*traj[0, :3], color='green', s=80, marker='^', label='Inicio', zorder=5)
    ax.scatter(*traj[-1, :3], color='red', s=80, marker='v', label='Fin', zorder=5)

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title(f'Episodio {i+1}\n{results[i]}', fontsize=11, fontweight='bold')
    ax.legend(fontsize=8)
    ax.set_xlim(-6, 6)
    ax.set_ylim(-6, 6)
    ax.set_zlim(0, 12)

plt.suptitle('Trayectorias 3D del agente PPO', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('img/trayectorias_3d.png', dpi=150, bbox_inches='tight')
plt.close()
print("    Guardada: 'trayectorias_3d.png'")


# =====================================================================
# 7. GRAFICA 3: EVOLUCION TEMPORAL DE POSICION Y VELOCIDAD
# =====================================================================
print("\n[7] Generando graficas de evolucion temporal...")

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
labels_pos = ['X', 'Y', 'Z']
labels_vel = ['Vx', 'Vy', 'Vz']
colores_ep = ['steelblue', 'tomato', 'forestgreen']

for i, traj in enumerate(trajectories):
    pasos = range(len(traj))
    # Posiciones
    for j in range(3):
        axes[0, j].plot(pasos, traj[:, j], color=colores_ep[i],
                       lw=1.5, label=f'Ep. {i+1}', alpha=0.8)
    # Velocidades
    for j in range(3):
        axes[1, j].plot(pasos, traj[:, j+3], color=colores_ep[i],
                       lw=1.5, label=f'Ep. {i+1}', alpha=0.8)

for j in range(3):
    axes[0, j].set_title(f'Posicion {labels_pos[j]}', fontsize=12, fontweight='bold')
    axes[0, j].set_xlabel('Paso')
    axes[0, j].set_ylabel(labels_pos[j])
    axes[0, j].legend(fontsize=9)
    axes[0, j].grid(True, linestyle='--', alpha=0.4)
    if j < 2:  # X e Y: marcar zona de aterrizaje
        axes[0, j].axhline(1.0, color='red', ls=':', lw=1, alpha=0.5)
        axes[0, j].axhline(-1.0, color='red', ls=':', lw=1, alpha=0.5)
    else:  # Z: marcar suelo
        axes[0, j].axhline(0.0, color='red', ls=':', lw=1, alpha=0.5)

    axes[1, j].set_title(f'Velocidad {labels_vel[j]}', fontsize=12, fontweight='bold')
    axes[1, j].set_xlabel('Paso')
    axes[1, j].set_ylabel(labels_vel[j])
    axes[1, j].legend(fontsize=9)
    axes[1, j].grid(True, linestyle='--', alpha=0.4)
    axes[1, j].axhline(0.0, color='gray', ls=':', lw=1, alpha=0.5)

plt.suptitle('Evolucion temporal - Posicion y Velocidad', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('img/evolucion_temporal.png', dpi=150, bbox_inches='tight')
plt.close()
print("    Guardada: 'evolucion_temporal.png'")


# =====================================================================
# 8. ANIMACION 3D DE LOS 3 EPISODIOS (FuncAnimation)
# =====================================================================
print("\n[8] Generando animacion 3D...")

fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')

# Longitud maxima de trayectoria para sincronizar las 3
max_len = max(len(t) for t in trajectories)

# Elementos graficos que se actualizaran en cada frame
lines = []
points = []
for i, color in enumerate(colores_ep):
    line, = ax.plot([], [], [], color=color, lw=1.5, alpha=0.7, label=f'Episodio {i+1}')
    point, = ax.plot([], [], [], 'o', color=color, ms=8)
    lines.append(line)
    points.append(point)

# Zona de aterrizaje
r = 1.0
vertices = [[-r, -r, 0], [r, -r, 0], [r, r, 0], [-r, r, 0]]
zona = Poly3DCollection([vertices], alpha=0.3, facecolor='red', edgecolor='red')
ax.add_collection3d(zona)

ax.set_xlim(-6, 6)
ax.set_ylim(-6, 6)
ax.set_zlim(0, 12)
ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.set_zlabel('Z')
ax.set_title('Animacion 3D - Alunizaje PPO', fontsize=14, fontweight='bold')
ax.legend(fontsize=10, loc='upper left')

def init():
    for line in lines:
        line.set_data([], [])
        line.set_3d_properties([])
    for point in points:
        point.set_data([], [])
        point.set_3d_properties([])
    return lines + points

def update(frame):
    for i, traj in enumerate(trajectories):
        # Indice actual (si el episodio ya termino, quedarse en el ultimo punto)
        idx = min(frame, len(traj) - 1)

        # Dibujar estela (trayectoria hasta el frame actual)
        lines[i].set_data(traj[:idx+1, 0], traj[:idx+1, 1])
        lines[i].set_3d_properties(traj[:idx+1, 2])

        # Dibujar posicion actual de la nave
        points[i].set_data([traj[idx, 0]], [traj[idx, 1]])
        points[i].set_3d_properties([traj[idx, 2]])

    return lines + points

# Crear animacion con repeticion infinita
anim = FuncAnimation(fig, update, init_func=init,
                     frames=max_len, interval=30, blit=False, repeat=True)

# Guardar como GIF
anim.save('img/animacion_3d.gif', writer='pillow', fps=30)
plt.close()
print("    Guardada: 'animacion_3d.gif'")


# =====================================================================
# 9. RESUMEN FINAL
# =====================================================================
print("\n" + "=" * 60)
print("  RESUMEN")
print("=" * 60)
print(f"  Algoritmo:        PPO (Proximal Policy Optimization)")
print(f"  Pasos entrenados: {TOTAL_TIMESTEPS}")
print(f"  Episodios train:  {len(episode_rewards)}")
if len(episode_rewards) > 50:
    print(f"  Recompensa media (ultimos 50): {np.mean(episode_rewards[-50:]):.1f}")
print(f"\n  Resultados de evaluacion:")
for i in range(3):
    print(f"    Episodio {i+1}: {results[i]}")
print(f"\n  Graficas generadas:")
print(f"    - entrenamiento_ppo.png  (curva de aprendizaje)")
print(f"    - trayectorias_3d.png    (trayectorias estaticas)")
print(f"    - evolucion_temporal.png (posicion y velocidad vs tiempo)")
print(f"    - animacion_3d.gif       (animacion 3D repetitiva)")
print("=" * 60)
print("  Proceso completado correctamente.")
print("=" * 60)
