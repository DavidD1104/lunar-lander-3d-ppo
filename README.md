# Alunizaje 3D con PPO

Agente de Aprendizaje por Refuerzo que aprende a aterrizar un módulo espacial en 3D sobre una zona objetivo, compensando viento lateral estocástico.

Entrenado con **PPO (Proximal Policy Optimization)** usando [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) y un entorno personalizado de [Gymnasium](https://gymnasium.farama.org/).

![Animación 3D del alunizaje](img/animacion_3d.gif)

## PPO (Proximal Policy Optimization)

A diferencia de algoritmos basados en valor como Q-Learning o DQN, donde se aprende una función Q(s, a) que estima el valor de tomar una acción en un estado, **PPO es un método basado en políticas**: aprende directamente una política estocástica π(a|s) que devuelve la **probabilidad de cada posible acción dado un estado**. Esto le permite trabajar tanto con acciones discretas como continuas.

PPO utiliza una arquitectura **Actor-Critic**:
- **Actor**: red neuronal que aprende la política π(a|s) — decide qué acción tomar.
- **Critic**: red neuronal que aprende la función de valor V(s) — estima la recompensa esperada desde un estado, lo que permite calcular la **ventaja** (cuánto mejor es una acción respecto a la media) y reducir la varianza del entrenamiento.

### Mecanismo de clipping

La ecuación central de PPO optimiza la política de forma controlada. Se define el ratio entre la política nueva y la antigua:

```
r(θ) = π_nueva(a|s) / π_antigua(a|s)
```

La función objetivo aplica un **clipping** que restringe este ratio al rango `[1-ε, 1+ε]` (con ε = 0.2 en este proyecto), evitando que la política cambie demasiado en una sola actualización. Esto es lo que da nombre al algoritmo ("Proximal") y lo que lo hace más estable que otros métodos de policy gradient.

### Propiedades

| Propiedad | Valor |
|---|---|
| **Tipo** | Policy gradient (Actor-Critic) |
| **Política** | Estocástica π(a\|s) — probabilidad de cada acción dado un estado |
| **On/Off-policy** | **On-policy** — aprende de la experiencia recién recolectada y la descarta tras cada actualización |
| **Espacio de acciones** | Discreto y continuo (en este proyecto: **discreto**, 7 acciones) |
| **Exploración** | Mediante entropía de la política (coeficiente `ent_coef=0.01`) |
| **Ventaja** | Estimada con GAE (Generalized Advantage Estimation, `gae_lambda=0.95`) |
| **Red neuronal** | Sí — MLP de 2 capas ocultas (64 neuronas cada una) |

### ¿Por qué PPO y no otros algoritmos?

| Algoritmo | Política | Acción | Off-policy | Caso de uso típico |
|---|---|---|---|---|
| **Q-Learning** | Implícita (vía Q-table) | Discreta | Sí | Espacios pequeños y discretos |
| **DQN** | Implícita (vía red Q) | Discreta | Sí | Juegos, RL clásico |
| **PPO** | **Estocástica π(a\|s)** | **Discreta/Continua** | **No** | **Robótica, simuladores, juegos** |
| **DDPG** | Determinista μ(s) | Continua | Sí | Control fino, robótica |
| **TD3** | Determinista μ(s) | Continua | Sí | Locomoción precisa |
| **A3C** | Estocástica π(a\|s) | Discreta/Continua | No | Paralelismo, exploración rápida |

PPO fue elegido para este proyecto porque:
- Soporta nativamente acciones discretas (7 acciones del módulo lunar).
- Converge de forma más estable con reward shaping denso como el de este entorno.
- Requiere menos ajuste de hiperparámetros que DQN o DDPG.
- DQN sería viable, pero al ser off-policy tiende a ser más inestable con funciones de recompensa complejas basadas en potencial.
- DDPG y TD3 no aplican porque están diseñados para acciones continuas.

### Hiperparámetros utilizados

| Parámetro | Valor | Descripción |
|---|---|---|
| `learning_rate` | 3e-4 | Tasa de aprendizaje de Adam |
| `n_steps` | 2048 | Pasos recolectados antes de cada actualización |
| `batch_size` | 64 | Tamaño de minibatch para SGD |
| `n_epochs` | 10 | Pasadas sobre los datos por actualización |
| `gamma` | 0.99 | Factor de descuento |
| `gae_lambda` | 0.95 | Lambda para GAE |
| `clip_range` | 0.2 | Límite de cambio de política (clipping de PPO) |
| `ent_coef` | 0.01 | Coeficiente de entropía (fomenta exploración) |
| `net_arch` | [64, 64] | Dos capas ocultas de 64 neuronas (MLP) |

## Entorno

| Elemento | Descripción |
|---|---|
| **Observación** | `[x, y, z, vx, vy, vz]` — posición y velocidad en 3D |
| **Acciones** | 7 discretas: nada, ±X, ±Y, ±Z |
| **Objetivo** | Aterrizar en la zona `[-1, 1]` en X e Y a Z=0 con velocidad mínima |
| **Dificultad** | Viento lateral aleatorio por episodio, gravedad constante, combustible penalizado |

### Recompensa

- **Potential-based shaping**: premia reducir distancia y velocidad respecto al paso anterior
- **Penalización progresiva**: castiga velocidad alta cerca del suelo (z < 5)
- **Bonus terminal escalonado**: hasta +700 por aterrizaje perfecto (en zona, vel < 0.2)
- **Penalización por combustible**: -0.3 por cada uso de propulsor

## Instalación

```bash
pip install -r requirements.txt
```

## Uso

```bash
# Entrenar el agente (~500k pasos, tarda unos minutos)
python aterrizaje.py

# Evaluar el modelo entrenado (requiere ppo_lunar3d.zip generado por el entrenamiento)
python evaluar_modelo.py
```

## Resultados

### Curva de aprendizaje

![Curva de entrenamiento](img/entrenamiento_ppo.png)

### Trayectorias 3D

![Trayectorias 3D](img/trayectorias_3d.png)

### Evolución temporal de posición y velocidad

![Evolución temporal](img/evolucion_temporal.png)

### Evaluación sobre episodios aleatorios

![Trayectorias evaluación](img/eval_trayectorias_3d.png)

![Evolución temporal evaluación](img/eval_evolucion_temporal.png)

### Distribución de acciones

![Distribución de acciones](img/eval_acciones.png)

## Autor

David Domingo Hermoso
