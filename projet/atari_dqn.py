import os
os.environ.setdefault("KERAS_BACKEND", "tensorflow")

import argparse
import csv
import json
import random
import sys
import time
from dataclasses import dataclass, asdict, field
from pathlib import Path

import numpy as np


# ---------------------------------------------------------------------------
# 1. Configuration (memes valeurs que ton Breakout, reglables en ligne de commande)
# ---------------------------------------------------------------------------
@dataclass
class Config:
    gamma: float = 0.99                    
    epsilon_max: float = 1.0
    epsilon_min: float = 0.1
    epsilon_random_frames: int = 50_000   
    epsilon_greedy_frames: int = 1_000_000 
    batch_size: int = 32
    learning_rate: float = 0.00025
    max_memory_length: int = 50_000      
    update_after_actions: int = 4        
    update_target_network: int = 10_000   
    max_steps_per_episode: int = 10_000
    max_episodes: int = 2_000
    clip_rewards: bool = True              
    validation_every: int = 50            
    validation_episodes: int = 3
    checkpoint_every: int = 100
    eval_epsilon: float = 0.05          
    gif_max_frames: int = 1_000
    seed: int = 42


# ---------------------------------------------------------------------------
# 2. Classe de gestion des jeux Atari
# ---------------------------------------------------------------------------
class AtariGame:
    GAMES = {
        "frogger": "FroggerNoFrameskip-v4",
        "pong": "PongNoFrameskip-v4",
        "skiing": "SkiingNoFrameskip-v4",
        "qbert": "QbertNoFrameskip-v4",
        "othello": "ALE/Othello-v5",          
        "breakout": "BreakoutNoFrameskip-v4", 
    }

    def __init__(self, name: str):
        if name not in self.GAMES:
            raise ValueError(f"Jeu inconnu '{name}'. Choix : {list(self.GAMES)}")
        self.name = name
        self.env_id = self.GAMES[name]

    def make_env(self, render: bool = False):
        import gymnasium as gym
        import ale_py
        from gymnasium.wrappers import AtariPreprocessing, FrameStackObservation

        gym.register_envs(ale_py)
        kwargs = {"render_mode": "rgb_array" if render else None}
        if self.env_id.startswith("ALE/"):
            kwargs.update(frameskip=1, repeat_action_probability=0.0)
        env = gym.make(self.env_id, **kwargs)
        env = AtariPreprocessing(env)            
        env = FrameStackObservation(env, 4)      # (4, 84, 84)
        return env

    def n_actions(self) -> int:
        env = self.make_env()
        n = int(env.action_space.n)                  
        env.close()
        return n


# ---------------------------------------------------------------------------
# 3. Classe de chargement / enregistrement des resultats
# ---------------------------------------------------------------------------
class ResultManager:
    def __init__(self, game: str, root: str = "resultats"):
        self.game = game
        self.root = Path(root)
        self.base = self.root / game
        self.models = self.base / "models"
        self.metrics = self.base / "metrics"
        self.plots = self.base / "plots"
        self.gifs = self.base / "gifs"
        for d in (self.models, self.metrics, self.plots, self.gifs):
            d.mkdir(parents=True, exist_ok=True)

    # --- modeles ---
    @property
    def model_path(self) -> Path:
        return self.models / f"double_dqn_{self.game}.keras"

    def save_model(self, model, episode: int | None = None):
        model.save(self.model_path)
        if episode is not None:
            model.save(self.models / f"checkpoint_ep{episode:05d}.keras")

    def load_model(self):
        import keras
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Aucun modele pour '{self.game}' ({self.model_path}). Lance d'abord : "
                f"python atari_double_dqn.py train --game {self.game}")
        return keras.models.load_model(self.model_path, compile=False)

    # --- CSV ---
    def append_row(self, filename: str, row: dict):
        path = self.metrics / filename
        new = not path.exists() or path.stat().st_size == 0
        with path.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)

    def read_rows(self, filename: str) -> list[dict]:
        path = self.metrics / filename
        if not path.exists():
            return []
        with path.open(newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def reset_metrics(self):
        for name in ("training.csv", "validation.csv"):
            (self.metrics / name).unlink(missing_ok=True)

    # --- config ---
    def save_config(self, cfg: Config):
        (self.metrics / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# 4. Replay buffer (remplace tes 5 listes, stockage uint8 pour economiser la RAM)
# ---------------------------------------------------------------------------
class ReplayBuffer:
    def __init__(self, capacity: int, state_shape=(4, 84, 84)):
        self.capacity = capacity
        self.states = np.zeros((capacity, *state_shape), dtype=np.uint8)
        self.next_states = np.zeros((capacity, *state_shape), dtype=np.uint8)
        self.actions = np.zeros(capacity, dtype=np.int32)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.idx, self.size = 0, 0

    def add(self, s, a, r, s2, d):
        self.states[self.idx] = s
        self.next_states[self.idx] = s2
        self.actions[self.idx] = a
        self.rewards[self.idx] = r
        self.dones[self.idx] = float(d)
        self.idx = (self.idx + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int):
        i = np.random.randint(0, self.size, size=batch_size)
        return self.states[i], self.actions[i], self.rewards[i], self.next_states[i], self.dones[i]

    def __len__(self):
        return self.size


# ---------------------------------------------------------------------------
# 5. Agent Double DQN (meme reseau DeepMind que ton Breakout)
# ---------------------------------------------------------------------------
class DoubleDQNAgent:
    def __init__(self, n_actions: int, cfg: Config, model=None):
        import keras
        self.n_actions = n_actions
        self.cfg = cfg
        self.model = model if model is not None else self.create_dqn_model()
        self.model_target = self.create_dqn_model()
        self.model_target.set_weights(self.model.get_weights())
        self.optimizer = keras.optimizers.Adam(learning_rate=cfg.learning_rate, clipnorm=1.0)
        self.loss_function = keras.losses.Huber()

    def create_dqn_model(self):
        import keras
        from keras import layers
        return keras.Sequential([
            layers.Input((4, 84, 84)),
            layers.Permute((2, 3, 1)),
            layers.Rescaling(1.0 / 255),    
            layers.Conv2D(32, 8, strides=4, activation="relu"),
            layers.Conv2D(64, 4, strides=2, activation="relu"),
            layers.Conv2D(64, 3, strides=1, activation="relu"),
            layers.Flatten(),
            layers.Dense(512, activation="relu"),
            layers.Dense(self.n_actions, activation="linear"),
        ])

    def q_values(self, state) -> np.ndarray:
        import keras
        t = keras.ops.expand_dims(keras.ops.convert_to_tensor(np.asarray(state)), 0)
        return np.asarray(self.model(t, training=False)[0])

    def act(self, state, epsilon: float) -> tuple[int, float]:
        if np.random.rand() < epsilon:
            return int(np.random.randint(self.n_actions)), float("nan")
        q = self.q_values(state)
        return int(np.argmax(q)), float(np.max(q))

    def train_step(self, batch) -> tuple[float, float, float]:
        import tensorflow as tf
        import keras
        states, actions, rewards, next_states, dones = batch
        states = tf.convert_to_tensor(states)
        next_states = tf.convert_to_tensor(next_states)

        next_actions = tf.argmax(self.model(next_states, training=False), axis=1, output_type=tf.int32)
        next_q_target = self.model_target(next_states, training=False)
        future = tf.gather(next_q_target, next_actions, batch_dims=1)
        targets = rewards + self.cfg.gamma * future * (1.0 - dones)

        masks = keras.ops.one_hot(actions, self.n_actions)
        with tf.GradientTape() as tape:
            q = self.model(states, training=True)
            q_action = tf.reduce_sum(q * masks, axis=1)
            loss = self.loss_function(tf.stop_gradient(targets), q_action)
        grads = tape.gradient(loss, self.model.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.model.trainable_variables))
        td_error = tf.reduce_mean(tf.abs(targets - q_action))
        return float(loss), float(td_error), float(tf.reduce_mean(q_action))

    def update_target(self):
        self.model_target.set_weights(self.model.get_weights())


# ---------------------------------------------------------------------------
# 6. Classe de synthese des gifs (+ fonction test_play de tes TODO #1/#2)
# ---------------------------------------------------------------------------
class GifMaker:
    def __init__(self, results: ResultManager):
        self.results = results

    @staticmethod
    def save_frames_as_gif(frames, path: Path, fps: int = 30):
        from PIL import Image
        if not frames:
            return None
        imgs = [Image.fromarray(np.asarray(f, dtype=np.uint8)) for f in frames]
        imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=int(1000 / fps), loop=0)
        return path

    def test_play(self, agent: DoubleDQNAgent, game: AtariGame, cfg: Config,
                  filename: str, seed: int = 0) -> tuple[float, int, Path | None]:
        env = game.make_env(render=True)
        state, _ = env.reset(seed=seed)
        frames, total, steps = [], 0.0, 0
        try:
            for _ in range(cfg.max_steps_per_episode):
                if len(frames) < cfg.gif_max_frames:
                    frames.append(env.render())
                action, _ = agent.act(state, cfg.eval_epsilon)
                state, reward, terminated, truncated, _ = env.step(action)
                total += reward
                steps += 1
                if terminated or truncated or len(frames) >= cfg.gif_max_frames:
                    break
        finally:
            env.close()
        path = self.save_frames_as_gif(frames, self.results.gifs / filename)
        return total, steps, path


# ---------------------------------------------------------------------------
# 7. Evaluation (validation pendant l'entrainement et test final)
# ---------------------------------------------------------------------------
class Evaluator:
    def __init__(self, game: AtariGame, cfg: Config):
        self.game, self.cfg = game, cfg

    def evaluate(self, agent: DoubleDQNAgent, episodes: int, seed_offset: int = 10_000) -> dict:
        env = self.game.make_env()
        scores, lengths, actions_used = [], [], []
        try:
            for ep in range(episodes):
                state, _ = env.reset(seed=self.cfg.seed + seed_offset + ep)
                total, steps = 0.0, 0
                for _ in range(self.cfg.max_steps_per_episode):
                    action, _ = agent.act(state, self.cfg.eval_epsilon)
                    actions_used.append(action)
                    state, reward, terminated, truncated, _ = env.step(action)
                    total += reward
                    steps += 1
                    if terminated or truncated:
                        break
                scores.append(total)
                lengths.append(steps)
        finally:
            env.close()
        counts = np.bincount(actions_used, minlength=agent.n_actions) / max(1, len(actions_used))
        entropy = float(-np.sum([p * np.log(p) for p in counts if p > 0]))
        return {
            "episodes": episodes,
            "score_mean": float(np.mean(scores)),
            "score_std": float(np.std(scores)),
            "score_min": float(np.min(scores)),
            "score_max": float(np.max(scores)),
            "length_mean": float(np.mean(lengths)),
            "action_entropy": entropy,   # 0 = l'agent fait toujours la meme action
            "action_distribution": json.dumps([round(float(c), 3) for c in counts]),
        }


# ---------------------------------------------------------------------------
# 8. Classe d'entrainement (ta boucle principale, structuree)
# ---------------------------------------------------------------------------
class Trainer:
    def __init__(self, game_name: str, cfg: Config, results: ResultManager):
        self.game = AtariGame(game_name)
        self.cfg = cfg
        self.results = results
        self.evaluator = Evaluator(self.game, cfg)
        self.gifs = GifMaker(results)

    def train(self, resume: bool = False):
        import tensorflow as tf
        cfg = self.cfg
        random.seed(cfg.seed); np.random.seed(cfg.seed); tf.random.set_seed(cfg.seed)

        env = self.game.make_env()
        n_actions = int(env.action_space.n)
        model = self.results.load_model() if resume else None
        agent = DoubleDQNAgent(n_actions, cfg, model)
        agent.model.summary()
        buffer = ReplayBuffer(cfg.max_memory_length)

        if resume:
            prev = self.results.read_rows("training.csv")
            episode_count = int(prev[-1]["episode"]) if prev else 0
            frame_count = int(prev[-1]["frame_count"]) if prev else 0
            print(f"Reprise a l'episode {episode_count} (buffer et optimiseur reinitialises).")
        else:
            self.results.reset_metrics()
            episode_count, frame_count = 0, 0
        self.results.save_config(cfg)

        epsilon_interval = cfg.epsilon_max - cfg.epsilon_min
        episode_reward_history, best_val = [], -float("inf")
        start, last_episode = time.time(), episode_count + cfg.max_episodes

        try:
            while episode_count < last_episode:
                state, _ = env.reset(seed=cfg.seed + episode_count)
                episode_reward, losses, tds, qs, max_qs, steps = 0.0, [], [], [], [], 0

                for _ in range(1, cfg.max_steps_per_episode):
                    frame_count += 1
                    steps += 1
                    epsilon = max(cfg.epsilon_min, cfg.epsilon_max - epsilon_interval *
                                  max(0, frame_count - cfg.epsilon_random_frames) / cfg.epsilon_greedy_frames)
                    eps_used = 1.0 if frame_count < cfg.epsilon_random_frames and not resume else epsilon
                    action, max_q = agent.act(state, eps_used)
                    if not np.isnan(max_q):
                        max_qs.append(max_q)

                    state_next, reward, terminated, truncated, _ = env.step(action)
                    done = terminated or truncated
                    episode_reward += reward   
                    train_reward = float(np.sign(reward)) if cfg.clip_rewards else float(reward)
                    buffer.add(state, action, train_reward, state_next, terminated)
                    state = state_next

                    if frame_count % cfg.update_after_actions == 0 and len(buffer) > cfg.batch_size:
                        loss, td, q_mean = agent.train_step(buffer.sample(cfg.batch_size))
                        losses.append(loss); tds.append(td); qs.append(q_mean)

                    if frame_count % cfg.update_target_network == 0:
                        agent.update_target()
                        running = np.mean(episode_reward_history) if episode_reward_history else 0
                        print(f"[{self.game.name}] Running reward: {running:.2f} "
                              f"at episode {episode_count}, frame count {frame_count}")
                    if done:
                        break

                episode_count += 1
                episode_reward_history.append(episode_reward)
                episode_reward_history = episode_reward_history[-100:]
                running_reward = float(np.mean(episode_reward_history))

                self.results.append_row("training.csv", {
                    "episode": episode_count,
                    "frame_count": frame_count,
                    "reward": episode_reward,
                    "running_reward_100": running_reward,
                    "length": steps,
                    "epsilon": round(epsilon, 5),
                    "loss": np.mean(losses) if losses else "",
                    "td_error": np.mean(tds) if tds else "",
                    "q_mean": np.mean(qs) if qs else "",
                    "max_q_played": np.mean(max_qs) if max_qs else "",
                    "elapsed_s": round(time.time() - start, 1),
                })
                print(f"[{self.game.name}] ep {episode_count} | reward {episode_reward:.1f} | "
                      f"running {running_reward:.2f} | eps {epsilon:.3f} | "
                      f"loss {np.mean(losses) if losses else float('nan'):.4f}")

                if episode_count % cfg.validation_every == 0:
                    val = self.evaluator.evaluate(agent, cfg.validation_episodes)
                    self.results.append_row("validation.csv", {"episode": episode_count,
                                                               "frame_count": frame_count, **val})
                    print(f"[{self.game.name}] VALIDATION ep {episode_count} : "
                          f"{val['score_mean']:.2f} +/- {val['score_std']:.2f}")
                    self.gifs.test_play(agent, self.game, cfg, f"validation_ep{episode_count:05d}.gif")
                    if val["score_mean"] > best_val:
                        best_val = val["score_mean"]
                        agent.model.save(self.results.models / f"best_double_dqn_{self.game.name}.keras")

                if episode_count % cfg.checkpoint_every == 0:
                    self.results.save_model(agent.model, episode_count)
        except KeyboardInterrupt:
            print("\nInterruption (Ctrl+C) : sauvegarde du modele en cours...")
        finally:
            env.close()
            self.results.save_model(agent.model)
            print(f"Modele sauvegarde : {self.results.model_path}")

        MetricsPlotter(self.results).plot_all()
        return agent


# ---------------------------------------------------------------------------
# 9. Classe d'affichage des metriques (entrainement, validation, test)
# ---------------------------------------------------------------------------
class MetricsPlotter:
    def __init__(self, results: ResultManager):
        self.results = results

    @staticmethod
    def _col(rows, key):
        x = [int(r["episode"]) for r in rows if r.get(key, "") not in ("", "nan")]
        y = [float(r[key]) for r in rows if r.get(key, "") not in ("", "nan")]
        return np.array(x), np.array(y)

    @staticmethod
    def _smooth(y, w=50):
        w = max(1, min(w, len(y)))
        return np.convolve(y, np.ones(w) / w, mode="valid")

    def plot_all(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        rows = self.results.read_rows("training.csv")
        if not rows:
            print(f"Pas de training.csv pour {self.results.game}")
            return
        g = self.results.game

        fig, ax = plt.subplots(3, 2, figsize=(14, 12))
        x, y = self._col(rows, "reward")
        ax[0, 0].plot(x, y, alpha=.3, label="Score par episode")
        if len(y):
            s = self._smooth(y)
            ax[0, 0].plot(x[len(x) - len(s):], s, label="Moyenne mobile 50")
        ax[0, 0].set_title("Courbe d'apprentissage (score brut)"); ax[0, 0].legend()
        for a, key, title in [(ax[0, 1], "loss", "Loss Huber"),
                              (ax[1, 0], "td_error", "Erreur TD absolue moyenne"),
                              (ax[1, 1], "q_mean", "Q moyen (batch)"),
                              (ax[2, 0], "epsilon", "Epsilon"),
                              (ax[2, 1], "length", "Longueur des episodes")]:
            xx, yy = self._col(rows, key)
            if len(yy):
                a.plot(xx, yy, alpha=.35)
                s = self._smooth(yy)
                a.plot(xx[len(xx) - len(s):], s)
            a.set_title(title)
        for a in ax.flat:
            a.set_xlabel("Episode"); a.grid(alpha=.3)
        fig.suptitle(f"Double DQN - {g} - entrainement")
        fig.tight_layout(); fig.savefig(self.results.plots / "entrainement.png", dpi=130); plt.close(fig)

        val = self.results.read_rows("validation.csv")
        if val:
            fig, a = plt.subplots(1, 2, figsize=(13, 4))
            x, m = self._col(val, "score_mean"); _, s = self._col(val, "score_std")
            a[0].plot(x, m, marker="o"); a[0].fill_between(x, m - s, m + s, alpha=.2)
            a[0].set_title("Validation : score moyen +/- ecart-type")
            x, e = self._col(val, "action_entropy")
            a[1].plot(x, e, marker="o", color="tab:orange"); a[1].set_title("Entropie des actions")
            for b in a:
                b.set_xlabel("Episode"); b.grid(alpha=.3)
            fig.tight_layout(); fig.savefig(self.results.plots / "validation.png", dpi=130); plt.close(fig)

        test = self.results.read_rows("test.csv")
        if test:
            dist = json.loads(test[-1]["action_distribution"])
            fig, a = plt.subplots(figsize=(7, 4))
            a.bar(range(len(dist)), dist)
            a.set(title=f"Test - distribution des actions ({g})", xlabel="Action", ylabel="Frequence")
            fig.tight_layout(); fig.savefig(self.results.plots / "test_actions.png", dpi=130); plt.close(fig)
        print(f"Graphes enregistres dans {self.results.plots}")


# ---------------------------------------------------------------------------
# 10. Rapport comparatif entre agents
# ---------------------------------------------------------------------------
class ReportGenerator:
    REFERENCES = {
        "pong": (-20.7, 9.3), "qbert": (163.9, 13455.0),
        "skiing": (-17098.1, -4336.9), "breakout": (1.7, 31.8),
    }

    def __init__(self, root: str = "resultats"):
        self.root = Path(root)
        self.out = self.root / "rapport"
        self.out.mkdir(parents=True, exist_ok=True)

    def generate(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        records, curves = [], {}
        for game in AtariGame.GAMES:
            res = ResultManager(game, self.root)
            train = res.read_rows("training.csv")
            if not train:
                continue
            test = res.read_rows("test.csv")
            val = res.read_rows("validation.csv")
            rewards = np.array([float(r["reward"]) for r in train])
            last = test[-1] if test else (val[-1] if val else None)
            score = float(last["score_mean"]) if last else float("nan")
            rec = {
                "jeu": game,
                "episodes": len(train),
                "frames": int(train[-1]["frame_count"]),
                "duree_h": round(float(train[-1]["elapsed_s"]) / 3600, 2),
                "score_debut_moy50": round(float(np.mean(rewards[:50])), 2),
                "score_fin_moy50": round(float(np.mean(rewards[-50:])), 2),
                "progression": round(float(np.mean(rewards[-50:]) - np.mean(rewards[:50])), 2),
                "meilleur_episode": round(float(np.max(rewards)), 2),
                "score_test_moyen": round(score, 2),
                "score_test_std": round(float(last["score_std"]), 2) if last else "",
                "entropie_actions": round(float(last["action_entropy"]), 3) if last else "",
                "score_normalise_humain_%": "",
            }
            if game in self.REFERENCES and not np.isnan(score):
                rnd, hum = self.REFERENCES[game]
                rec["score_normalise_humain_%"] = round(100 * (score - rnd) / (hum - rnd), 1)
            records.append(rec)
            s = MetricsPlotter._smooth(rewards)
            rng = (s.max() - s.min()) or 1.0
            curves[game] = (np.linspace(0, 1, len(s)), (s - s.min()) / rng)

        if not records:
            print("Aucun jeu entraine. Lance d'abord 'train'.")
            return

        with (self.out / "comparaison.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(records[0])); w.writeheader(); w.writerows(records)

        fig, ax = plt.subplots(figsize=(10, 5))
        for g, (x, y) in curves.items():
            ax.plot(x, y, label=g)
        ax.set(title="Courbes d'apprentissage normalisees (min-max, moyenne mobile 50)",
               xlabel="Avancement de l'entrainement", ylabel="Score normalise")
        ax.legend(); ax.grid(alpha=.3)
        fig.tight_layout(); fig.savefig(self.out / "courbes_normalisees.png", dpi=130); plt.close(fig)

        fig, ax = plt.subplots(figsize=(9, 4))
        names = [r["jeu"] for r in records]
        ax.bar(names, [r["progression"] for r in records])
        ax.set(title="Progression du score (fin - debut, moyennes sur 50 episodes)", ylabel="Delta score")
        ax.grid(alpha=.3, axis="y")
        fig.tight_layout(); fig.savefig(self.out / "progression.png", dpi=130); plt.close(fig)

        md = ["# Rapport Double DQN - comparaison des agents\n",
              "| " + " | ".join(records[0]) + " |",
              "|" + "---|" * len(records[0])]
        md += ["| " + " | ".join(str(v) for v in r.values()) + " |" for r in records]
        md += ["\n![courbes](courbes_normalisees.png)\n", "![progression](progression.png)\n",
               "Notes : les scores bruts ne sont pas comparables entre jeux (echelles differentes, "
               "Skiing est negatif). Utiliser la progression, les courbes normalisees et le score "
               "normalise humain quand il est disponible."]
        (self.out / "rapport.md").write_text("\n".join(md), encoding="utf-8")
        print(f"Rapport genere dans {self.out}")


# ---------------------------------------------------------------------------
# 11. Fonctions de lancement (un jeu a la fois)
# ---------------------------------------------------------------------------
def load_config(results: ResultManager, args) -> Config:
    path = results.metrics / "config.json"
    cfg = Config(**json.loads(path.read_text(encoding="utf-8"))) if path.exists() else Config()
    for key in ("max_episodes", "max_memory_length", "validation_every", "checkpoint_every", "seed"):
        val = getattr(args, key, None)
        if val is not None:
            setattr(cfg, key, val)
    if getattr(args, "random_frames", None) is not None:
        cfg.epsilon_random_frames = args.random_frames
    if getattr(args, "greedy_frames", None) is not None:
        cfg.epsilon_greedy_frames = args.greedy_frames
    return cfg


def run_train(args):
    results = ResultManager(args.game, args.out)
    cfg = load_config(results, args)
    Trainer(args.game, cfg, results).train(resume=args.resume)


def run_test(args):
    results = ResultManager(args.game, args.out)
    cfg = load_config(results, args)
    game = AtariGame(args.game)
    model = results.load_model()
    agent = DoubleDQNAgent(model.output_shape[-1], cfg, model)
    res = Evaluator(game, cfg).evaluate(agent, args.episodes, seed_offset=50_000)
    results.append_row("test.csv", {"date": time.strftime("%Y-%m-%d %H:%M"), **res})
    print(json.dumps(res, indent=2))
    GifMaker(results).test_play(agent, game, cfg, "test_final.gif", seed=cfg.seed + 99_999)
    MetricsPlotter(results).plot_all()


def run_gif(args):
    results = ResultManager(args.game, args.out)
    cfg = load_config(results, args)
    model = results.load_model()
    agent = DoubleDQNAgent(model.output_shape[-1], cfg, model)
    score, steps, path = GifMaker(results).test_play(agent, AtariGame(args.game), cfg,
                                                     f"partie_{time.strftime('%Y%m%d_%H%M%S')}.gif",
                                                     seed=args.seed or 0)
    print(f"GIF : {path} | score {score} | {steps} pas")


def run_list(_args):
    for name, env_id in AtariGame.GAMES.items():
        try:
            print(f"{name:10s} {env_id:28s} actions = {AtariGame(name).n_actions()}")
        except Exception as e:  # ROM manquante, etc.
            print(f"{name:10s} {env_id:28s} ERREUR : {e}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Double DQN Atari multi-jeux (un parametre est obligatoire)")
    sub = p.add_subparsers(dest="command", required=True)
    games = list(AtariGame.GAMES)

    t = sub.add_parser("train", help="Entraine UN jeu")
    t.add_argument("--game", required=True, choices=games)
    t.add_argument("--episodes", dest="max_episodes", type=int)
    t.add_argument("--memory", dest="max_memory_length", type=int, help="taille du replay buffer")
    t.add_argument("--validation-every", dest="validation_every", type=int)
    t.add_argument("--checkpoint-every", dest="checkpoint_every", type=int)
    t.add_argument("--random-frames", type=int, help="frames 100%% aleatoires au debut")
    t.add_argument("--greedy-frames", type=int, help="frames de decroissance d'epsilon")
    t.add_argument("--seed", type=int)
    t.add_argument("--resume", action="store_true", help="reprend depuis le dernier modele")
    t.set_defaults(func=run_train)

    e = sub.add_parser("test", help="Teste le modele final d'un jeu + gif")
    e.add_argument("--game", required=True, choices=games)
    e.add_argument("--episodes", type=int, default=20)
    e.set_defaults(func=run_test)

    g = sub.add_parser("gif", help="Genere un gif de l'IA qui joue")
    g.add_argument("--game", required=True, choices=games)
    g.add_argument("--seed", type=int, default=0)
    g.set_defaults(func=run_gif)

    pl = sub.add_parser("plot", help="Regenere les graphes d'un jeu")
    pl.add_argument("--game", required=True, choices=games)
    pl.set_defaults(func=lambda a: MetricsPlotter(ResultManager(a.game, a.out)).plot_all())

    r = sub.add_parser("report", help="Compare tous les jeux entraines")
    r.set_defaults(func=lambda a: ReportGenerator(a.out).generate())

    ls = sub.add_parser("list", help="Liste les jeux et leur nombre d'actions")
    ls.set_defaults(func=run_list)

    for sp in (t, e, g, pl, r, ls):
        sp.add_argument("--out", default="resultats", help="dossier racine des resultats")
    return p


def main():
    parser = build_parser()
    if len(sys.argv) == 1:   
        parser.print_help()
        sys.exit("\nErreur : precise une commande (train, test, gif, plot, report, list).")
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
