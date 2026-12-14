import json
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path("resultats")
GAMES = ["breakout", "pong", "qbert", "skiing", "othello", "frogger"]


def list_available_games():
    if not ROOT.exists():
        return []
    return sorted([d.name for d in ROOT.iterdir() if d.is_dir() and (d / "metrics").exists()])


def load_csv(game, name):
    p = ROOT / game / "metrics" / name
    if not p.exists():
        return None
    return pd.read_csv(p)


def load_config(game):
    p = ROOT / game / "metrics" / "config.json"
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def find_plot(game, pattern):
    d = ROOT / game / "plots"
    if not d.exists():
        return None
    matches = sorted(d.glob(pattern))
    return str(matches[0]) if matches else None


def main():
    st.set_page_config(page_title="R\u00e9sultats Double DQN Atari", layout="wide")
    st.title("Tableau de bord - Double DQN Atari")

    available = list_available_games()
    if not available:
        st.warning("Aucun r\u00e9sultat trouv\u00e9 dans le dossier `resultats/`. Entra\u00eenez d'abord un jeu.")
        return

    mode = st.sidebar.radio("Vue", ["Un jeu", "Comparaison"], horizontal=True)

    if mode == "Un jeu":
        game = st.sidebar.selectbox("Jeu", available, index=0)
        cfg = load_config(game)

        st.subheader(f"Jeu : {game}")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Episodes configur\u00e9s", cfg.get("max_episodes", "-"))
            st.metric("Batch size", cfg.get("batch_size", "-"))
            st.metric("Gamma", cfg.get("gamma", "-"))
        with col2:
            st.metric("Learning rate", cfg.get("learning_rate", "-"))
            st.metric("M\u00e9moire replay", cfg.get("max_memory_length", "-"))
            st.metric("Epsilon min", cfg.get("epsilon_min", "-"))
        with col3:
            st.metric("Epsilon random frames", cfg.get("epsilon_random_frames", "-"))
            st.metric("Epsilon greedy frames", cfg.get("epsilon_greedy_frames", "-"))
            st.metric("Update target", cfg.get("update_target_network", "-"))

        train = load_csv(game, "training.csv")
        val = load_csv(game, "validation.csv")
        test = load_csv(game, "test.csv")

        if train is not None and not train.empty:
            st.subheader("Courbe d\u2019entra\u00eenement (r\u00e9compense)")
            st.line_chart(train.set_index("episode")[["reward", "running_reward_100"]])

            c1, c2 = st.columns(2)
            with c1:
                st.write("Derni\u00e8res lignes d\u2019entra\u00eenement")
                st.dataframe(train.tail(10), use_container_width=True)
            with c2:
                st.write("Statistiques")
                st.write(train[["reward", "length", "loss", "td_error", "epsilon"]].describe())

        if val is not None and not val.empty:
            st.subheader("Validation")
            st.line_chart(val.set_index("episode")[["score_mean"]])
            st.dataframe(val.tail(10), use_container_width=True)

        if test is not None and not test.empty:
            st.subheader("Test final")
            st.dataframe(test.tail(5), use_container_width=True)

        st.subheader("Graphes g\u00e9n\u00e9r\u00e9s")
        for label, pattern in [
            ("Entra\u00eenement", "entrainement.png"),
            ("Validation", "validation.png"),
            ("Test - actions", "test_actions.png"),
        ]:
            path = find_plot(game, pattern)
            if path:
                st.image(path, caption=label, use_container_width=True)
            else:
                st.info(f"Pas de graphe {label.lower()} pour {game}.")
    else:
        st.subheader("Comparaison entre jeux")
        records = []
        for game in available:
            train = load_csv(game, "training.csv")
            test = load_csv(game, "test.csv")
            val = load_csv(game, "validation.csv")
            if train is None or train.empty:
                continue
            last_test = test.iloc[-1] if test is not None and not test.empty else None
            last_val = val.iloc[-1] if val is not None and not val.empty else None
            last = last_test if last_test is not None else last_val
            records.append({
                "jeu": game,
                "episodes": len(train),
                "score_final_moyen": round(float(last["score_mean"]), 2) if last is not None else None,
                "meilleur_score": round(float(train["reward"].max()), 2),
                "duree_s": round(float(train["elapsed_s"].iloc[-1]), 1) if "elapsed_s" in train.columns else None,
            })

        if records:
            df = pd.DataFrame(records)
            st.dataframe(df, use_container_width=True)
            st.bar_chart(df.set_index("jeu")[["score_final_moyen"]])
        else:
            st.info("Aucune donn\u00e9e disponible pour la comparaison.")


if __name__ == "__main__":
    main()
