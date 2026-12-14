import os

os.environ["KERAS_BACKEND"] = "tensorflow"

import keras
from keras import layers

import gymnasium as gym
from gymnasium.wrappers import AtariPreprocessing, FrameStackObservation
import numpy as np
import tensorflow as tf

import matplotlib.pyplot as plt
from matplotlib import animation

import ale_py

# Configuration parameters for the whole setup
gamma = 0.99  # Discount factor for past rewards
epsilon = 1.0  # Epsilon greedy parameter
epsilon_min = 0.1  # Minimum epsilon greedy parameter
epsilon_max = 1.0  # Maximum epsilon greedy parameter
epsilon_interval = epsilon_max - epsilon_min  # Rate at which to reduce chance of random action being taken
batch_size = 32  # Size of batch taken from replay buffer
max_steps_per_episode = 10000
max_episodes = 2000  # Limit training episodes, will run until solved if smaller than 1

# Use the Atari environment
# Specify the `render_mode` parameter to show the attempts of the agent in a pop up window.
gym.register_envs(ale_py)
env = gym.make("BreakoutNoFrameskip-v4", render_mode="rgb_array")
# Environment preprocessing
env = AtariPreprocessing(env)
# Stack four frames
env = FrameStackObservation(env, 4)

n_actions = 4

def create_dqn_model():
    # Network defined by the Deepmind paper
    return keras.Sequential(
        [   
            # Permute channels to fit with future convs
            layers.Input((4, 84, 84)),
            layers.Permute((2, 3, 1)),
            
            # Convolutions on the frames on the screen
            layers.Conv2D(32, 8, strides=4, activation="relu"),
            layers.Conv2D(64, 4, strides=2, activation="relu"),
            layers.Conv2D(64, 3, strides=1, activation="relu"),
            layers.Flatten(),
            layers.Dense(512, activation="relu"),
            layers.Dense(n_actions, activation="linear"),
        ]
    )


# The first model makes the predictions for Q-values which are used to
# make a action.
model = create_dqn_model()
model.summary()
# Build a target model for the prediction of future rewards.
# The weights of a target model get updated every 10000 steps thus when the
# loss between the Q-values is calculated the target Q-value is stable.
model_target = create_dqn_model()

# In the Deepmind paper they use RMSProp however then Adam optimizer
# improves training time
optimizer = keras.optimizers.Adam(learning_rate=0.00025, clipnorm=1.0)

# Experience replay buffers
action_history = []
state_history = []
state_next_history = []
rewards_history = []
done_history = []
episode_reward_history = []
running_reward = 0
episode_count = 0
frame_count = 0
# Number of frames to take random action and observe output
epsilon_random_frames = 50000
# Number of frames for exploration
epsilon_greedy_frames = 1000000.0
# Maximum replay length
# Note: The Deepmind paper suggests 1000000 however this causes memory issues
max_memory_length = 100000
# Train the model after 4 actions
update_after_actions = 4
# How often to update the target network
update_target_network = 10000
# Using huber loss for stability
loss_function = keras.losses.Huber()


# Save a run in .gif
def save_frames_as_gif(frames, path='./', filename='gym_animation.gif'): 
    patch = plt.imshow(frames[0])    
    plt.axis('off')     
    def animate(i):
        patch.set_data(frames[i])
    anim = animation.FuncAnimation(plt.gcf(), animate, frames = len(frames), interval=50)
    anim.save(path + filename, writer='pillow', fps=60)
   
# Main learning loop    
while True:
    observation, _ = env.reset()
    state = np.array(observation)
    episode_reward = 0

    for timestep in range(1, max_steps_per_episode):
        frame_count += 1

        # Use epsilon-greedy for exploration
        if frame_count < epsilon_random_frames or epsilon > np.random.rand(1)[0]:
            # Take random action
            action = np.random.choice(n_actions)
        else:
            # Predict action Q-values
            # From environment state
            state_tensor = keras.ops.convert_to_tensor(state)
            state_tensor = keras.ops.expand_dims(state_tensor, 0)
            action_probs = model(state_tensor, training=False)
            # Take best action
            action = keras.ops.argmax(action_probs[0]).numpy()

        # Decay probability of taking random action
        epsilon -= epsilon_interval / epsilon_greedy_frames
        epsilon = max(epsilon, epsilon_min)

        # Apply the sampled action in our environment
        state_next, reward, done, _, _ = env.step(action)
        state_next = np.array(state_next)

        episode_reward += reward

        # Save actions and states in replay buffer
        action_history.append(action)
        state_history.append(state)
        state_next_history.append(state_next)
        done_history.append(done)
        rewards_history.append(reward)
        state = state_next

        # Update every fourth frame and once batch size is over 32
        if frame_count % update_after_actions == 0 and len(done_history) > batch_size:
            # Get indices of samples for replay buffers
            indices = np.random.choice(range(len(done_history)), size=batch_size)

            # Using list comprehension to sample from replay buffer
            state_sample = np.array([state_history[i] for i in indices])
            state_next_sample = np.array([state_next_history[i] for i in indices])
            rewards_sample = [rewards_history[i] for i in indices]
            action_sample = [action_history[i] for i in indices]
            done_sample = keras.ops.convert_to_tensor(
                [float(done_history[i]) for i in indices]
            )

            # Build the updated Q-values for the sampled future states
            # Use the target model for stability
            future_rewards = model_target.predict(state_next_sample, verbose=0)
            # Q value = reward + discount factor * expected future reward
            updated_q_values = rewards_sample + gamma * keras.ops.amax(
                future_rewards, axis=1
            )

            # If final frame set the last value to -1
            updated_q_values = updated_q_values * (1 - done_sample) - done_sample

            # Create a mask so we only calculate loss on the updated Q-values
            masks = keras.ops.one_hot(action_sample, n_actions)

            with tf.GradientTape() as tape:
                # Train the model on the states and updated Q-values
                q_values = model(state_sample)

                # Apply the masks to the Q-values to get the Q-value for action taken
                q_action = keras.ops.sum(keras.ops.multiply(q_values, masks), axis=1)
                # Calculate loss between new Q-value and old Q-value
                loss = loss_function(updated_q_values, q_action)

            # Backpropagation
            grads = tape.gradient(loss, model.trainable_variables)
            optimizer.apply_gradients(zip(grads, model.trainable_variables))

        if frame_count % update_target_network == 0:
            # Update the the target network with new weights
            model_target.set_weights(model.get_weights())
            # Log details
            template = "Running reward: {:.2f} at episode {}, frame count {}"
            print(template.format(running_reward, episode_count, frame_count))            

        # Limit the state and reward history
        if len(rewards_history) > max_memory_length:
            del rewards_history[:1]
            del state_history[:1]
            del state_next_history[:1]
            del action_history[:1]
            del done_history[:1]

        if done:
            break

    # Update running reward to check condition for solving
    episode_reward_history.append(episode_reward)
    if len(episode_reward_history) > 100:
        del episode_reward_history[:1]
    running_reward = np.mean(episode_reward_history)

    episode_count += 1

    if running_reward > 5:  # Condition to consider the task solved
        print("Solved at episode {}!".format(episode_count))
        break

    if (max_episodes > 0 and episode_count >= max_episodes):  # Maximum number of episodes reached
        print("Stopped at episode {}!".format(episode_count))
        break
   

model.save("dqn_breakout.keras")

# Test model
#TODO #2 : Mettre cette partie sous forme d'une fonction test_play()
#TODO #3 : Appeler cette fonction dans la boucle d'apprentissage 
frames = []
state, _ = env.reset()
action = None
for i in range(1, 500):
    img = env.render()
    frames.append(img)        
    #TODO #1 : mettre en place une prdiction avec une approche epsilon-gloutonne
    if done:
        break
        
save_frames_as_gif(frames, filename='dqn_breakout.gif')

env.close()
















"""
je veux garder le plus possible les éléments de ce code pour faire mon travail car j'aime bien l'archi 
mais j'ai besoin de l'adapter pour chacun des jeux que je vais tester sur mon programme 
Je veux pouvoir les evaluer et que mes tests donnent lieux à un rapport 
Je veux aussi une approche par la POO avec plusieurs classes que j'ai cité ci dessous et qui me permettra de piloter la solution
Pour eviter de faire n'importe quoi je veux forcement devoir taper un parametre pour lancer le code 
la simple commande $ python <nomDuProgramme> ne doit pas fonctionner 
Je veux décomposer la logique par jeu sur un seul model qui est le double dqn mis en place pour le jeu breakout 
D'ailleurs je veux pouvoir garder l'analyse du jeu breakout dans mon analyse pour faire mon travail
"""

"""boucle de lancement des instrutions"""

"""une classe pour gérer chacun des jeux ataris listé (pong, qbert, othello, frogger, skiing)"""

"""une classe ou une fonction pour gérer les paramètres de lancement du programme et lancer uniquement un jeu par exemple"""

"""une classe pour synthétiser des gifs sur les validations des jeux"""

"""une classe pour afficher les metriques d'entrainement, de validation et de test"""