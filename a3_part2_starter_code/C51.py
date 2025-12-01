from turtle import update
import gym
import numpy as np
import utils.envs, utils.seed, utils.buffers, utils.torch
import torch
import tqdm
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

# C51
# Based on Slide 11
# cs.uwaterloo.ca/~ppoupart/teaching/cs885-winter22/slides/cs885-module5.pdf

# Constants
SEEDS = [1, 2, 3, 4, 5]
t = utils.torch.TorchHelper()
DEVICE = t.device
OBS_N = 4               # State space size
ACT_N = 2               # Action space size
STARTING_EPSILON = 1.0  # Starting epsilon
STEPS_MAX = 10000       # Gradually reduce epsilon over these many steps
EPSILON_END = 0.1       # At the end, keep epsilon at this value
MINIBATCH_SIZE = 64     # How many examples to sample per train step
GAMMA = 0.99            # Discount factor in episodic reward objective
LEARNING_RATE = 5e-4    # Learning rate for Adam optimizer
TRAIN_AFTER_EPISODES = 10   # Just collect episodes for these many episodes
TRAIN_EPOCHS = 25        # Train for these many epochs every time
BUFSIZE = 10000         # Replay buffer size
EPISODES = 500          # Total number of episodes to learn over
TEST_EPISODES = 10      # Test episodes
HIDDEN = 512            # Hidden nodes
TARGET_NETWORK_UPDATE_FREQ = 10 # Target network update frequency

# Suggested constants
ATOMS = 51              # Number of atoms for distributional network
VMIN, VMAX = [0, 200]       # Range for Z projection

# Global variables
EPSILON = STARTING_EPSILON
Z = None
SUPPORT = torch.linspace(VMIN, VMAX, ATOMS).to(DEVICE)

# Create environment
# Create replay buffer
# Create distributional networks
# Create optimizer
def create_everything(seed):
    utils.seed.seed(seed)
    env = utils.envs.TimeLimit(utils.envs.NoisyCartPole(), 500)
    test_env = utils.envs.TimeLimit(utils.envs.NoisyCartPole(), 500)
    buf = utils.buffers.ReplayBuffer(BUFSIZE)
    Z = torch.nn.Sequential(
        torch.nn.Linear(OBS_N, HIDDEN), torch.nn.ReLU(),
        torch.nn.Linear(HIDDEN, HIDDEN), torch.nn.ReLU(),
        torch.nn.Linear(HIDDEN, ACT_N*ATOMS)
    ).to(DEVICE)
    Zt = torch.nn.Sequential(
        torch.nn.Linear(OBS_N, HIDDEN), torch.nn.ReLU(),
        torch.nn.Linear(HIDDEN, HIDDEN), torch.nn.ReLU(),
        torch.nn.Linear(HIDDEN, ACT_N*ATOMS)
    ).to(DEVICE)
    OPT = torch.optim.Adam(Z.parameters(), lr = LEARNING_RATE)
    return env, test_env, buf, Z, Zt, OPT

# Create epsilon-greedy policy
def policy(env, obs):

    global EPSILON, EPSILON_END, STEPS_MAX, Z
    obs = t.f(obs).view(-1, OBS_N)  # Convert to torch tensor
    
    # With probability EPSILON, choose a random action
    # Rest of the time, choose argmax_a Q(s, a) 
    if np.random.rand() < EPSILON:
        action = np.random.randint(ACT_N)
    else:
        with torch.no_grad():
            # Forward pass to get the distributions for each action
            distributions = Z(obs).view(-1, ACT_N, ATOMS)
            # Convert logits to probabilities
            probabilities = torch.nn.functional.softmax(distributions, dim=2)
            # Calculate the expected Q-value for each action
            q_values = (probabilities * SUPPORT).sum(dim=2)
            # Choose the action with the highest Q-value
            action = q_values.argmax().item()
    
    # Epsilon update rule
    EPSILON = max(EPSILON_END, EPSILON - (1.0 / STEPS_MAX))
    
    return action

# Update networks
def update_networks(epi, buf, Z, Zt, OPT):
    
    S, A, R, S2, D = buf.sample(MINIBATCH_SIZE, t)
    
    # Calculate the distribution for the next state
    with torch.no_grad():
        # Get the distribution for the next state from the target network
        next_dist = Zt(S2).view(-1, ACT_N, ATOMS)
        next_prob = torch.nn.functional.softmax(next_dist, dim=2)
        
        # Get the Q-values for the next state
        next_q = (next_prob * SUPPORT).sum(dim=2)
        
        # Get the best action for the next state
        next_a = next_q.argmax(dim=1)
        
        # Get the distribution for the best action
        next_prob_a = next_prob[range(MINIBATCH_SIZE), next_a]

        # Project the distribution
        Tz = R.unsqueeze(1) + GAMMA * (1 - D.unsqueeze(1)) * SUPPORT.unsqueeze(0)
        Tz = torch.clamp(Tz, VMIN, VMAX)
        
        # Distribute the probabilities
        b = (Tz - VMIN) / ((VMAX - VMIN) / (ATOMS - 1))
        l = b.floor().long()
        u = b.ceil().long()

        # Handle cases where l and u are the same
        l[(u > 0) * (l == u)] -= 1
        u[(l < (ATOMS - 1)) * (l == u)] += 1
        
        m = torch.zeros_like(next_prob_a)
        offset = torch.linspace(0, (MINIBATCH_SIZE - 1) * ATOMS, MINIBATCH_SIZE).long().unsqueeze(1).to(DEVICE)
        
        m.view(-1).index_add_(0, (l + offset).view(-1), (next_prob_a * (u.float() - b)).view(-1))
        m.view(-1).index_add_(0, (u + offset).view(-1), (next_prob_a * (b - l.float())).view(-1))

    # Get the distribution for the current state and action
    dist = Z(S).view(-1, ACT_N, ATOMS)
    prob_a = dist[range(MINIBATCH_SIZE), A.long()]
    
    # Calculate the loss (cross-entropy)
    loss = -torch.sum(m * torch.nn.functional.log_softmax(prob_a, dim=1), 1).mean()

    # Backpropagation
    OPT.zero_grad()
    loss.backward()
    OPT.step()

    # Update target network
    if epi%TARGET_NETWORK_UPDATE_FREQ==0:
        Zt.load_state_dict(Z.state_dict())

    return loss.item()


# Play episodes
# Training function
def train(seed):

    global EPSILON, Z
    print("Seed=%d" % seed)

    # Create environment, buffer, Z, Z target, optimizer
    env, test_env, buf, Z, Zt, OPT = create_everything(seed)

    # epsilon greedy exploration
    EPSILON = STARTING_EPSILON

    testRs = [] 
    last25testRs = []
    print("Training:")
    pbar = tqdm.trange(EPISODES)
    for epi in pbar:

        # Play an episode and log episodic reward
        S, A, R = utils.envs.play_episode_rb(env, policy, buf)
        
        # Train after collecting sufficient experience
        if epi >= TRAIN_AFTER_EPISODES:

            # Train for TRAIN_EPOCHS
            for tri in range(TRAIN_EPOCHS): 
                update_networks(epi, buf, Z, Zt, OPT)

        # Evaluate for TEST_EPISODES number of episodes
        Rews = []
        for epj in range(TEST_EPISODES):
            S, A, R = utils.envs.play_episode(test_env, policy, render = False)
            Rews += [sum(R)]
        testRs += [sum(Rews)/TEST_EPISODES]

        # Update progress bar
        last25testRs += [sum(testRs[-25:])/len(testRs[-25:])]
        pbar.set_description("R25(%g)" % (last25testRs[-1]))

    pbar.close()
    print("Training finished!")
    env.close()

    return last25testRs

# Plot mean curve and (mean-std, mean+std) curve with some transparency
# Clip the curves to be between 0, 200
def plot_arrays(vars, color, label):
    mean = np.mean(vars, axis=0)
    std = np.std(vars, axis=0)
    plt.plot(range(len(mean)), mean, color=color, label=label)
    plt.fill_between(range(len(mean)), np.maximum(mean-std, 0), np.minimum(mean+std,500), color=color, alpha=0.3)

if __name__ == "__main__":

    # Train for different seeds
    curves = []
    for seed in SEEDS:
        curves += [train(seed)]

    # Plot the curve for the given seeds
    plot_arrays(curves, 'b', 'c51')
    plt.legend(loc='best')
    plt.savefig('c51_performance.png')
    plt.show()