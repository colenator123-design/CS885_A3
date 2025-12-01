import gym
import numpy as np
import utils.envs, utils.seed, utils.buffers, utils.torch
import torch
import tqdm
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

# Deep Recurrent Q Learning
# Slide 17
# cs.uwaterloo.ca/~ppoupart/teaching/cs885-winter22/slides/cs885-module4.pdf

# Constants
SEEDS = [1, 2, 3, 4, 5]
t = utils.torch.TorchHelper()
DEVICE = t.device
OBS_N = 2               # State space size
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
EPISODES = 2000         # Total number of episodes to learn over
TEST_EPISODES = 10      # Test episodes
HIDDEN = 512            # Hidden nodes
TARGET_NETWORK_UPDATE_FREQ = 10 # Target network update frequency
SEQUENCE_LENGTH = 8     # Length of sequences to sample from replay buffer

# Global variables
EPSILON = STARTING_EPSILON
Q = None

# Deep recurrent Q network
class DRQN(torch.nn.Module):
    
    def __init__(self):
        super().__init__()
        self.lstm = torch.nn.LSTM(OBS_N, HIDDEN, batch_first=True)
        self.fc1 = torch.nn.Linear(HIDDEN, HIDDEN)
        self.fc2 = torch.nn.Linear(HIDDEN, ACT_N)
    
    def forward(self, x, hidden):
        x, hidden = self.lstm(x, hidden)
        x = torch.nn.functional.relu(self.fc1(x))
        x = self.fc2(x)
        return x, hidden

# Create environment
# Create replay buffer
# Create network for Q(s, a)
# Create target network
# Create optimizer
def create_everything(seed):
    utils.seed.seed(seed)
    env = utils.envs.TimeLimit(utils.envs.PartiallyObservableCartPole(), 200)
    test_env = utils.envs.TimeLimit(utils.envs.PartiallyObservableCartPole(), 200)
    buf = utils.buffers.ReplayBuffer(BUFSIZE, recurrent=True, sequence_length=SEQUENCE_LENGTH)
    Q = DRQN().to(DEVICE)
    Qt = DRQN().to(DEVICE)
    OPT = torch.optim.Adam(Q.parameters(), lr = LEARNING_RATE)
    return env, test_env, buf, Q, Qt, OPT

# Create epsilon-greedy policy
def policy(env, obs, hidden):

    global EPSILON, EPSILON_END, STEPS_MAX, Q
    obs = t.f(obs).view(1, 1, -1)  # Add batch and sequence dimensions

    # With probability EPSILON, choose a random action
    if np.random.rand() < EPSILON:
        action = np.random.randint(ACT_N)
        # Get the next hidden state, even if we take a random action
        with torch.no_grad():
            _, new_hidden = Q(obs, hidden)
    else:
        with torch.no_grad():
            qvalues, new_hidden = Q(obs, hidden)
            action = torch.argmax(qvalues).item()
    
    # Epsilon update rule
    EPSILON = max(EPSILON_END, EPSILON - (1.0 / STEPS_MAX))
    
    return action, new_hidden


# Update networks
def update_networks(epi, buf, Q, Qt, OPT):
    
    S, A, R, S2, D = buf.sample(MINIBATCH_SIZE, t)
    
    # Get Q(s, a) for every (s, a) in the minibatch
    qvalues, _ = Q(S, None)
    qvalues = qvalues.gather(2, A.unsqueeze(2)).squeeze(2)

    # Get max_a' Q(s', a') for every (s') in the minibatch
    q2values, _ = Qt(S2, None)
    q2values = torch.max(q2values, dim=2).values

    # If done, 
    #   y = r(s, a)
    # If not done,
    #   y = r(s, a) + GAMMA * max_a' Q(s', a')
    targets = R + GAMMA * q2values * (1-D)

    # Detach y since it is the target.
    loss = torch.nn.MSELoss()(targets.detach(), qvalues)

    # Backpropagation
    OPT.zero_grad()
    loss.backward()
    OPT.step()

    # Update target network
    if epi%TARGET_NETWORK_UPDATE_FREQ==0:
        Qt.load_state_dict(Q.state_dict())

    return loss.item()


# Play episodes
# Training function
def train(seed):

    global EPSILON, Q
    print("Seed=%d" % seed)

    # Create environment, buffer, Q, Q target, optimizer
    env, test_env, buf, Q, Qt, OPT = create_everything(seed)

    # epsilon greedy exploration
    EPSILON = STARTING_EPSILON

    testRs = [] 
    last25testRs = []
    print("Training:")
    pbar = tqdm.trange(EPISODES)
    for epi in pbar:

        # Play an episode and log episodic reward
        # The play_episode_rb function is modified to not require the buffer to be passed
        S, A, R = utils.envs.play_episode_rb(env, policy, buf)
        
        # Train after collecting sufficient experience
        if len(buf.buf) >= MINIBATCH_SIZE:

            # Train for TRAIN_EPOCHS
            for tri in range(TRAIN_EPOCHS): 
                update_networks(epi, buf, Q, Qt, OPT)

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
    plt.fill_between(range(len(mean)), np.maximum(mean-std, 0), np.minimum(mean+std,200), color=color, alpha=0.3)

if __name__ == "__main__":

    # Train for different seeds
    curves = []
    for seed in SEEDS:
        curves += [train(seed)]

    # Plot the curve for the given seeds
    plot_arrays(curves, 'b', 'drqn')
    plt.legend(loc='best')
    plt.savefig('drqn_performance.png')
    plt.show()