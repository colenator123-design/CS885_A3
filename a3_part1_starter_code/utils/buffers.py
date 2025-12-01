import collections
import numpy as np
import random
import torch

# Replay buffer
class ReplayBuffer:
    
    # create replay buffer of size N
    def __init__(self, N, recurrent=False, sequence_length=8):
        self.recurrent = recurrent
        self.sequence_length = sequence_length
        self.buf = collections.deque(maxlen = N)
    
    # add: add a transition or an episode
    def add(self, *args):
        if self.recurrent:
            self.buf.append(args[0]) # Add a whole episode
        else:
            self.buf.append(args) # Add a transition
    
    # sample: return minibatch of size n
    def sample(self, n, t):
        if self.recurrent:
            # Sample n episodes
            episodes = random.sample(self.buf, n)
            
            S, A, R, S2, D = [], [], [], [], []

            for episode in episodes:
                # Randomly sample a subsequence of length `sequence_length`
                start_idx = random.randint(0, len(episode) - self.sequence_length)
                sequence = episode[start_idx : start_idx + self.sequence_length]
                
                s, a, r, s2, d = zip(*sequence)

                S.append(s)
                A.append(a)
                R.append(r)
                S2.append(s2)
                D.append(d)

            # Convert to tensors. The shape should be (batch_size, seq_len, ...)
            S_t = t.f(S)
            if isinstance(A[0][0], int):
                A_t = t.l(A)
            else:
                A_t = t.f(A)
            R_t = t.f(R)
            S2_t = t.f(S2)
            D_t = t.i(D)
            
            return S_t, A_t, R_t, S2_t, D_t
        else:
            minibatch = random.sample(self.buf, n)
            S, A, R, S2, D = [], [], [], [], []
            
            for mb in minibatch:
                s, a, r, s2, d = mb
                S.append(s); A.append(a); R.append(r); S2.append(s2); D.append(d)

            if type(A[0]) == int:
                return t.f(S), t.l(A), t.f(R), t.f(S2), t.i(D)
            elif type(A[0]) == float:
                return t.f(S), t.f(A), t.f(R), t.f(S2), t.i(D)
            else:
                return t.f(S), torch.stack(A), t.f(R), t.f(S2), t.i(D)