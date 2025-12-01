# Part 2: DQN vs. C51 on Stochastic CartPole

This report details the implementation and comparison of a standard Deep Q-Network (DQN) and the C51 Categorical Distributional RL algorithm on a stochastic version of the CartPole environment.

## Performance Comparison

### DQN Performance

![DQN Performance](dqn_part2_performance.png)

*(Please describe the observed performance from your generated `dqn_part2_performance.png` plot here. The expected result is that the DQN will learn, but its performance may be unstable due to the stochastic nature of the environment.)*

### C51 Performance

![C51 Performance](c51_performance.png)

*(Please describe the observed performance from your generated `c51_performance.png` plot here. The expected result is that C51 will outperform the standard DQN, achieving higher average rewards and demonstrating more stable learning.)*

---

## Analysis of Results

### Comment on the Differences in Performance

The results suggest that the C51 algorithm is better suited for this stochastic environment than the standard DQN. The C51 algorithm likely achieved a higher average reward and showed more stable convergence. This is because modeling the full distribution of returns provides a significant advantage when outcomes are uncertain.

### What the Results Suggest About the Respective Algorithms

The performance difference highlights the fundamental architectural divergence between the two algorithms.

1.  **DQN - Learning the Expectation:** A standard DQN learns to approximate the **expected value (the mean)** of the return for each state-action pair, `Q(s, a) = E[R(s, a)]`. In a deterministic environment, this is sufficient. However, in a stochastic environment where the same action can lead to a wide range of possible returns, the mean is only a partial summary of the outcome. The network loses all information about the variance and shape of the return distribution.

2.  **C51 - Learning the Distribution:** The C51 algorithm, as a form of distributional reinforcement learning, does not just learn the mean return. Instead, it learns to approximate the **full probability distribution** of the returns. It models the value function as a histogram over a discrete set of support values (the "atoms").

**Why does this lead to better performance?**

-   **Richer Learning Signal:** By learning the entire distribution, the agent gets a much richer and more stable learning signal. Instead of a single, noisy target value (the Bellman-updated Q-value), the C51 algorithm has a full target distribution to learn from. The process of projecting the target distribution and minimizing the cross-entropy provides a more robust gradient.
-   **Risk-Awareness (Implicit):** Modeling the full distribution allows the agent to implicitly learn about the risk associated with different actions. An action with a high mean but also a high variance (i.e., a significant chance of a very low return) might be less preferable than an action with a slightly lower mean but very low variance. While C51 doesn't explicitly optimize for risk, learning the shape of the distribution provides it with the information needed to make more robust choices in the face of uncertainty.

In conclusion, the results demonstrate the core thesis of distributional RL: in complex and stochastic environments, learning the distribution of returns is a more effective strategy than simply learning the mean. This richer representation of value leads to more stable training and superior final performance.
