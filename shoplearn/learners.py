import numpy as np


def bellman_backup(p_next, reward, mask, v, gamma):
    """Compute the Bellman backup for each state-action pair."""
    q = reward + gamma * (p_next @ v).T
    return q


def epsilon_greedy(q, state, epsilon, mask, rng):
    """Choose a legal action using epsilon-greedy exploration."""
    legal_actions = np.flatnonzero(mask[state])

    if rng.random() < epsilon:
        return int(rng.choice(legal_actions))

    return int(legal_actions[np.argmax(q[state, legal_actions])])


def q_update(q, state, action, reward, next_state, alpha, gamma, mask):
    """Update one state-action value using Q-learning."""
    next_actions = np.flatnonzero(mask[next_state])
    best_next = np.max(q[next_state, next_actions])

    target = reward + gamma * best_next
    q[state, action] += alpha * (target - q[state, action])
