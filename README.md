# 8-Puzzle Solver: A* Search vs Reinforcement Learning

This project implements and compares three different approaches to solve the classic 8-Puzzle problem: A* Search with two heuristics, Q-Learning, and Deep Q-Network (DQN).

## Problem Description

The 8-Puzzle is a 3×3 grid with 8 numbered tiles (1-8) and one empty space (0). The goal is to rearrange tiles from an initial state to the target configuration by sliding adjacent tiles into the empty space.

**Goal State:**
```
1 2 3
4 5 6
7 8 0
```

## What's Included

### 1. A* Search Algorithm (`mlproject3.py`)
Implements A* search with two heuristics:
- **Manhattan Distance**: Sum of distances of each tile from its goal position
- **Misplaced Tiles**: Count of tiles not in correct position

Outputs optimal path, nodes expanded, and execution time for comparison.

### 2. Custom Gymnasium Environment (`gymm.py`)
A custom OpenAI Gymnasium environment for the 8-Puzzle that supports:
- 4 discrete actions (Up, Down, Left, Right)
- State observation as 3×3 numpy array
- Reward system: -1 per move, +100 for goal, -10 for invalid moves

### 3. Q-Learning (`q_learning_puzzle.py`)
Tabular reinforcement learning implementation with:
- Epsilon-greedy exploration strategy
- Configurable hyperparameters (learning rate, discount factor, epsilon decay)
- Training for 5,000-20,000 episodes
- Learning curve visualization and test evaluation

### 4. Deep Q-Network (`dqn_puzzle.py`)
Neural network-based RL with:
- 3-layer fully connected network (9 → 128 → 64 → 4)
- Experience replay buffer
- Target network for stable training
- PyTorch implementation with GPU support


## Results

Each algorithm outputs:
- **A***: Optimal path, nodes expanded, execution time
- **Q-Learning**: Success rate, average steps to goal, learning curves
- **DQN**: Training loss, reward history, test performance

## Requirements

- Python 3.8+
- PyTorch 2.0+
- NumPy
- Gymnasium
- Matplotlib
