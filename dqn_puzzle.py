import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from collections import deque
from gymm import EightPuzzleEnv
import matplotlib.pyplot as plt

# 1. طراحی شبکه عصبی (Neural Network)
class DQN(nn.Module):
    def __init__(self, state_size, action_size):
        super(DQN, self).__init__()
        self.fc1 = nn.Linear(state_size, 128)  # لایه اول
        self.fc2 = nn.Linear(128, 64)          # لایه دوم
        self.fc3 = nn.Linear(64, action_size)  # لایه خروجی

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)  # خروجی: Q(s,a) برای هر عمل


# 2. کلاس عامل DQN
class DQNAgent:
    def __init__(self, state_size, action_size):
        self.state_size = state_size
        self.action_size = action_size
        
        # --- هایپرپارامترها ---
        self.memory = deque(maxlen=2000)     # Replay Buffer Size
        self.gamma = 0.95                    # Discount Factor
        self.epsilon = 1.0                   # Initial Exploration Rate
        self.epsilon_min = 0.01              # Minimum Exploration Rate
        self.epsilon_decay = 0.995           # Epsilon Decay Rate
        self.learning_rate = 0.001           # Learning Rate (alpha)
        self.batch_size = 32                 # Batch Size for training
        self.target_update_freq = 10         # Target Network Update Frequency
        
        # انتخاب دستگاه (GPU یا CPU)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        
        # ایجاد شبکه اصلی و شبکه هدف
        self.model = DQN(state_size, action_size).to(self.device)
        self.target_model = DQN(state_size, action_size).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)
        
        # کپی وزن‌ها به شبکه هدف
        self.update_target_model()

    def update_target_model(self):
        """کپی کردن وزن‌های شبکه اصلی به شبکه هدف"""
        self.target_model.load_state_dict(self.model.state_dict())

    def remember(self, state, action, reward, next_state, done):
        """ذخیره تجربه در Replay Buffer"""
        self.memory.append((state, action, reward, next_state, done))

    def act(self, state):
        """انتخاب عمل با سیاست epsilon-greedy"""
        # اکتشاف (Exploration)
        if np.random.rand() <= self.epsilon:
            return random.randrange(self.action_size)
        
        # استخراج (Exploitation)
        state = torch.FloatTensor(state).to(self.device)
        with torch.no_grad():
            q_values = self.model(state)
        return torch.argmax(q_values).item()

    def replay(self):
        """آموزش شبکه با استفاده از Experience Replay"""
        # اگر حافظه کافی نیست، آموزش نده
        if len(self.memory) < self.batch_size:
            return
        
        # نمونه‌برداری تصادفی از Replay Buffer
        minibatch = random.sample(self.memory, self.batch_size)
        states, actions, rewards, next_states, dones = zip(*minibatch)

        # تبدیل به تنسورهای PyTorch
        states = torch.FloatTensor(np.array(states)).to(self.device)
        actions = torch.LongTensor(np.array(actions)).to(self.device)
        rewards = torch.FloatTensor(np.array(rewards)).to(self.device)
        next_states = torch.FloatTensor(np.array(next_states)).to(self.device)
        dones = torch.FloatTensor(np.array(dones)).to(self.device)

        # محاسبه Q Target با استفاده از Target Network
        with torch.no_grad():
            next_q_values = self.target_model(next_states).max(1)[0]
            targets = rewards + (1 - dones) * self.gamma * next_q_values

        # محاسبه Q Current از شبکه اصلی
        current_q_values = self.model(states).gather(1, actions.unsqueeze(1))

        # محاسبه Loss و به‌روزرسانی شبکه
        loss = nn.MSELoss()(current_q_values.squeeze(), targets)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # کاهش تدریجی epsilon
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

        return loss.item()

# 3. تابع اصلی آموزش
def train_dqn(initial_state, n_episodes=500, max_steps=200):
    """آموزش DQN روی حالت شروع مشخص"""
    env = EightPuzzleEnv(initial_state=initial_state)
    agent = DQNAgent(state_size=9, action_size=4)
    
    rewards_history = []
    loss_history = []
    
    print(f"\nStarting DQN Training for {n_episodes} episodes...")
    print("="*60)
    
    for e in range(n_episodes):
        state, _ = env.reset()
        state = state.flatten()
        total_reward = 0
        episode_loss = []
        
        for time in range(max_steps):
            # انتخاب عمل
            action = agent.act(state)
            
            # اجرای عمل در محیط
            next_state, reward, done, _, _ = env.step(action)
            next_state = next_state.flatten()
            
            # ذخیره تجربه
            agent.remember(state, action, reward, next_state, done)
            
            state = next_state
            total_reward += reward
            
            # آموزش شبکه
            loss = agent.replay()
            if loss is not None:
                episode_loss.append(loss)
            
            if done:
                break
        
        rewards_history.append(total_reward)
        if episode_loss:
            loss_history.append(np.mean(episode_loss))
        
        # به‌روزرسانی دوره‌ای Target Network
        if (e + 1) % agent.target_update_freq == 0:
            agent.update_target_model()
        
        # نمایش پیشرفت
        if (e + 1) % (n_episodes // 10) == 0:
            avg_reward = np.mean(rewards_history[-100:]) if len(rewards_history) >= 100 else np.mean(rewards_history)
            print(f"Episode {e+1}/{n_episodes} | Epsilon: {agent.epsilon:.3f} | Avg Reward: {avg_reward:.2f}")

    print("\nTraining Finished!")
    print("="*60)
    
    return agent, rewards_history, loss_history

# 4. ارزیابی مدل
def evaluate_dqn(agent, initial_state, test_episodes=50, max_steps=100):
    """ارزیابی عملکرد DQN"""
    print(f"\nStarting Evaluation ({test_episodes} episodes)...")
    print("="*60)
    
    env = EightPuzzleEnv(initial_state=initial_state)
    agent.epsilon = 0.0  # غیرفعال کردن اکتشاف
    
    total_test_steps = 0
    success_count = 0
    steps_list = []

    for e in range(test_episodes):
        state, _ = env.reset()
        state = state.flatten()
        done = False
        steps = 0
        
        while not done and steps < max_steps:
            action = agent.act(state)
            next_state, reward, done, _, _ = env.step(action)
            state = next_state.flatten()
            steps += 1
            
        if done:
            success_count += 1
            steps_list.append(steps)
            total_test_steps += steps

    # محاسبه نتایج
    success_rate = (success_count / test_episodes) * 100
    avg_steps = np.mean(steps_list) if steps_list else 0

    print(f"\nTest Results:")
    print(f"  Success Rate: {success_rate}%")
    print(f"  Successful Episodes: {success_count}/{test_episodes}")
    print(f"  Average Steps to Goal: {avg_steps:.2f}")
    print("="*60)
    
    return success_rate, avg_steps


# 5. نمایش نمودار یادگیری
def plot_training_results(rewards_history, loss_history, title="DQN Training"):
    """رسم نمودارهای آموزش"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4))
    
    # نمودار پاداش
    ax1.plot(rewards_history, color='blue', alpha=0.3, label='Raw Reward')
    window = 50
    if len(rewards_history) >= window:
        moving_avg = np.convolve(rewards_history, np.ones(window)/window, mode='valid')
        ax1.plot(moving_avg, color='red', label=f'Moving Avg ({window} eps)')
    ax1.set_title(f'{title} - Rewards')
    ax1.set_xlabel('Episodes')
    ax1.set_ylabel('Total Reward')
    ax1.legend()
    ax1.grid(True)
    
    # نمودار Loss
    if loss_history:
        ax2.plot(loss_history, color='green', alpha=0.6)
        ax2.set_title(f'{title} - Loss')
        ax2.set_xlabel('Episodes')
        ax2.set_ylabel('Loss')
        ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig(f'{title.replace(" ", "_")}.png')
    
if __name__ == "__main__":
    print("Deep Q-Network (DQN) for Eight Puzzle")
    
    # دیکشنری حالات مختلف
    scenarios = {
        "Easy State": [[1, 2, 3], [4, 5, 0], [7, 8, 6]],
        "Hard State": [[2, 3, 0], [1, 5, 6], [4, 7, 8]]
    }
    
    # آموزش و ارزیابی هر سناریو
    for name, initial_state in scenarios.items():
        print(f"Scenario: {name}")
        
        # تنظیم پارامترها بر اساس دشواری
        n_episodes = 500 if "Easy" in name else 800
        max_steps = 100 if "Easy" in name else 200
        
        # آموزش
        agent, rewards, losses = train_dqn(initial_state, n_episodes, max_steps)
        
        # رسم نمودارها
        plot_training_results(rewards, losses, f"DQN - {name}")
        
        # ارزیابی
        evaluate_dqn(agent, initial_state, test_episodes=50)
    
    print("All scenarios completed!")
    plt.show()