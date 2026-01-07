import numpy as np
import random
from gymm import EightPuzzleEnv  # ⭐ تغییر از gymm به eight_puzzle_env
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def get_state_key(state):
    """تبدیل ماتریس به یک رشته تخت برای استفاده به عنوان کلید در دیکشنری"""
    return tuple(state.flatten())

class QLearningAgent:
    def __init__(self, action_space, alpha=0.1, gamma=0.95, epsilon=1.0, epsilon_decay=0.9995, min_epsilon=0.01):
        self.q_table = {} 
        self.action_space = action_space
        self.alpha = alpha              # Learning Rate
        self.gamma = gamma              # Discount Factor
        self.epsilon = epsilon          # Exploration Rate
        self.epsilon_decay = epsilon_decay
        self.min_epsilon = min_epsilon

    def choose_action(self, state):
        """انتخاب عمل با سیاست epsilon-greedy"""
        state_key = get_state_key(state)
        
        # اکتشاف (Exploration)
        if random.random() < self.epsilon:
            return self.action_space.sample()
        
        # استخراج (Exploitation) - انتخاب بهترین عمل
        if state_key not in self.q_table:
            return self.action_space.sample()
        return np.argmax(self.q_table[state_key])

    def update_q(self, state, action, reward, next_state, done):
        """به‌روزرسانی جدول Q با فرمول Q-Learning"""
        state_key = get_state_key(state)
        next_state_key = get_state_key(next_state)

        # مقداردهی اولیه برای حالت‌های جدید
        if state_key not in self.q_table:
            self.q_table[state_key] = np.zeros(self.action_space.n)
        if next_state_key not in self.q_table:
            self.q_table[next_state_key] = np.zeros(self.action_space.n)

        # فرمول Q-Learning:
        # Q(s,a) ← Q(s,a) + α[r + γ·max(Q(s',a')) - Q(s,a)]
        old_value = self.q_table[state_key][action]
        next_max = np.max(self.q_table[next_state_key])
        
        if done:
            target = reward
        else:
            target = reward + self.gamma * next_max
            
        self.q_table[state_key][action] = old_value + self.alpha * (target - old_value)

scenarios = {
    "Easy State": [[1, 2, 3], [4, 5, 0], [7, 8, 6]],  # 1 حرکت تا goal (Down)
    "Hard State": [[2, 3, 0], [1, 5, 6], [4, 7, 8]]   # 6 حرکت تا goal
}

def run_scenario(name, initial_state):
    print(f"Starting Scenario: {name}")
    
    # 1. تنظیم محیط و عامل
    env = EightPuzzleEnv(initial_state=initial_state)
    
    if "Easy" in name:
        n_episodes = 5000
        max_steps = 50
        alpha = 0.5     
        gamma = 0.95   
        epsilon_decay = 0.9995  
        min_epsilon = 0.1  
    else:  # Hard
        n_episodes = 20000
        max_steps = 200
        alpha = 0.3
        gamma = 0.9
        epsilon_decay = 0.9998
        min_epsilon = 0.1
    
    agent = QLearningAgent(
        env.action_space, 
        alpha=alpha, 
        gamma=gamma, 
        epsilon=1.0,
        epsilon_decay=epsilon_decay,
        min_epsilon=min_epsilon  
    )
    
    rewards_history = []
    success_count = 0
    
    # 2. حلقه آموزش (Training Phase)
    print(f"Training for {n_episodes} episodes...")
    print(f"Parameters: alpha={alpha}, gamma={gamma}, epsilon_decay={epsilon_decay}")
    
    for ep in range(n_episodes):
        state, _ = env.reset()
        done = False
        total_reward = 0
        
        for step in range(max_steps):
            action = agent.choose_action(state)
            next_state, reward, done, _, _ = env.step(action)
            
            agent.update_q(state, action, reward, next_state, done)
            
            state = next_state
            total_reward += reward
            
            if done:
                success_count += 1
                break
        
        rewards_history.append(total_reward)
        
        # کاهش تدریجی epsilon
        agent.epsilon = max(agent.min_epsilon, agent.epsilon * agent.epsilon_decay)
        
        if (ep + 1) % 500 == 0:
            recent_success = sum(1 for r in rewards_history[-500:] if r > 0)
            success_rate = (recent_success / 500) * 100
            avg_reward = np.mean(rewards_history[-500:])
            print(f"Episode {ep + 1}/{n_episodes} | Success Rate: {success_rate:.1f}% | Avg Reward: {avg_reward:.1f} | Epsilon: {agent.epsilon:.4f}")

    # آمار کلی آموزش
    overall_success = (success_count / n_episodes) * 100
    print(f"\n✓ Training Completed!")
    print(f"  Total Successes: {success_count}/{n_episodes} ({overall_success:.1f}%)")
    print(f"  Q-Table Size: {len(agent.q_table)} states explored")

    # 3. رسم نمودار یادگیری
    plt.figure(figsize=(12, 5))
    
    # نمودار 1: Rewards
    plt.subplot(1, 2, 1)
    plt.plot(rewards_history, color='blue', alpha=0.3, label='Raw Reward')
    
    window = 100
    if len(rewards_history) >= window:
        moving_avg = np.convolve(rewards_history, np.ones(window)/window, mode='valid')
        plt.plot(range(window-1, len(rewards_history)), moving_avg, color='red', linewidth=2, label=f'Moving Avg ({window})')
    
    plt.title(f'Learning Curve: {name}')
    plt.xlabel('Episodes')
    plt.ylabel('Total Reward')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # نمودار 2: Success Rate
    plt.subplot(1, 2, 2)
    success_per_ep = [1 if r > 0 else 0 for r in rewards_history]
    if len(success_per_ep) >= window:
        success_rate = np.convolve(success_per_ep, np.ones(window)/window, mode='valid') * 100
        plt.plot(range(window-1, len(success_per_ep)), success_rate, color='green', linewidth=2)
    
    plt.title(f'Success Rate: {name}')
    plt.xlabel('Episodes')
    plt.ylabel('Success Rate (%)')
    plt.ylim([0, 105])
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    filename = f'learning_curve_{name.replace(" ", "_")}.png'
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    print(f" Plot saved: {filename}")
    plt.close()
    
    # 4. فاز ارزیابی (Testing Phase)
    successes = 0
    steps_list = []
    test_count = 50
    
    print(f"\n{'='*40}")
    print(f"Testing Phase: {name}")
    print(f"{'='*40}")
    
    agent.epsilon = 0.0  # غیرفعال کردن اکتشاف
    
    for test_ep in range(test_count):
        state, _ = env.reset()
        done = False
        steps = 0
        
        for _ in range(100):
            state_key = get_state_key(state)
            
            # انتخاب بهترین عمل (Greedy Policy)
            if state_key in agent.q_table:
                action = np.argmax(agent.q_table[state_key])
            else:
                action = env.action_space.sample()
            
            state, _, done, _, _ = env.step(action)
            steps += 1
            
            if done:
                successes += 1
                steps_list.append(steps)
                break
    
    # محاسبه و نمایش نتایج
    success_rate = (successes / test_count) * 100
    avg_steps = np.mean(steps_list) if steps_list else 0
    
    print(f"Test Results:")
    print(f"  Success Rate: {success_rate}%")
    print(f"  Successful Episodes: {successes}/{test_count}")
    if avg_steps > 0:
        print(f"  Average Steps to Goal: {avg_steps:.2f}")
    else:
        print(f"  Average Steps to Goal: N/A (no successful episodes)")

    # 5. نمایش یک مسیر نمونه (Sample Path)
    if successes > 0:
        print(f"\n{'='*40}")
        print(f"Sample Solution Path:")
        print(f"{'='*40}")
        
        state, _ = env.reset()
        done = False
        path_actions = []
        action_map = {0: 'Up', 1: 'Down', 2: 'Left', 3: 'Right'}
        
        steps = 0
        max_path_steps = 100
        
        while not done and steps < max_path_steps:
            state_key = get_state_key(state)
            
            if state_key in agent.q_table:
                action = np.argmax(agent.q_table[state_key])
            else:
                action = env.action_space.sample()
                
            path_actions.append(action_map[action])
            state, _, done, _, _ = env.step(action)
            steps += 1
        
        if done:
            print(f"Solution Found!")
            print(f"  Path Length: {len(path_actions)}")
            print(f"  Actions: {' → '.join(path_actions)}")
        else:
            print(f"No solution found within {max_path_steps} steps")
    else:
        print(f"\nNo successful test episodes to show sample path")


# --- اجرای اصلی برنامه ---
if __name__ == "__main__":
    print("Q-Learning for Eight Puzzle")
    
    # حلقه روی تمام سناریوها
    for name, state in scenarios.items():
        run_scenario(name, state)
    
    print("All scenarios completed!")
