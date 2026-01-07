import gymnasium as gym
from gymnasium import spaces
import numpy as np

class EightPuzzleEnv(gym.Env):
    def __init__(self, initial_state):
        super(EightPuzzleEnv, self).__init__()
        self.initial_state = np.array(initial_state, dtype=np.uint8)
        # تعریف فضای اعمال: 4 عمل گسسته [cite: 78]
        self.action_space = spaces.Discrete(4)
        
        # تعریف فضای مشاهده: ماتریس 3x3 با مقادیر 0 تا 8 [cite: 85, 88]
        self.observation_space = spaces.Box(low=0, high=8, shape=(3, 3), dtype=np.uint8)
        
        self.state = np.array(initial_state)
        self.goal_state = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 0]])
        
    def reset(self, seed=None, options=None):
        """بازگرداندن محیط به حالت اولیه"""
        super().reset(seed=seed)
        self.state = np.array(self.initial_state, dtype=np.uint8).copy()
        return self.state, {}

    def step(self, action):
        """اجرای یک حرکت و دریافت نتیجه"""
        self.state = self.state.copy()
        
        # پیدا کردن موقعیت خانه خالی (0)
        r, c = np.where(self.state == 0)
        r, c = int(r[0]), int(c[0])  
        
        # نگاشت اعداد به حرکت‌ها
        # 0: Up, 1: Down, 2: Left, 3: Right
        moves = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1)}
        dr, dc = moves[action]
        nr, nc = r + dr, c + dc

        reward = -1  # پاداش پیش‌فرض برای هر حرکت
        terminated = False
        
        # بررسی اینکه حرکت مجاز است یا خیر
        if 0 <= nr < 3 and 0 <= nc < 3:
            # جابجایی خانه خالی با کاشی مجاور
            self.state[r, c], self.state[nr, nc] = self.state[nr, nc], self.state[r, c]
            
            # بررسی رسیدن به حالت هدف
            if np.array_equal(self.state, self.goal_state):
                reward = 100
                terminated = True
        else:
            # جریمه برای حرکت غیرمجاز (خروج از مرز)
            reward = -10

        return self.state, reward, terminated, False, {}
    
    def render(self):
        """نمایش حالت فعلی"""
        print(self.state)

if __name__ == "__main__":
    # تعریف حالات و حرکات بهینه برای رسیدن به هدف
    # این حرکات بر اساس خروجی الگوریتم A* شما در بخش اول است 
    test_scenarios = {
        "Easy (1 move)": {
            "state": [[1, 2, 3], [4, 5, 0], [7, 8, 6]],
            "actions": [1]  # Down
        },
        "Medium (6 moves)": {
            "state": [[2, 3, 0], [1, 5, 6], [4, 7, 8]],
            "actions": [2, 2, 1, 1, 3,3] # نمونه حرکات فرضی برای رسیدن به هدف
        }
    }

    for name, data in test_scenarios.items():
        print(f"EXECUTING OPTIMAL PATH: {name}")
        
        env = EightPuzzleEnv(initial_state=data["state"])
        state, info = env.reset()
        
        print("Initial Configuration:")
        env.render()

        total_reward = 0
        
        for i, action in enumerate(data["actions"]):
            next_state, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            
            action_names = {0: "Up", 1: "Down", 2: "Left", 3: "Right"}
            print(f"Step {i+1} | Action: {action_names[action]} | Reward: {reward}")
            env.render()
            
            if terminated:
                print(f"\nGOAL REACHED! Total Reward: {total_reward}")
                break
