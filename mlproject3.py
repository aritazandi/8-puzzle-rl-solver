import heapq
import time


class EightPuzzle:
    def __init__(self, initial_state):
        # تعریف حالت هدف (اعداد 1 تا 8 و سپس 0)
        self.goal_state = ((1, 2, 3), (4, 5, 6), (7, 8, 0))
        self.initial_state = initial_state

    def find_blank(self, state):
        """یافتن سطر و ستون خانه خالی (0)"""
        for r in range(3):
            for c in range(3):
                if state[r][c] == 0:
                    return r, c

    def h1_misplaced(self, state):
        count = 0
        for r in range(3):
            for c in range(3):
                value = state[r][c]
                # اگر کاشی خالی نباشد و با هدف متفاوت باشد
                if value != 0 and value != self.goal_state[r][c]:
                    count += 1
        return count

    def h2_manhattan(self, state):
        distance = 0
        for r in range(3):
            for c in range(3):
                value = state[r][c]
                if value != 0:
                    # پیدا کردن مختصات هدف برای این عدد
                    # عدد 1 در (0,0)، عدد 2 در (0,1) و ...
                    target_r = (value - 1) // 3
                    target_c = (value - 1) % 3
                    distance += abs(r - target_r) + abs(c - target_c)
        return distance
    
    def get_successors(self, state):
        """تولید تمام حالات مجاور مجاز"""
        successors = []
        r, c = self.find_blank(state)
        
        # تعریف حرکت‌ها: (تغییر سطر، تغییر ستون، نام حرکت)
        # بالا، پایین، چپ، راست
        moves = [(-1, 0, 'Up'), (1, 0, 'Down'), (0, -1, 'Left'), (0, 1, 'Right')]

        for dr, dc, action in moves:
            nr, nc = r + dr, c + dc
            if 0 <= nr < 3 and 0 <= nc < 3: # بررسی شرط مجاز بودن حرکت
                new_state = [list(row) for row in state]
                new_state[r][c], new_state[nr][nc] = new_state[nr][nc], new_state[r][c]
                successors.append((tuple(tuple(row) for row in new_state), action))
        return successors

    def is_goal(self, state):
        return state == self.goal_state


def a_star_search(puzzle, initial_state, heuristic_type='manhattan'):
    # انتخاب تابع هیوریستیک
    h_func = puzzle.h2_manhattan if heuristic_type == 'manhattan' else puzzle.h1_misplaced
    
    # Priority Queue شامل: (f_score, cost_so_far, current_state, path)
    # f(n) = g(n) + h(n)
    start_h = h_func(initial_state)
    frontier = [(start_h, 0, initial_state, [])]
    
    visited = {initial_state: 0} # ذخیره کمترین هزینه برای هر حالت
    nodes_expanded = 0
    
    start_time = time.time()
    
    while frontier:
        f, g, current_state, path = heapq.heappop(frontier)
        nodes_expanded += 1
        
        if puzzle.is_goal(current_state):
            end_time = time.time()
            return path, nodes_expanded, end_time - start_time
        
        for neighbor, action in puzzle.get_successors(current_state):
            new_g = g + 1
            
            # اگر حالت جدید است یا مسیر کوتاه‌تری پیدا کردیم
            if neighbor not in visited or new_g < visited[neighbor]:
                visited[neighbor] = new_g
                new_f = new_g + h_func(neighbor)
                heapq.heappush(frontier, (new_f, new_g, neighbor, path + [action]))
                
    return None, nodes_expanded, time.time() - start_time

if __name__ == "__main__":
    # دیکشنری حالات مختلف
    states = {
        "Easy (1 move)": ((1, 2, 3), (4, 5, 0), (7, 8, 6)),
        "Hard (20 moves)": ((7, 2, 4), (5, 0, 6), (8, 3, 1))
    }

    # حلقه برای پیمایش روی تمام حالت‌های موجود در دیکشنری
    for name, current_state in states.items():
        print(f"\n{'#'*50}")
        print(f"Running Puzzle: {name}")
        print(f"{'#'*50}")

        # ساخت نمونه کلاس با حالت جاری
        puzzle = EightPuzzle(current_state)

        # 1. حل با هیوریستیک منهتن (Manhattan)
        print("--- Solving with A* (Manhattan) ---")
        path_m, nodes_m, dur_m = a_star_search(puzzle, current_state, 'manhattan')
        
        if path_m is not None:
            print(f"Time: {dur_m:.5f} sec")
            print(f"Nodes Expanded: {nodes_m}")
            print(f"Path Length: {len(path_m)}")
            print(f"Actions: {path_m}")
        else:
            print("No solution found.")

        print("-" * 30)

        # 2. حل با هیوریستیک کاشی‌های نابجا (Misplaced Tiles)
        print("--- Solving with A* (Misplaced Tiles) ---")
        path_p, nodes_p, dur_p = a_star_search(puzzle, current_state, 'misplaced')
        
        if path_p is not None:
            print(f"Time: {dur_p:.5f} sec")
            print(f"Nodes Expanded: {nodes_p}")
            print(f"Path Length: {len(path_p)}")
            print(f"Actions: {path_p}") # اگر مایل بودید مسیر این هم چاپ شود
        else:
            print("No solution found.")
