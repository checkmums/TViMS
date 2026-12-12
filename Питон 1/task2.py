import random
import matplotlib.pyplot as plt


SEED = 42
ROWS = 20
COLS = 20
EXPERIMENTS = 500
P_VALUES = [i / 20 for i in range(21)]
#P_VALUES = [0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00]

random.seed(SEED)


def has_percolation(p):
    field = [[random.random() < p for _ in range(COLS)] for _ in range(ROWS)]

    stack = [(0, col) for col in range(COLS) if field[0][col]]
    visited = set(stack)

    while stack:
        row, col = stack.pop()

        if row == ROWS - 1:
            return True

        neighbors = [
            (row - 1, col),
            (row + 1, col),
            (row, col - 1),
            (row, col + 1),
        ]

        for new_row, new_col in neighbors:
            if 0 <= new_row < ROWS and 0 <= new_col < COLS and field[new_row][new_col] and (new_row, new_col) not in visited:
                visited.add((new_row, new_col))
                stack.append((new_row, new_col))

    return False


probabilities = []

for p in P_VALUES:
    successes = 0

    for _ in range(EXPERIMENTS):
        if has_percolation(p):
            successes += 1

    probability = successes / EXPERIMENTS
    probabilities.append(probability)
    print(f"p = {p:.2f}, вероятность перколяции = {probability:.3f}")

plt.style.use("dark_background")
plt.plot(P_VALUES, probabilities, color="red", marker="s")
plt.xlabel("Вероятность проходимости клетки p")
plt.ylabel("Вероятность перколяции")
plt.title(f"Перколяция на поле {ROWS} x {COLS}")
plt.grid()
plt.show()
