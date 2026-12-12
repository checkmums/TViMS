import random
import math
import matplotlib.pyplot as plt


SEED = 42
N = 500

random.seed(SEED)

inside = 0
errors = []

for i in range(1, N + 1):
    x = random.uniform(0, 1)
    y = random.uniform(0, 1)

    if x ** 2 + y ** 2 <= 1:
        inside += 1

    pi_pribliz = 4 * inside / i
    errors.append(abs(pi_pribliz - math.pi))

print(f"Приближённое значение pi: {pi_pribliz}")
print(f"Точное значение pi:       {math.pi}")
print(f"Абсолютная ошибка:         {errors[-1]}")

plt.style.use("dark_background")
plt.plot(range(1, N + 1), errors, color="red")
plt.xlabel("Количество точек")
plt.ylabel("Абсолютная ошибка")
plt.title("Зависимость ошибки оценки pi от количества точек")
plt.grid()
plt.show()
