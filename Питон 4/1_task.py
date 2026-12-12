import numpy as np
import matplotlib.pyplot as plt
from math import factorial

rng = np.random.default_rng(42)


# ---------- Три алгоритма ----------

def bernoulli(lam, n, N):
    counts, distances = [], []
    p = lam / n

    for _ in range(N):
        points = (np.where(rng.random(n) < p)[0] + 1) / n
        counts.append(len(points))
        distances.extend(np.diff(points))

    return np.array(counts), np.array(distances)


def random_positions(lam, N):
    counts, distances = [], []

    for _ in range(N):
        points = np.sort(rng.random(rng.poisson(lam)))
        counts.append(len(points))
        distances.extend(np.diff(points))

    return np.array(counts), np.array(distances)


def waiting_times(lam, N):
    counts, distances, first_waits = [], [], []

    for _ in range(N):
        w1 = rng.exponential(1 / lam)
        first_waits.append(w1)

        points = []
        t = w1

        while t <= 1:
            points.append(t)
            t += rng.exponential(1 / lam)

        counts.append(len(points))
        distances.extend(np.diff(points))

    return (
        np.array(counts),
        np.array(distances),
        np.array(first_waits),
    )


# ---------- Построение графиков ----------

def plot_counts(ax, datasets, lam, title):
    max_k = max(max(x) for x in datasets.values())
    k = np.arange(max_k + 1)

    for name, values in datasets.items():
        freq = np.bincount(values, minlength=len(k))[:len(k)] / len(values)
        ax.plot(k, freq, "o-", markersize=3, label=name)

    poisson = np.array([
        np.exp(-lam) * lam**i / factorial(i) for i in k
    ])

    ax.plot(k, poisson, "k--", linewidth=2, label="Пуассон")
    ax.set(title=title, xlabel="Число событий", ylabel="Вероятность")
    ax.grid(alpha=0.3)
    ax.legend()


def plot_distances(ax, datasets, lam, title):
    bins = np.linspace(0, 1, 31)

    for name, values in datasets.items():
        ax.hist(
            values,
            bins=bins,
            density=True,
            histtype="step",
            linewidth=1.5,
            label=name,
        )

    x = np.linspace(0, 1, 300)
    ax.plot(x, lam * np.exp(-lam * x), "k--",
            linewidth=2, label=r"$\lambda e^{-\lambda t}$")

    ax.set(title=title, xlabel="Расстояние", ylabel="Плотность")
    ax.grid(alpha=0.3)
    ax.legend()


def show_comparison(counts, distances, lam, title):
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    plot_counts(ax[0], counts, lam, title + ": число событий")
    plot_distances(ax[1], distances, lam, title + ": расстояния")
    plt.tight_layout()


# ---------- Параметры ----------

lam = 5
N = 10_000
n_values = [10, 50, 200]


# Задачи 1–2 и эксперимент с увеличением n

bern = {n: bernoulli(lam, n, N) for n in n_values}
c2, d2 = random_positions(lam, N)

show_comparison(
    {**{f"Бернулли: n={n}, N={N}": bern[n][0] for n in n_values},
     "Число + положения": c2},
    {**{f"Бернулли: n={n}, N={N}": bern[n][1] for n in n_values},
     "Число + положения": d2},
    lam,
    f"Увеличение n при λ={lam}, N={N}",
)


# Задачи 3–4: итоговое сравнение трёх способов

c3, d3, W1 = waiting_times(lam, N)
c1, d1 = bern[200]

show_comparison(
    {
        "Бернулли, n=200": c1,
        "Число + положения": c2,
        "Времена ожидания": c3,
    },
    {
        "Бернулли, n=200": d1,
        "Число + положения": d2,
        "Времена ожидания": d3,
    },
    lam,
    f"Три алгоритма при λ={lam}, N={N}",
)


# Эксперимент: увеличение N при фиксированном n=10

fixed_n = 10
N_values = [100, 1_000, 10_000]
by_N = {current_N: bernoulli(lam, fixed_n, current_N)
        for current_N in N_values}

show_comparison(
    {f"n={fixed_n}, N={current_N}": by_N[current_N][0]
     for current_N in N_values},
    {f"n={fixed_n}, N={current_N}": by_N[current_N][1]
     for current_N in N_values},
    lam,
    f"Увеличение N при λ={lam}, n={fixed_n}",
)


# Дополнительное исследование первого времени ожидания W1.
# Значения W1 > 1 тоже сохранены.

right = max(1.5, W1.max())
x = np.linspace(0, right, 400)

plt.figure(figsize=(9, 5))
plt.hist(W1, bins=50, density=True, alpha=0.5,
         edgecolor="black", label=r"Первое ожидание $W_1$")
plt.plot(x, lam * np.exp(-lam * x), "r--",
         linewidth=2, label=r"$\lambda e^{-\lambda t}$")
plt.axvline(1, color="black", linestyle=":", label="Граница [0, 1]")
plt.title(f"Распределение W₁ при λ={lam}, N={N}")
plt.xlabel(r"$W_1$")
plt.ylabel("Плотность")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()

plt.show()


print("""
Выводы:
1. При увеличении n схема Бернулли приближается к процессу Пуассона.
2. Увеличение N делает графики устойчивее, но не устраняет ошибку грубой сетки.
3. W1 имеет показательное распределение и может быть больше 1.
4. Внутренние расстояния содержат только интервалы между точками внутри [0, 1],
   поэтому из них исключены граничные и цензурированные интервалы.
""")