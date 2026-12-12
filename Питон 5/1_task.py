import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(42)

size = 100000  
p = 0.55     
lam = 1  
n = 10000 
N = 2000  

# ---------- Генераторы ----------
def uniform(size):
    u = rng.random(size)
    while np.any(u == 0):
        mask = u == 0
        u[mask] = rng.random(np.sum(mask))
    return u

def signs(size, p=0.5):
    # Интервалы [0,p) и [p,1) имеют вероятности p и 1-p.
    return np.where(rng.random(size) < p, 1, -1)

def exponential(size, lam=1):
    # F(x) = ∫₀ˣ λe^(-λt)dt = 1-e^(-λx).
    # u=1-e^(-λx) => x=-ln(1-u)/λ.
    return -np.log1p(-uniform(size)) / lam

def normal(size):
    # Преобразование Бокса–Мюллера.
    return np.sqrt(-2 * np.log(uniform(size))) * np.cos(
        2 * np.pi * rng.random(size)
    )

def pareto(size):
    # F(x) = ∫₁ˣ 3/(2t^(5/2))dt = 1-x^(-3/2).
    # u=1-x^(-3/2) => x=(1-u)^(-2/3).
    return (1 - uniform(size)) ** (-2 / 3)

def cauchy(size):
    # F(x) = ∫₋∞ˣ dt/(π(1+t²)) = 1/2+arctan(x)/π.
    # u=1/2+arctan(x)/π => x=tan(π(u-1/2)).
    return np.tan(np.pi * (uniform(size) - 0.5))

def f(x):
    return (1 + x + np.sin(3 * np.pi * x) ** 2) / 2

def rejection(size, statistics=False):
    shape = (size,) if isinstance(size, int) else size
    count = int(np.prod(shape))
    result = np.empty(count)
    filled = accepted = tried = 0

    while filled < count:
        batch = max(256, int(1.6 * (count - filled)))
        x = rng.random(batch)
        y = 1.5 * rng.random(batch)
        good = x[y <= f(x)]

        accepted += len(good)
        tried += batch
        take = min(len(good), count - filled)
        result[filled:filled + take] = good[:take]
        filled += take

    result = result.reshape(shape)
    return (result, accepted / tried) if statistics else result

def hist(ax, sample, bins):
    counts, _ = np.histogram(sample, bins=bins)
    ax.bar(
        bins[:-1], counts / (sample.size * np.diff(bins)),
        width=np.diff(bins), align="edge", alpha=0.6
    )

def phi(x):
    return np.exp(-x ** 2 / 2) / np.sqrt(2 * np.pi)

# ---------- Задача 1 ----------

fig, axes = plt.subplots(2, 3, figsize=(14, 7))
sample = signs(size, p)

axes[0, 0].bar(
    [-1.15, 0.85],
    [np.mean(sample == -1), np.mean(sample == 1)],
    width=0.3, label="Частоты"
)
axes[0, 0].bar(
    [-0.85, 1.15], [1 - p, p],
    width=0.3, label="Вероятности"
)
axes[0, 0].set(title=f"±1, p={p}", xticks=[-1, 1])
axes[0, 0].legend()

cases = [
    ("Показательное", exponential(size, lam),
     np.linspace(0, 8 / lam, 60), lambda x: lam * np.exp(-lam * x)),
    ("Нормальное", normal(size), np.linspace(-5, 5, 60), phi),
    ("Парето", pareto(size), np.linspace(1, 10, 60),
     lambda x: 1.5 / x ** 2.5),
    ("Коши", cauchy(size), np.linspace(-10, 10, 60),
     lambda x: 1 / (np.pi * (1 + x ** 2)))
]

for ax, (name, sample, bins, pdf) in zip(axes.flat[1:], cases):
    hist(ax, sample, bins)
    x = np.linspace(bins[0], bins[-1], 1000)
    ax.plot(x, pdf(x), "r", label="Плотность")
    ax.set_title(name)
    ax.legend()

axes[1, 2].axis("off")
fig.suptitle("Задача 1. Генераторы распределений")
fig.tight_layout()

# ---------- Задача 2 ----------

sample, fraction = rejection(size, statistics=True)
print(f"Задача 2: доля принятия = {fraction:.4f}, теория = {2/3:.4f}")
x = rng.random(500)
y = 1.5 * rng.random(500)
keep = y <= f(x)
grid = np.linspace(0, 1, 1000)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].scatter(x[keep], y[keep], s=8, label="Приняты")
axes[0].scatter(x[~keep], y[~keep], s=8, label="Отброшены")
axes[0].plot(grid, f(grid), "k")
axes[0].set(title="Метод отбора", xlim=(0, 1), ylim=(0, 1.5))
axes[0].legend()

hist(axes[1], sample, np.linspace(0, 1, 60))
axes[1].plot(grid, f(grid), "r")
axes[1].set_title("Выборка и плотность")
fig.suptitle("Задача 2. Метод отбора")
fig.tight_layout()

# ---------- Задача 3 ----------

mu_f = 13 / 24
var_f = 47 / 576 - 1 / (72 * np.pi ** 2)

cases = [
    ("±1, p=0.5", lambda s: signs(s, 0.5), 0, 1),
    ("±1, p=0.55", lambda s: signs(s, 0.55), 0.1, 0.99),
    ("Показательное", exponential, 1, 1),
    ("Нормальное", normal, 0, 1),
    ("Плотность f", rejection, mu_f, var_f)
]

fig1, axes1 = plt.subplots(2, 3, figsize=(15, 7))
fig2, axes2 = plt.subplots(2, 3, figsize=(15, 7))
k = np.arange(n + 1)
length = max(n, 10000)
references = {}
panel = 0
print("\nЗадача 3. Сравнение средних и стандартных отклонений")
for name, generator, mu, variance in cases:
    S = np.column_stack((
        np.zeros(N),
        np.cumsum(generator((N, length)), axis=1)
    ))

    if name in ("Показательное", "Нормальное"):
        references[name] = S[:12, :n + 1].copy()

    variants = [(name, mu)]
    if name == "Показательное":
        variants.append(("Показательное минус 1", 0))

    for title, mean in variants:
        if title == "Показательное минус 1":
            S -= np.arange(length + 1)

        ax = axes1.flat[panel]
        ax.plot(k, S[:12, :n + 1].T, alpha=0.5, lw=0.7)
        ax.plot(
            k, S[:, :n + 1].mean(axis=0),
            "k", label="Среднее по N"
        )
        ax.plot(k, k * mean, "r--", label="Теория kμ")
        ax.set_title(title)
        ax.legend(fontsize=8)

        ax = axes2.flat[panel]
        ax.plot(
            k, S[:, :n + 1].std(axis=0, ddof=1),
            label="Выборочное"
        )
        ax.plot(
            k, np.sqrt(k * variance),
            "r--", label="Теория σ√k"
        )
        ax.set_title(title)
        ax.legend(fontsize=8)

        print(f"\n{title}")
        for t in (100, 10000):
            print(
                f"n={t}: "
                f"среднее = {S[:, t].mean():.4f} "
                f"(теория {t * mean:.4f}); "
                f"стандартное отклонение = {S[:, t].std(ddof=1):.4f} "
                f"(теория {np.sqrt(t * variance):.4f})"
            )

        panel += 1

fig1.suptitle("Задача 3. Траектории и средние")
fig2.suptitle("Задача 3. Стандартные отклонения")
fig1.tight_layout()
fig2.tight_layout()


# ---------- Задача 4 ----------

fig, axes = plt.subplots(
    2, 3, figsize=(15, 7), sharex=True, sharey=True
)
bins = np.linspace(-4, 4, 50)
grid = np.linspace(-4, 4, 1000)

experiments = [
    (1, N, rejection, mu_f, var_f),
    (2, N, rejection, mu_f, var_f),
    (10, N, rejection, mu_f, var_f),
    (100, N, rejection, mu_f, var_f),
    (10, 10 * N, rejection, mu_f, var_f),
    (1, N, normal, 0, 1)
]

for ax, (steps, count, generator, mu, variance) in zip(
    axes.flat, experiments
):
    sums = generator((count, steps)).sum(axis=1)
    eta = (sums - steps * mu) / np.sqrt(steps * variance)

    hist(ax, eta, bins)
    ax.plot(grid, phi(grid), "r")
    label = "Нормальные шаги" if generator is normal else "Шаги f"
    ax.set(title=f"{label}: n={steps}, N={count}", xlim=(-4, 4))

fig.suptitle("Задача 4. Центральная предельная теорема")
fig.tight_layout()

# ---------- Задача 5 ----------

fig, axes = plt.subplots(2, 2, figsize=(12, 7))
walks = list(references.items())

for name, generator in [("Парето", pareto), ("Коши", cauchy)]:
    S = np.column_stack((
        np.zeros(12),
        np.cumsum(generator((12, n)), axis=1)
    ))
    walks.append((name, S))

for ax, (name, S) in zip(axes.flat, walks):
    ax.plot(k, S.T, lw=0.8)
    ax.set(title=name, xlabel="Число шагов", ylabel="Положение")
    if name == "Парето":
        ax.plot(k, 3 * k, "k--", label="E[Sₖ]=3k")
        ax.legend()

fig.suptitle("Задача 5. Одинаковое n, вертикальные масштабы различаются")
fig.tight_layout()


plt.show()