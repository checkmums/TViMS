import numpy as np

def mad(values):
    sample_median = np.median(values)
    return np.median(np.abs(values - sample_median))

def percentile_interval(bootstrap_values, confidence=0.95):
    sorted_values = np.sort(bootstrap_values)
    b = len(sorted_values)
    alpha = 1 - confidence

    left_index = int(np.ceil(alpha / 2 * b)) - 1
    right_index = int(np.ceil((1 - alpha / 2) * b)) - 1

    return sorted_values[left_index], sorted_values[right_index]

rng = np.random.default_rng(42)

n = 10_000
x = rng.exponential(scale=1.0, size=n)

b = 5_000
bootstrap_mad = np.empty(b)
bootstrap_variance = np.empty(b)

for i in range(b):
    bootstrap_sample = rng.choice(x, size=n, replace=True)
    bootstrap_mad[i] = mad(bootstrap_sample)
    bootstrap_variance[i] = np.var(bootstrap_sample)

sample_mad = mad(x)
sample_variance = np.var(x)

mad_left, mad_right = percentile_interval(bootstrap_mad)
var_left, var_right = percentile_interval(bootstrap_variance)

mad_width = mad_right - mad_left
var_width = var_right - var_left

mad_relative_width = mad_width / sample_mad
var_relative_width = var_width / sample_variance

print(f"MAD исходной выборки: {sample_mad:.4f}")
print(f"95% ДИ для MAD: [{mad_left:.4f}; {mad_right:.4f}]")
print(f"Относительная ширина ДИ для MAD: {mad_relative_width:.2%}")
print()
print(f"Дисперсия исходной выборки: {sample_variance:.4f}")
print(f"95% ДИ для дисперсии: [{var_left:.4f}; {var_right:.4f}]")
print(f"Относительная ширина ДИ для дисперсии: {var_relative_width:.2%}")
print()

if mad_relative_width < var_relative_width:
    print("Вывод: в относительном смысле оценка MAD устойчивее оценки дисперсии.")
elif mad_relative_width > var_relative_width:
    print("Вывод: в относительном смысле оценка дисперсии устойчивее оценки MAD.")
else:
    print("Вывод: относительная точность двух оценок получилась одинаковой.")
