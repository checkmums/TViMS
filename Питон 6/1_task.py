import pandas as pd
import numpy as np
import math


df = pd.read_csv("House_Price.csv")
target = "price"

# Заполняем пропуски в числовых столбцах медианой
numeric_columns = df.select_dtypes(include=np.number).columns.tolist()
numeric_columns.remove(target)

for column in numeric_columns:
    df[column] = df[column].fillna(df[column].median())


# ЗАДАНИЕ 1

# Удаляем сильно коррелированные признаки
correlation_matrix = df[numeric_columns].corr().abs()
removed = []

for i in range(len(numeric_columns)):
    for j in range(i + 1, len(numeric_columns)):
        column1 = numeric_columns[i]
        column2 = numeric_columns[j]

        if column1 in removed or column2 in removed:
            continue

        if correlation_matrix.loc[column1, column2] > 0.9:
            corr1 = abs(df[column1].corr(df[target]))
            corr2 = abs(df[column2].corr(df[target]))

            if corr1 >= corr2:
                removed.append(column2)
            else:
                removed.append(column1)

numeric_columns = [
    column for column in numeric_columns
    if column not in removed
]

df = df.drop(columns=removed)

print("Удалены из-за сильной корреляции:", removed)


# Проверяем логарифм и квадратный корень
for column in numeric_columns:
    original_corr = abs(df[column].corr(df[target]))

    log_values = np.log1p(df[column].clip(lower=0))
    log_corr = abs(log_values.corr(df[target]))

    sqrt_values = np.sqrt(df[column].clip(lower=0))
    sqrt_corr = abs(sqrt_values.corr(df[target]))

    if log_corr > original_corr and log_corr >= sqrt_corr:
        df[column] = log_values
        print(column, "— применён логарифм")

    elif sqrt_corr > original_corr:
        df[column] = sqrt_values
        print(column, "— применён квадратный корень")


# Преобразуем категориальные признаки
category_columns = df.select_dtypes(exclude=np.number).columns.tolist()

df = pd.get_dummies(
    df,
    columns=category_columns,
    drop_first=True,
    dtype=float
)

all_features = [
    column for column in df.columns
    if column != target
]

# Названия категориальных признаков после one-hot кодирования
dummy_columns = [
    column for column in all_features
    if column not in numeric_columns
]


# ЗАДАНИЕ 2

def linear_regression(features):
    x = df[features].to_numpy(dtype=float)
    y = df[target].to_numpy(dtype=float)

    # Добавляем столбец единиц для свободного коэффициента
    x = np.column_stack((np.ones(len(x)), x))

    # Формула метода наименьших квадратов
    inverse_matrix = np.linalg.pinv(x.T @ x)
    beta = inverse_matrix @ x.T @ y

    predictions = x @ beta
    errors = y - predictions

    n = len(y)
    number_of_parameters = len(beta)

    sigma2 = np.sum(errors ** 2) / (
        n - number_of_parameters
    )

    return {
        "names": ["const"] + features,
        "beta": beta,
        "errors": errors,
        "predictions": predictions,
        "sigma2": sigma2,
        "inverse": inverse_matrix
    }


model = linear_regression(all_features)

print("\nДисперсия ошибок:", round(model["sigma2"], 4))


# ЗАДАНИЕ 3

def p_value(model, feature):
    index = model["names"].index(feature)

    variance = (
        model["sigma2"]
        * model["inverse"][index, index]
    )

    standard_error = math.sqrt(variance)
    z = model["beta"][index] / standard_error

    # Двусторонний p-value
    p = math.erfc(abs(z) / math.sqrt(2))

    return p


print("\nЗначимость коэффициентов:")

for feature in all_features:
    print(
        feature,
        "p-value =",
        round(p_value(model, feature), 5)
    )


# ЗАДАНИЕ 4. BACKWARDS ELIMINATION

selected_numeric = numeric_columns.copy()
steps = []

while len(selected_numeric) > 0:
    selected_features = selected_numeric + dummy_columns
    model = linear_regression(selected_features)

    p_values = {
        feature: p_value(model, feature)
        for feature in selected_numeric
    }

    worst_feature = max(p_values, key=p_values.get)
    worst_p = p_values[worst_feature]

    if worst_p < 0.05:
        break

    steps.append((worst_feature, worst_p))
    selected_numeric.remove(worst_feature)


print("\nУдаление незначимых признаков:")

for number, (feature, p) in enumerate(steps, 1):
    print(
        number,
        "— удалён", feature,
        "p-value =", round(p, 5)
    )


final_features = selected_numeric + dummy_columns
final_model = linear_regression(final_features)

y = df[target].to_numpy()
predictions = final_model["predictions"]

r2 = 1 - (
    np.sum((y - predictions) ** 2)
    / np.sum((y - y.mean()) ** 2)
)

print("\nИтоговые признаки:", final_features)
print("R² итоговой модели:", round(r2, 4))
print(
    "Дисперсия ошибок:",
    round(final_model["sigma2"], 4)
)
print(len(numeric_columns))
print(len(selected_numeric))