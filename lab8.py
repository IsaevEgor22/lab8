from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import (
    Bounds,
    LinearConstraint,
    differential_evolution,
    least_squares,
    linear_sum_assignment,
    linprog,
    milp,
    minimize,
)


def make_sample_dataframe(seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    regions = ["North", "South", "West", "East"]
    dates = pd.date_range("2025-01-01", periods=60, freq="D")

    rows = []
    for region in regions:
        base_users = {"North": 1200, "South": 950, "West": 1400, "East": 1050}[region]
        base_conv = {"North": 0.042, "South": 0.035, "West": 0.048, "East": 0.038}[region]
        for i, dt in enumerate(dates):
            trend = 1.0 + 0.003 * i
            users = max(100, int(rng.normal(base_users * trend, 120)))
            conversion = float(np.clip(rng.normal(base_conv, 0.006), 0.01, 0.12))
            arpu = float(rng.normal(320, 35))
            revenue = round(users * conversion * arpu, 2)
            rows.append(
                {
                    "region": region,
                    "date": dt,
                    "users": users,
                    "revenue": revenue,
                    "conversion": round(conversion, 4),
                }
            )
    return pd.DataFrame(rows)


def task_1_seaborn(df: pd.DataFrame) -> None:
    print("\n=== Задача 1: Seaborn (связи и корреляции) ===")
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
    except ImportError:
        print("Пропущено: установите seaborn и matplotlib для построения графиков.")
        return

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    pair_grid = sns.pairplot(df, vars=numeric_cols, hue="region", corner=True)
    pair_grid.savefig("task1_pairplot.png", dpi=150, bbox_inches="tight")
    plt.close("all")

    corr_spearman = df[numeric_cols].corr(method="spearman")
    plt.figure(figsize=(8, 6))
    sns.heatmap(corr_spearman, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1)
    plt.title("Корреляции Спирмена (числовые признаки)")
    plt.tight_layout()
    plt.savefig("task1_heatmap_spearman.png", dpi=150)
    plt.close("all")

    joint_grid = sns.jointplot(data=df, x="users", y="revenue", kind="reg", height=7)
    joint_grid.savefig("task1_jointplot_reg.png", dpi=150, bbox_inches="tight")
    plt.close("all")

    print("Сохранены: task1_pairplot.png, task1_heatmap_spearman.png, task1_jointplot_reg.png")


def task_2_bokeh(df: pd.DataFrame) -> None:
    print("\n=== Задача 2 (Bokeh): интерактивность ===")
    try:
        from bokeh.io import output_file, save
        from bokeh.layouts import row
        from bokeh.models import ColumnDataSource, HoverTool
        from bokeh.plotting import figure
    except ImportError:
        print("Пропущено: установите bokeh для генерации HTML-графика.")
        return

    source = ColumnDataSource(df)

    p1 = figure(
        title="Users vs Revenue (linked brushing)",
        x_axis_label="users",
        y_axis_label="revenue",
        tools="pan,wheel_zoom,box_select,lasso_select,reset",
        width=550,
        height=400,
    )
    p1.scatter("users", "revenue", source=source, size=7, alpha=0.75)
    p1.add_tools(
        HoverTool(
            tooltips=[
                ("Region", "@region"),
                ("Date", "@date{%F}"),
                ("Users", "@users"),
                ("Revenue", "@revenue{0.00}"),
            ],
            formatters={"@date": "datetime"},
        )
    )

    p2 = figure(
        title="Date vs Conversion (linked brushing)",
        x_axis_label="date",
        y_axis_label="conversion",
        x_axis_type="datetime",
        tools="pan,wheel_zoom,box_select,lasso_select,reset",
        width=550,
        height=400,
    )
    p2.scatter("date", "conversion", source=source, size=7, alpha=0.75, color="firebrick")
    p2.add_tools(
        HoverTool(
            tooltips=[
                ("Region", "@region"),
                ("Date", "@date{%F}"),
                ("Conversion", "@conversion{0.0000}"),
            ],
            formatters={"@date": "datetime"},
        )
    )

    output_file("task2_bokeh_linked.html", title="Bokeh Linked Charts")
    save(row(p1, p2))
    print("Сохранено: task2_bokeh_linked.html")


def task_2_knapsack_milp() -> None:
    print("\n=== Задача 2 (MILP): Рюкзак ===")
    weights = np.array([20, 30, 40, 25, 15, 35, 10, 45, 50, 20], dtype=float)
    values = np.array([40, 60, 70, 50, 30, 65, 20, 80, 90, 35], dtype=float)
    capacity = 100.0
    n = len(weights)

    c = -values
    integrality = np.ones(n)
    bounds = Bounds(0, 1)
    constraints = LinearConstraint(weights, -np.inf, capacity)

    res = milp(c=c, integrality=integrality, bounds=bounds, constraints=constraints)
    chosen = np.where(res.x > 0.5)[0]
    print("Статус:", res.message)
    print("Выбранные предметы (0-based):", chosen.tolist(), "| (1-based):", (chosen + 1).tolist())
    print("Суммарный вес:", weights[chosen].sum(), "кг")
    print("Суммарная ценность:", values[chosen].sum())


def task_3_markowitz_slsqp() -> None:
    print("\n=== Задача 3: Портфель Марковица (SLSQP) ===")
    mu = np.array([0.10, 0.12, 0.15])
    sigma = np.array(
        [
            [0.04, 0.01, 0.00],
            [0.01, 0.09, 0.02],
            [0.00, 0.02, 0.16],
        ]
    )
    target_return = 0.12

    def portfolio_variance(w: np.ndarray) -> float:
        return float(w @ sigma @ w)

    constraints = (
        {"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
        {"type": "ineq", "fun": lambda w: float(w @ mu - target_return)},
    )
    bounds = [(0.0, 1.0)] * 3
    w0 = np.ones(3) / 3.0

    res = minimize(portfolio_variance, w0, method="SLSQP", bounds=bounds, constraints=constraints)
    print("Успех:", res.success, "|", res.message)
    print("Веса w:", np.round(res.x, 4))
    print("Дисперсия w^T Sigma w:", round(float(res.fun), 6))
    print("Ожидаемая доходность mu^T w:", round(float(res.x @ mu), 4))


def task_4_rastrigin() -> None:
    print("\n=== Задача 4: Функция Растригина (5D) ===")

    def rastrigin(x: np.ndarray) -> float:
        x = np.asarray(x, dtype=float)
        return float(np.sum(x**2 - 10.0 * np.cos(2.0 * np.pi * x) + 10.0))

    bounds = [(-5.12, 5.12)] * 5

    res_global = differential_evolution(rastrigin, bounds, seed=42, tol=1e-7)
    rng = np.random.default_rng(42)
    x0 = rng.uniform(-5.12, 5.12, size=5)
    res_local = minimize(rastrigin, x0, method="L-BFGS-B", bounds=bounds)

    print("Global (differential_evolution): f =", round(float(res_global.fun), 6))
    print("  x =", np.round(res_global.x, 4))
    print("Local (L-BFGS-B):              f =", round(float(res_local.fun), 6))
    print("  x =", np.round(res_local.x, 4))


def task_5_assignment() -> None:
    print("\n=== Задача 5: Назначения (linear_sum_assignment) ===")
    students = ["A", "B", "C", "D", "E"]
    styles = ["Баттерфляй", "Брасс", "Кроль", "На спине"]
    times = np.array(
        [
            [43.5, 45.5, 43.4, 46.5, 46.3],
            [47.1, 42.1, 39.1, 44.1, 47.8],
            [48.4, 49.6, 42.1, 44.5, 50.4],
            [38.2, 36.8, 43.2, 41.2, 37.2],
        ]
    )

    row_ind, col_ind = linear_sum_assignment(times)
    total_time = 0.0
    for r, c_idx in zip(row_ind, col_ind):
        t_val = float(times[r, c_idx])
        total_time += t_val
        print(f"  {styles[r]} -> Студент {students[c_idx]} ({t_val:.1f} с)")
    print("Минимальное суммарное время:", round(total_time, 2), "с")


def task_6_curve_fitting() -> None:
    print("\n=== Задача 6: Подбор параметров (least_squares) ===")
    rng = np.random.default_rng(42)
    t = np.linspace(0.0, 5.0, 100)
    a_true, b_true, c_true = 1.5, 2.0, -0.3
    noise = rng.normal(0.0, 0.2, size=t.shape)
    y = a_true + b_true * np.exp(c_true * t) + noise

    def residuals(params: np.ndarray) -> np.ndarray:
        a, b, c_param = params
        return a + b * np.exp(c_param * t) - y

    res = least_squares(residuals, x0=np.array([1.0, 1.0, -0.1]))
    a_fit, b_fit, c_fit = res.x
    print(f"Истинные:   a={a_true:.3f}, b={b_true:.3f}, c={c_true:.3f}")
    print(f"Оценённые:  a={a_fit:.3f}, b={b_fit:.3f}, c={c_fit:.3f}")


def task_7_transport_linprog() -> None:
    print("\n=== Задача 7: Транспортная задача (linprog) ===")
    supply = np.array([100.0, 150.0, 100.0])
    demand = np.array([80.0, 90.0, 100.0, 80.0])
    cost = np.array(
        [
            [4.0, 8.0, 6.0, 5.0],
            [3.0, 7.0, 5.0, 6.0],
            [5.0, 9.0, 4.0, 7.0],
        ]
    )
    m, n = cost.shape

    A_ub = np.zeros((m, m * n))
    for i in range(m):
        A_ub[i, i * n : (i + 1) * n] = 1.0

    A_eq = np.zeros((n, m * n))
    for j in range(n):
        A_eq[j, j::n] = 1.0

    res = linprog(
        c=cost.ravel(),
        A_ub=A_ub,
        b_ub=supply,
        A_eq=A_eq,
        b_eq=demand,
        bounds=(0.0, None),
        method="highs",
    )
    plan = res.x.reshape(m, n)
    print("Успех:", res.success, "| Минимальная стоимость:", round(float(res.fun), 2))
    print("План перевозок (строки — A, B, C; столбцы — 1, 2, 3, 4):")
    print(pd.DataFrame(np.round(plan, 2), index=["A", "B", "C"], columns=["1", "2", "3", "4"]))


def main() -> None:
    df = make_sample_dataframe()
    task_1_seaborn(df)
    task_2_bokeh(df)
    task_2_knapsack_milp()
    task_3_markowitz_slsqp()
    task_4_rastrigin()
    task_5_assignment()
    task_6_curve_fitting()
    task_7_transport_linprog()


if __name__ == "__main__":
    main()