import math

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from newton import NewtonInterpolator
from data_loader import parse_table

# ─────────────────────────────────────────────
# Параметры задачи
# ─────────────────────────────────────────────
ALPHA = 1.0   # φ(x) = α·x²
BETA = 4.0   # ψ(x) = β·x²
A = 0.0
B = 2.0


def phi(x):   return ALPHA * x**2
def psi(x):   return BETA  * x**2

# ─────────────────────────────────────────────
# Узлы и веса Гаусса-Лежандра на [-1, 1]
# ─────────────────────────────────────────────

def legendre(n, x):
    """Возвращает значение P_n(x) и его производную P'_n(x)"""
    p0, p1 = 1.0, x
    for i in range(1, n):
        p0, p1 = p1, ((2 * i + 1) * x * p1 - i * p0) / (i + 1)
    return p1, n * (x * p1 - p0) / (x * x - 1)

def gauss_nodes_weights(n):
    """Возвращает списки узлов и весов Гаусса-Лежандра степени n"""
    roots, weights = [0.0] * n, [0.0] * n
    
    # Итерируемся по первой половине корней
    for i in range((n + 1) // 2):
        # Начальное приближение
        x = math.cos(math.pi * (i + 0.75) / (n + 0.5))
        dp = 0
        
        # Метод Ньютона (обычно хватает 4-5 итераций)
        for _ in range(10):
            p, dp = legendre(n, x)
            x -= p / dp
            if abs(p / dp) < 1e-15: 
                break
                
        # Симметрично заполняем массивы с двух сторон
        roots[i], roots[-1 - i] = -x, x
        weights[i] = weights[-1 - i] = 2.0 / ((1.0 - x * x) * dp * dp)
        
    return roots, weights

# ─────────────────────────────────────────────
# 1D интегрирование: Гаусс
# ─────────────────────────────────────────────
def integrate_gauss_1d(func, lo, hi, n):
    t, w = gauss_nodes_weights(n)
    # замена переменной  x = (hi+lo)/2 + (hi-lo)/2 * t
    mid  = (hi + lo) / 2.0
    half = (hi - lo) / 2.0
    return half * np.dot(w, np.array([func(mid + half * ti) for ti in t]))


# ─────────────────────────────────────────────
# 1D интегрирование: Симпсон (составная)
# ─────────────────────────────────────────────
def integrate_simpson_1d(func, lo, hi, n):
    if n % 2 != 0:
        n += 1          # Симпсон требует чётного числа отрезков
    x = np.linspace(lo, hi, n + 1)
    y = np.array([func(xi) for xi in x])
    h = (hi - lo) / n
    # формула 1/3: h/3*(y0 + 4y1 + 2y2 + 4y3 + ... + yn)
    coeffs = np.ones(n + 1)
    coeffs[1:-1:2] = 4
    coeffs[2:-2:2] = 2
    return h / 3.0 * np.dot(coeffs, y)


def interpolate_2d(x_arr, y_arr, z_matrix, x_val, y_val, degree=2):
    """Последовательная интерполяция Ньютона по y затем по x.
    x_arr: массив узлов по x (длиной nx)
    y_arr: массив узлов по y (длиной ny)
    z_matrix: массив формы (nx, ny) — значения f(x_i, y_j)
    """
    x_arr = np.asarray(x_arr, dtype=float)
    y_arr = np.asarray(y_arr, dtype=float)
    z_matrix = np.asarray(z_matrix, dtype=float)

    # для каждого фиксированного x создаём интерполятор по y
    z_at_y = []
    for i in range(len(x_arr)):
        interp_y = NewtonInterpolator(y_arr, z_matrix[i])
        z_at_y.append(interp_y.interpolate(y_val, degree))

    # теперь интерполируем по x
    interp_x = NewtonInterpolator(x_arr, z_at_y)
    return float(interp_x.interpolate(x_val, degree))


# ─────────────────────────────────────────────
# Двукратный интеграл: «внешний-внутренний»
# ─────────────────────────────────────────────
def double_integral(outer_method, inner_method, n_outer, n_inner):
    """
    outer_method / inner_method: 'gauss' | 'simpson'
    n_outer / n_inner: число узлов (Гаусс) или отрезков (Симпсон)
    """
    def integrate_1d(method, func, lo, hi, n):
        if method == 'gauss':
            return integrate_gauss_1d(func, lo, hi, n)
        else:
            return integrate_simpson_1d(func, lo, hi, n)

    def inner(x):
        """Внутренний интеграл"""
        lo_y = phi(x)
        hi_y = psi(x)
        return integrate_1d(inner_method, lambda y: f(x, y), lo_y, hi_y, n_inner)

    return integrate_1d(outer_method, inner, A, B, n_outer)


def run_task2():
    """Запускает вычисление интегралов и построение графиков сходимости."""
    n_axis = np.arange(2, 41, 2)
    try:
        with open('data.txt', 'rb') as fbin:
            raw = fbin.read()
        parsed = parse_table(raw)
    except FileNotFoundError:
        parsed = None

    if parsed is None:
        print("data.txt не найден или не содержит таблицу — положите корректный data.txt и запустите снова.")
        return

    x_coords, y_coords, matrix = parsed
    x_arr = np.array(x_coords)
    y_arr = np.array(y_coords)
    # matrix: строки соответствуют y, столбцы — x, поэтому транспонируем
    z_matrix = np.array(matrix).T

    # Перезапишем глобальную функцию f, чтобы double_integral использовал таблицу
    global f
    def f(x, y):
        return interpolate_2d(x_arr, y_arr, z_matrix, x, y, degree=4)

    def convergence(outer_method, inner_method, n_axis):
        """Возвращает массив значений интеграла при увеличении n на общей оси n_axis."""
        values = []
        for n in n_axis:
            values.append(double_integral(outer_method, inner_method, n, n))
        return np.array(values)

    combos = [
        ("simpson", "gauss", "Внешний Симпсон, Внутренний Гаусс"),
        ("gauss", "simpson", "Внешний Гаусс,   Внутренний Симпсон"),
        ("gauss", "gauss", "Внешний Гаусс,   Внутренний Гаусс"),
        ("simpson", "simpson", "Внешний Симпсон, Внутренний Симпсон"),
    ]

    results = {}
    for outer, inner, label in combos:
        errors = convergence(outer, inner, n_axis)
        results[(outer, inner)] = (n_axis, errors, label)

    print()
    print(f"{'Метод':<45}  {'Значение':>14}")
    print("-" * 60)
    for outer, inner, label in combos:
        val = double_integral(outer, inner, n_axis[-1], n_axis[-1])
        print(f"{label:<45}  {val:>14.10f}")

    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
    markers = ["o", "s", "^", "D"]

    fig = plt.figure(figsize=(14, 10))
    fig.suptitle(
        f"Сходимость двукратного интеграла",
        fontsize=13,
    )

    gs = GridSpec(2, 2, figure=fig, hspace=0.4, wspace=0.35)
    axes = [fig.add_subplot(gs[i // 2, i % 2]) for i in range(4)]

    for ax, (outer, inner, label), color, marker in zip(axes, combos, colors, markers):
        n_arr, val_arr, _ = results[(outer, inner)]
        ax.plot(
            n_arr,
            val_arr,
            color=color,
            marker=marker,
            linewidth=1.8,
            markersize=5,
            label="Числ. значение",
        )
        ax.set_title(label, fontsize=10)
        ax.set_xlabel("Число узлов / отрезков", fontsize=9)
        ax.set_ylabel("Значение интеграла", fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(fontsize=8)

    plt.savefig("task2_convergence_plots.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("\nГрафики сохранены: task2_convergence_plots.png")

if __name__ == "__main__":
    run_task2()
