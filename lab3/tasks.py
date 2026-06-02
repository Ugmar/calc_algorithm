import numpy as np
import matplotlib.pyplot as plt

from solution import MNK, MNK2D, Gauss, MNK_Basis

def f_task1(x):
    return 2.542 * (x - 5) ** 2


def task1():
    print("Выполнение задачи 1")
    try:
        N = int(input("Введите количество точек: "))
    except ValueError:
        raise ValueError("Некорректное значение для количества точек")
    
    if N <= 0:
        raise ValueError("Количество точек должно быть положительным")
    
    x = np.array([0.0, 2.5, 5.0, 7.5, 10])
    y = np.array([1, -0.048, -0.178, 0.266, -0.246])
    default_weights = np.array([100, 7, 5, 1000, 100])

    # x = np.array([0.0, 0.524, 1.047, 1.571, 2.094, 2.618, 3.142])
    # y = np.array([-0.648, -0.576, -0.074, 1.29, 3.946, 8.324, 14.855])
    # default_weights = np.array([1.3, 1.051, 8.261, 51.754, 10.285, 1.378, 2.233])

    # x = np.linspace(0, 10, N)
    # Генерируем y с небольшим шумом
    # y = f_task1(x) + np.random.normal(0, 0.2, N)
    # y = [3, 7, 5, 6, 9]
    # default_weights = np.ones(N)
    
    N = len(x)

    print("\nТаблица точек:")
    print("\n".join(
        f"{i:>3} {x[i]:>12.4f} {y[i]:>12.4f} {default_weights[i]:>12.4f}"
        for i in range(N)
    ))

    # Начальные веса

    weights = default_weights.copy()
    has_custom_weights = False

    # Ввод пользовательский весов
    if input("Хотите ввести свои веса? (y/n): ") == 'y':
        has_custom_weights = True
        try:
            for i in range(N):
                weights[i] = float(input(f"Введите вес для точки {i}: "))
        except ValueError:
            raise ValueError("Некорректное значение для веса точки")
    
    try:
        n = int(input("Введите степень полинома: "))
    except ValueError:
        raise ValueError("Некорректное значение для степени полинома")
    if n < 0:
        raise ValueError("Степень полинома должна быть неотрицательной")

    # Нахождение коефицентов функции
    coeffs = MNK(x, y, weights, n).solve()

    print("Полученные коэффициенты:")
    print(coeffs)

    # Вычисление значения S
    y_approx = sum(coeffs[i] * x ** i for i in range(len(coeffs)))
    S = np.sum(weights * (y - y_approx) ** 2)
    print(f"S = SUM(W * (y - f(x))^2) = {S:.6f}")

    # Отрисовка полученных значений
    x_plot = np.linspace(np.min(x), np.max(x), 500)

    plt.scatter(x, y, color='black', label='Точки аппроксимации')

    if has_custom_weights:
        default_coeffs = MNK(x, y, default_weights, n).solve()
        y_default = sum(default_coeffs[i] * x_plot ** i for i in range(len(default_coeffs)))
        y_weighted = sum(coeffs[i] * x_plot ** i for i in range(len(coeffs)))

        plt.plot(x_plot, y_default, label='Аппроксимация при весах = 1')
        plt.plot(x_plot, y_weighted, "-.", label='Аппроксимация с пользовательскими весами')
    else:
        y_plot = sum(coeffs[i] * x_plot ** i for i in range(len(coeffs)))
        plt.plot(x_plot, y_plot, label='Аппроксимация')

    plt.xlabel('x')
    plt.ylabel('y')
    plt.title('Результат аппроксимации')
    plt.legend()
    plt.grid(True)
    plt.show()


def f_task2(x, y):
    return 1.5 + 2.0 * x - 1.2 * y + 0.4 * x ** 2 + 0.8 * x * y - 0.6 * y ** 2


def calc_func(x, y, coeffs, degree):
    index = 0
    result = np.zeros_like(x, dtype=float)

    for total_degree in range(degree + 1):
        for x_degree in range(total_degree + 1):
            y_degree = total_degree - x_degree
            result += coeffs[index] * (x ** x_degree) * (y ** y_degree)
            index += 1

    return result


def task2():
    print("Выполнение задачи 2")
    try:
        N = int(input("Введите количество точек: "))
    except ValueError:
        raise ValueError("Некорректное значение для количества точек")

    if N <= 0:
        raise ValueError("Количество точек должно быть положительным")

    # x = np.array([
    # -2, -2, -2, -2, -1, -1, -1, -1, 
    #  0,  0,  0,  0,  1,  1,  1,  1, 
    #  2,  2,  2,  2])
    
    # y = np.array([
    # -1,  0,  1,  2, -1,  0,  1,  2, 
    # -1,  0,  1,  2, -1,  0,  1,  2, 
    # -1,  0,  1,  2])

    # z = np.array([
    # -10.0, -12.0, -12.0, -10.0, -3.0, -4.0, -3.0, 0.0, 
    # -0.0, 0.0, 2.0, 6.0, -1.0, 0.0, 3.0, 8.0, 
    # -6.0, -4.0, 0.0, 6.0
    # ])

    # default_weights = np.array([
    # 2, 8, 7, 6, 0, 3, 6, 1, 
    # 6, 9, 3, 6, 3, 1, 1, 0, 
    # 0, 4, 5, 3
    # ])
    
    x = np.array([
    -2, -2, -2, -2, -1, -1, -1, -1,
     0,  0,  0,  0,  1,  1,  1,  1,
     2,  2,  2,  2
    ])

    y = np.array([
    -1,  0,  1,  2, -1,  0,  1,  2,
    -1,  0,  1,  2, -1,  0,  1,  2,
    -1,  0,  1,  2
    ])

    default_weights = np.array([
    6, 7, 2, 7, 7, 4, 6, 9,
    5, 4, 6, 8, 4, 6, 5, 9,
    6, 8, 6, 1
    ])

    z = np.array([
    8.13,  7.50,  5.78,  1.11,  2.13,  1.50, -0.22, -4.89,
    0.13, -0.50, -2.22, -6.89,  2.13,  1.50, -0.22, -4.89,
    8.13,  7.50,  5.78,  1.11
    ])

    # x = np.random.uniform(-5, 5, N)
    # y = np.random.uniform(-5, 5, N)
    # z = f_task2(x, y) + np.random.normal(0, 1.0, N)
    # default_weights = np.ones(N)
    N = len(x)

    weights = default_weights.copy()
    has_custom_weights = False

    if input("Хотите ввести свои веса? (y/n): ") == 'y':
        has_custom_weights = True
        try:
            for i in range(N):
                weights[i] = float(input(f"Введите вес для точки {i}: "))
        except ValueError:
            raise ValueError("Некорректное значение для веса точки")

    try:
        degree = int(input("Введите степень полинома: "))
    except ValueError:
        raise ValueError("Некорректное значение для степени полинома")

    if degree < 0:
        raise ValueError("Степень полинома должна быть неотрицательной")


    print("\nТаблица точек:")
    for i in range(N):
        print(f"{i:>3} {x[i]:>12.4f} {y[i]:>12.4f} {z[i]:>12.4f} {default_weights[i]:>12.4f}")

    coeffs = MNK2D(x, y, z, weights, degree).solve()

    print(f"\nКоэффициенты полинома {degree}-й степени с текущими весами:")
    print(coeffs)

    # Вычисление значения S
    z_approx = calc_func(x, y, coeffs, degree)
    S = np.sum(weights * (z - z_approx) ** 2)
    print(f"S = SUM(W * (z - f(x, y))^2) = {S:.6f}")


    print("\nАппроксимация u = x^2, v = exp(y):")
    u = x ** 2
    v = np.exp(y)
    # Используем MNK2D для переменных u, v
    coeffs_uv = MNK2D(u, v, z, weights, 1).solve()

    print(f"Коэффициенты (z ≈ a*u + b*v + c): {coeffs_uv}")
    def calc_func_uv(u, v, coeffs):
        return coeffs[0] + coeffs[1] * v + coeffs[2] * u
    
    z_approx_uv = calc_func_uv(u, v, coeffs_uv)
    S_uv = np.sum(weights * (z - z_approx_uv) ** 2)
    print(f"S (u, v) = SUM(W * (z - f(u, v))^2) = {S_uv:.6f}")

    default_coeffs = None
    if has_custom_weights:
        default_coeffs = MNK2D(x, y, z, default_weights, degree).solve()
        print(f"\nКоэффициенты полинома {degree}-й степени при весах = 1:")
        print(default_coeffs)

    x_grid = np.linspace(np.min(x), np.max(x), 40)
    y_grid = np.linspace(np.min(y), np.max(y), 40)
    X_grid, Y_grid = np.meshgrid(x_grid, y_grid)

    Z_grid = calc_func(X_grid, Y_grid, coeffs, degree)

    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')

    ax.scatter(x, y, z, color='black', s=35, label='Исходные точки')
    if has_custom_weights:
        Z_grid_default = calc_func(X_grid, Y_grid, default_coeffs, degree)
        ax.plot_surface(X_grid, Y_grid, Z_grid_default, alpha=0.45, color='tab:blue')
        ax.plot_surface(X_grid, Y_grid, Z_grid, alpha=0.45, color='tab:orange')
    else:
        ax.plot_surface(X_grid, Y_grid, Z_grid, alpha=0.45, color='tab:blue')

    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_zlabel('z')
    ax.set_title(f'Двумерная аппроксимация полиномом {degree}-й степени')

    legend_handles = [plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='black', markersize=8, label='Исходные точки')]
    if has_custom_weights:
        legend_handles.append(plt.Rectangle((0, 0), 1, 1, color='tab:blue', alpha=0.45, label='Полином при весах = 1'))
        legend_handles.append(plt.Rectangle((0, 0), 1, 1, color='tab:orange', alpha=0.45, label='Полином с пользовательскими весами'))
    else:
        legend_handles.append(plt.Rectangle((0, 0), 1, 1, color='tab:blue', alpha=0.45, label='Полином'))
    ax.legend(handles=legend_handles)
    plt.show()


def task3():
    print("\nВыполнение задачи 3 (Выбор наилучшей нелинейной модели)")
    x = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
    y = np.array([10.5, 1.6, 0.55, 0.26, 0.15, 0.08])
    N = len(x)
    weight = np.ones_like(x)


    # Защита от некорректных данных для логарифмирования и деления
    if np.any(y <= 0):
        raise ValueError("Ошибка: Для моделей 1, 2 и 4 значения 'y' должны быть строго положительными.")
    if np.any(x <= 0):
        raise ValueError("Ошибка: Для моделей 1 и 3 значения 'x' должны быть строго положительными.")

    try:
        # 1. Степенная: y = a * x ^ b => ln(y) = ln(a) + b * ln(x)
        c1 = MNK(np.log(x), np.log(y), weight, 1).solve()
        a1, b1 = np.exp(c1[0]), c1[1]
        y1 = a1 * (x ** b1)

        # 2. Показательная: y = a * e ^ (bx) => ln(y) = ln(a) + bx
        c2 = MNK(x, np.log(y), weight, 1).solve()
        a2, b2 = np.exp(c2[0]), c2[1]
        y2 = a2 * np.exp(b2 * x)

        # 3. Гиперболическая: y = a + b / x => y = a + b * (1 / x)
        c3 = MNK(1/x, y, weight, 1).solve()
        a3, b3 = c3[0], c3[1]
        y3 = a3 + b3 / x

        # 4. Дробно-линейная: y = 1 / (a + bx) => 1 / y = a + bx
        c4 = MNK(x, 1/y, weight, 1).solve()
        a4, b4 = c4[0], c4[1]
        y4 = 1 / (a4 + b4 * x)
    except ValueError as e:
        raise ValueError("Ошибка при расчете моделей: " + str(e))

    models = {
        "y = a * x ^ b": [y1, a1, b1],
        "y = a * e ^ (bx)": [y2, a2, b2],
        "y = a + b / x": [y3, a3, b3],
        "y = 1 / (a + bx)": [y4, a4, b4]
    }

    print(f"{'Модель':<20} | {'P(f, phi)':<12} | {'a':<12} | {'b':<12}|")
    print("-" * 66)
    
    sigma = {}
    for name, param in models.items():
        y_pred, a, b = param
        err = np.sqrt(np.sum((y - y_pred) ** 2) / N)
        sigma[name] = err
        print(f"{name:<20} | {err:<12.6f} | {a:<12.6f} | {b:<12.6f}|")

    best_model = min(sigma, key=sigma.get)
    print("-" * 66)
    print(f"Наилучшая модель: {best_model} (err={sigma[best_model]:.6f})")


def task4():
    print("\nВыполнение задачи 4")
    
    # Сетка для вычислений
    N = 100
    x = np.linspace(-0.5, 1.5, N)
    
    # L[u0] = u0'' + x*u0' + u0 = 0 + x*(-1) + (1-x) = 1 - 2x
    L_u0 = 1 - 2 * x

    x_plt = x.copy()
    plt.figure(figsize=(10, 6))

    for m in [2, 3, 6]:
        # Базисные функции: f_k(x) = x^k * (1-x) = x^k - x^(k+1)
        # Вычисляем L[f_k] = f_k'' + x*f_k' + f_k
        basis_values = []
        for k in range(1, m + 1):
            # f_k(x) = x^k * (1-x) = x^k - x^(k+1)
            fk = (x ** k) - (x ** (k + 1))
            
            # f_k' = k*x^(k-1) - (k+1)*x^k
            dfk = k * (x ** (k - 1)) - (k + 1) * (x ** k)
            
            # f_k'' - обработаны специально для k=1
            if k == 1:
                d2fk = -2 * np.ones_like(x)
            else:
                d2fk = k * (k - 1) * (x ** (k - 2)) - (k + 1) * k * (x ** (k - 1))
            
            # L[f_k] = f_k'' + x*f_k' + f_k
            L_fk = d2fk + x * dfk + fk
            basis_values.append(L_fk)
        
        # Применяем МНК: ищем коэффициенты 
        # Нужно: L[u0] + sum(c_k*L[f_k]) = 2x
        # То есть: sum(c_k*L[f_k]) = 2x - L[u0] = 4x - 1
        # B[i] = (L[f_i], 4x - 1)
        target = 4 * x - 1
        solver = MNK_Basis(basis_values, target)
        coeffs = solver.solve()
        print(f'Коэффициенты для m={m}: {coeffs}')
        
        # Собираем финальное решение y(x) = (1-x) + sum(c_k * x^k(1-x))
        y_res = 1 - x_plt
        for k in range(m):
            y_res += coeffs[k] * (x_plt ** (k + 1)) * (1 - x_plt)
            
        plt.plot(x_plt, y_res, label=f'Решение (m={m})', linewidth=2)

    plt.scatter([0, 1], [1, 0], color='red', zorder=5, s=100, label='Граничные условия')
    plt.title("Решение краевой задачи: $y'' + xy' + y = 2x$")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()
