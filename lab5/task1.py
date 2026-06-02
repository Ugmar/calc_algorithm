import numpy as np

def f_k1(x):
    """Подынтегральная функция при k=1: |x|"""
    return np.abs(x)

def f_k2(x):
    """Подынтегральная функция при k=2: |x|^2"""
    return np.abs(x) ** 2

def integrate_trapezoidal(f, a, b, n):
    """Метод трапеций"""
    h = (b - a) / n
    result = 0.5 * (f(a) + f(b))
    for i in range(1, n):
        result += f(a + i * h)
    return result * h

def integrate_simpson(f, a, b, n):
    """Метод Симпсона"""
    if n % 2 != 0:
        n += 1  # Количество отрезков должно быть четным
    x = np.linspace(a, b, n + 1)
    y = f(x)
    h = (b - a) / n
    result = y[0] + y[-1]
    result += 4 * np.sum(y[1:-1:2])
    result += 2 * np.sum(y[2:-1:2])
    return float(result * h / 3)


def integrate_gauss_3(f, a, b):
    """Метод Гаусса для 3-х узлов (аналитически заданные узлы и веса)"""
    t = [-np.sqrt(3/5), 0.0, np.sqrt(3/5)]
    matrix = np.array([[1, 1, 1], [-np.sqrt(3/5), 0.0, np.sqrt(3/5)], [3/5, 0, 3/5]])
    vector = np.array([2.0, 0.0, 2/3])
    w = np.linalg.solve(matrix, vector)
    
    result = 0.0
    for i in range(3):
        # Переход от отрезка [-1, 1] к отрезку [a, b]
        x = (b - a) / 2 * t[i] + (b + a) / 2
        result += w[i] * f(x)
    return result * (b - a) / 2

def run_task1():
    print("--- Задание 1: Интеграл от |x|^k на [-1, 1] ---")
    a, b = -1.0, 1.0
    n = 10 # Количество разбиений для Трапеций и Симпсона
    
    # Аналитические значения
    exact_k1 = 1.0
    exact_k2 = 2 / 3
    
    print("\nДля k = 1 (разрыв производной в нуле):")
    print(f"Точное значение: {exact_k1}")
    trap = integrate_trapezoidal(f_k1, a, b, n)
    simpson = integrate_simpson(f_k1, a, b, n)
    gauss = integrate_gauss_3(f_k1, a, b)
    print(f"Трапеции (N={n}): {trap:.6f} (Погрешность: {abs(exact_k1 - trap):.6e})")
    print(f"Симпсон  (N={n}): {simpson:.6f} (Погрешность: {abs(exact_k1 - simpson):.6e})")
    print(f"Гаусс (3 узла):  {gauss:.6f} (Погрешность: {abs(exact_k1 - gauss):.6e})")

    print("\nДля k = 2 (нет разрыва первой производной):")
    print(f"Точное значение: {exact_k2:.6f}")

    trap = integrate_trapezoidal(f_k2, a, b, n)
    simpson = integrate_simpson(f_k2, a, b, n)
    gauss = integrate_gauss_3(f_k2, a, b)
    print(f"Трапеции (N={n}): {trap:.6f} (Погрешность: {abs(exact_k2 - trap):.6e})")
    print(f"Симпсон  (N={n}): {simpson:.6f} (Погрешность: {abs(exact_k2 - simpson):.6e})")
    print(f"Гаусс (3 узла):  {gauss:.6f} (Погрешность: {abs(exact_k2 - gauss):.6e})")

