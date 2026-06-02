import numpy as np

def simpson_integral(f, a, b, n=100):
    if n % 2 == 1: n += 1
    h = (b - a) / n
    x = np.linspace(a, b, n + 1)
    y = f(x)
    return h/3 * (y[0] + y[-1] + 4 * np.sum(y[1:-1:2]) + 2 * np.sum(y[2:-2:2]))

def laplace_phi(x):
    coeff = 2 / np.sqrt(2 * np.pi)
    func = lambda t: np.exp(-t**2 / 2)
    return coeff * simpson_integral(func, 0, x) 

def find_x_laplace(target_phi, tol=1e-6):
    a, b = -10, 10
    while (b - a) / 2 > tol:
        mid = (a + b) / 2
        if laplace_phi(mid) < target_phi:
            a = mid
        else:
            b = mid
    return (a + b) / 2

target = 0.5  # Пример заданного значения 
result_x = find_x_laplace(target)
print(f"Для Ф(x) = {target}, x = {result_x:.6f}")
