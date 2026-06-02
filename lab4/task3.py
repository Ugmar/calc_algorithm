import matplotlib.pyplot as plt
import numpy as np

def solve_bvp(N=50, eps=1e-5):
    h = 1.0 / N 
    x = np.linspace(0, 1, N + 1)
    # Начальное приближение: прямая y = 1 + 2x 
    y = 1 + 2 * x 
    
    for _ in range(10):  # Итерации Ньютона 
        A = np.zeros(N + 1)
        B = np.zeros(N + 1)
        C = np.zeros(N + 1)
        F = np.zeros(N + 1)
        
        # Граничные условия 
        B[0], F[0] = 1, y[0] - 1
        B[N], F[N] = 1, y[N] - 3
        
        # Линеаризация уравнения y'' - y^3 = x^2 
        for n in range(1, N):
            A[n] = 1 / h**2
            B[n] = -2 / h**2 - 3 * (y[n]**2)
            C[n] = 1 / h**2
            F[n] = (y[n-1] - 2*y[n] + y[n+1])/h**2 - y[n]**3 - x[n]**2
        
        # Метод прогонки 
        alpha = np.zeros(N + 1)
        beta = np.zeros(N + 1)
        for i in range(N):
            d = B[i] + A[i] * alpha[i]
            alpha[i+1] = -C[i] / d
            beta[i+1] = (F[i] - A[i] * beta[i]) / d
        
        dy = np.zeros(N + 1)
        dy[N] = (F[N] - A[N] * beta[N]) / (B[N] + A[N] * alpha[N])
        for i in range(N-1, -1, -1):
            dy[i] = alpha[i+1] * dy[i+1] + beta[i+1]
            
        y -= dy
        if np.linalg.norm(dy) < eps: break
    return x, y

x_vals, y_vals = solve_bvp()
plt.plot(x_vals, y_vals, label='y(x)')
plt.title("Решение краевой задачи")
plt.grid(True)
plt.show()
