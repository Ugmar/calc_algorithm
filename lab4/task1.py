import numpy as np

def system_f(z):
    x, y = z
    if x - y <= 0:
        return np.array([np.inf, np.inf])
    f1 = 20 * np.log(x - y) - x - y - 6
    f2 = 20 * np.sin(0.7 * x - 0.7 * y) + 7 * x + 7 * y
    return np.array([f1, f2])

def jacobian(z):
    x, y = z
    if x - y <= 0:
        return np.array([[1.0, 0.0], [0.0, 1.0]])
    df1_dx = 20/(x - y) - 1
    df1_dy = -20/(x - y) - 1
    df2_dx = 20 * 0.7 * np.cos(0.7 * (x - y)) + 7
    df2_dy = -20 * 0.7 * np.cos(0.7 * (x - y)) + 7
    return np.array([[df1_dx, df1_dy], [df2_dx, df2_dy]])

def bisection_func(u):
    if u <= 0: return -np.inf
    v = 20 * np.log(u) - 6
    return 20 * np.sin(0.7 * u) + 7 * v

def solve_system(eps, max_iter):
    z = np.array([2.0e10, 0.5])
    z_start = z
    
    a = 1.0001
    b = z[0] - z[1]
    
    for _ in range(max_iter):
        z = z_start.copy()
        
        for i in range(max_iter):
            f = system_f(z)
            j = jacobian(z)
            
            if np.any(np.isnan(f)) or np.any(np.isinf(f)):
                break
                
            try:
                delta = np.linalg.solve(j, -f)
                z = z + delta
                if np.linalg.norm(delta) < eps:
                    return z, i + 1
            except np.linalg.LinAlgError:
                break
        
        mid = (a + b) / 2.0
        if bisection_func(a) * bisection_func(mid) <= 0:
            b = mid
        else:
            a = mid
            
        u_approx = mid
        v_approx = 20 * np.log(u_approx) - 6
        
        x_new = (u_approx + v_approx) / 2.0
        y_new = (v_approx - u_approx) / 2.0
        
        z_start = np.array([x_new, y_new])
        
    return z, max_iter

for eps in [1e-3, 1e-6]:
    max_iter = 100
    res, iters = solve_system(eps, max_iter)
    print(f"Eps: {eps}, Решение: {res}, Итераций: {iters}")
