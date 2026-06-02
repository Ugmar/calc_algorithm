import numpy as np


class SplineInterpolator:
    def __init__(self, x, y):
        xy = sorted(zip(x, y))
        self.x = np.array([p[0] for p in xy], dtype=float)
        self.y = np.array([p[1] for p in xy], dtype=float)
        self.n = len(self.x)
        self.run_through()
    
    def run_through(self):
        n = self.n
        x, y = self.x, self.y
        
        h = np.diff(x)

        # Коэффициенты трёхдиагональной системы для u[i]
        # A[i] * u[i - 1] + B[i] * u[i] + D[i] * u[i + 1] = -F[i]
        A = np.zeros(n)
        B = np.zeros(n)
        D = np.zeros(n)
        F = np.zeros(n)

        # Граничное условие: c[0] = 0
        A[0] = 0
        B[0] = -1
        D[0] = 0
        F[0] = 0

        for i in range(2, n):
            A[i - 1] = h[i - 2]
            B[i - 1] = -2 * (h[i - 2] + h[i - 1])
            D[i - 1] = h[i - 1]
            F[i - 1] = -3 * ((y[i] - y[i - 1]) / h[i - 1] - (y[i - 1] - y[i - 2]) / h[i - 2])

        # Прямой ход прогонки
        ksi = np.zeros(n)
        eta = np.zeros(n)

        for i in range(n - 1):
            denominator = B[i] - A[i] * ksi[i]
            ksi[i + 1] = D[i] / denominator
            eta[i + 1] = (A[i] * eta[i] + F[i]) / denominator

        # Обратный ход прогонки
        c = np.zeros(n)
        c[n - 1] = eta[n - 1]

        for i in range(n - 2, -1, -1):
            c[i] = ksi[i + 1] * c[i + 1] + eta[i + 1]

        # Вычисление остальных коэффициентов
        self.a = y.copy()
        self.b = np.zeros(n - 1)
        self.c = c
        self.d = np.zeros(n - 1)

        for i in range(n - 1):
            self.b[i] = (y[i + 1] - y[i]) / h[i] - h[i] / 3 * (2 * c[i] + c[i + 1])
            self.d[i] = (c[i + 1] - c[i]) / (3 * h[i])

    
    # Интерполяция
    def interpolate(self, x0):
        if x0 <= self.x[0]:
            idx = 0
        elif x0 >= self.x[-1]:
            idx = self.n - 2
        else:
            idx = np.searchsorted(self.x, x0) - 1
        
        # Вычисляем значение сплайна
        dx = x0 - self.x[idx]
        result = self.a[idx] + self.b[idx] * dx + self.c[idx] * dx ** 2 + self.d[idx] * dx ** 3
        
        return result


class NewtonInterpolator:
    def __init__(self, x, y):
        xy = sorted(zip(x, y))
        self.x = np.array([p[0] for p in xy], dtype=float)
        self.y = np.array([p[1] for p in xy], dtype=float)

    # нахождение ближайших n соседей для точки x0
    def nearest_index(self, x0, n):
        if n > len(self.x):
            n = len(self.x)

        # бин поиск
        index_x0 = np.searchsorted(self.x, x0)
        left, right = index_x0, index_x0
        indexes = []

        while len(indexes) < n:
            if left > 0 and right < len(self.x):
                if abs(self.x[left - 1] - x0) <= abs(self.x[right] - x0):
                    left -= 1
                    indexes.append(left)
                else:
                    indexes.append(right)
                    right += 1
            elif left > 0:
                left -= 1
                indexes.append(left)
            elif right < len(self.x):
                indexes.append(right)
                right += 1

        return sorted(indexes)

    # Разделенная разность
    def divided_differences(self, x, y):
        n = len(x)
        value = np.array(y, dtype=float)

        for j in range(1, n):
            for i in range(n - 1, j - 1, -1):
                value[i] = (value[i] - value[i - 1]) / (x[i] - x[i - j])

        return value

    # Вычисление полинома Ньютона
    def interpolate(self, x0, degree):
        n = degree + 1
        ind = self.nearest_index(x0, n)

        x = self.x[ind]
        y = self.y[ind]
        
        coef = self.divided_differences(x, y)

        res = coef[-1]
        for i in range(len(coef) - 2, -1, -1):
            res = res * (x0 - x[i]) + coef[i]
        return res


# Интерполяци
def interpolate_nd(axes, values, point, degrees=2):
    # размерность таблицы
    dim = len(axes)
    vals = np.asarray(values, dtype=float)
    if vals.ndim != dim:
        raise ValueError("Размерность values должна совпадать с числом осей в axes")

    p = np.asarray(point, dtype=float)
    if p.shape != (dim,):
        raise ValueError("point должен иметь длину, равную числу осей")

    # degrees может представлять список степеней полинома для каждой размерности\ степень всех размерностей
    if np.isscalar(degrees):
        deg = [int(degrees)] * dim
    else:
        deg = [int(d) for d in degrees]
        if len(deg) != dim:
            raise ValueError("Для degrees нужно либо одно число, либо список длины N")

    for i, axis_nodes in enumerate(axes):
        axis_nodes = np.asarray(axis_nodes, dtype=float)

        if axis_nodes.ndim != 1:
            raise ValueError(f"axes[{i}] должен быть одномерным массивом узлов")
        
        if vals.shape[i] != axis_nodes.size:
            raise ValueError(f"values.shape[{i}] должно совпадать с длиной axes[{i}]")
        
        if deg[i] < 0:
            raise ValueError("Степень интерполяции не может быть отрицательной")

    cur = vals
    # Итерации от последней оси к первой; на каждом шаге мы уменьшаем
    # размерность, интерполируя по текущей последней оси.
    for axis_idx in range(dim - 1, -1, -1):
        nodes, x0, degree = axes[axis_idx], p[axis_idx], deg[axis_idx]

        # Если `cur` уже одномерный, 
        # просто выполняем интерполяцию один раз и получаем скалярное значение.
        if cur.ndim == 1:
            cur = NewtonInterpolator(nodes, cur).interpolate(x0, degree)
        else:
            out_shape = cur.shape[:-1]
            out = np.zeros(out_shape, dtype=float)
            for idx in np.ndindex(out_shape):
                y_slice = cur[idx]
                interp = NewtonInterpolator(nodes, y_slice)
                out[idx] = interp.interpolate(x0, degree)
            cur = out

    return float(cur)


# Интерполяция сплайнами по N измерениям
def interpolate_nd_spline(axes, values, point):
    # размерность таблицы
    dim = len(axes)
    vals = np.asarray(values, dtype=float)
    if vals.ndim != dim:
        raise ValueError("Размерность values должна совпадать с числом осей в axes")

    p = np.asarray(point, dtype=float)
    if p.shape != (dim,):
        raise ValueError("point должен иметь длину, равную числу осей")

    for i, axis_nodes in enumerate(axes):
        axis_nodes = np.asarray(axis_nodes, dtype=float)

        if axis_nodes.ndim != 1:
            raise ValueError(f"axes[{i}] должен быть одномерным массивом узлов")
        
        if vals.shape[i] != axis_nodes.size:
            raise ValueError(f"values.shape[{i}] должно совпадать с длиной axes[{i}]")

    cur = vals
    # Итерации от последней оси к первой; на каждом шаге мы уменьшаем
    # размерность, интерполируя по текущей последней оси.
    for axis_idx in range(dim - 1, -1, -1):
        nodes, x0 = axes[axis_idx], p[axis_idx]

        # Если `cur` уже одномерный, 
        # просто выполняем интерполяцию один раз и получаем скалярное значение.
        if cur.ndim == 1:
            cur = SplineInterpolator(nodes, cur).interpolate(x0)
        else:
            out_shape = cur.shape[:-1]
            out = np.zeros(out_shape, dtype=float)
            for idx in np.ndindex(out_shape):
                y_slice = cur[idx]
                interp = SplineInterpolator(nodes, y_slice)
                out[idx] = interp.interpolate(x0)
            cur = out

    return float(cur)


def interpolate_3d(
    grid,
    x: float,
    y: float,
    z: float,
    method_x: str = "newton",
    method_y: str = "newton",
    method_z: str = "newton",
    degree_x: int | None = None,
    degree_y: int | None = None,
    degree_z: int | None = None,
) -> float:
    xs, ys, zs = grid.xs, grid.ys, grid.zs
    values = grid.values
    
    # Интерполяция по x для каждой пары (z, y)
    step1 = np.zeros((len(zs), len(ys)))
    for iz in range(len(zs)):
        for iy in range(len(ys)):
            row = values[iz, iy, :]
            if method_x == "spline":
                step1[iz, iy] = SplineInterpolator(xs, row).interpolate(x)
            else:
                step1[iz, iy] = NewtonInterpolator(xs, row).interpolate(x, degree_x)
    
    #Интерполяция по y для каждого z
    step2 = np.zeros(len(zs))
    for iz in range(len(zs)):
        col = step1[iz, :]
        if method_y == "spline":
            step2[iz] = SplineInterpolator(ys, col).interpolate(y)
        else:
            step2[iz] = NewtonInterpolator(ys, col).interpolate(y, degree_y)
    
    # Интерполяция по z
    if method_z == "spline":
        result = SplineInterpolator(zs, step2).interpolate(z)
    else:
        result = NewtonInterpolator(zs, step2).interpolate(z, degree_z)
    
    return float(result)
