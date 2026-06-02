import numpy as np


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
