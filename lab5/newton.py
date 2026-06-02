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
