import numpy as np

# Нахождения коэффициентов аппроксимирующего полинома методом наименьших квадратов.
class MNK:
    def __init__(self, X, Y, weights, degree):
        self.X = np.array(X, dtype=float)
        self.Y = np.array(Y, dtype=float)
        self.W = np.array(weights, dtype=float)

        self.degree = degree

    def solve(self):
        n = self.degree + 1
        X = self.X
        Y = self.Y
        W = self.W
        
        A = np.zeros((n, n), dtype=float)
        B = np.zeros(n, dtype=float)

        # Считаем суммы для матрицы A и вектора B с учетом весов
        for k in range(n):
            for j in range(n):
                A[k, j] = np.sum(W * (X ** (k + j)))
            B[k] = np.sum(W * (X ** k) * Y)

        # Решаем систему методом Гаусса
        coeffs = Gauss(A, B).solve()
        return coeffs

class MNK2D:
    def __init__(self, X, Y, Z, weights, degree):
        self.X = np.array(X, dtype=float)
        self.Y = np.array(Y, dtype=float)
        self.Z = np.array(Z, dtype=float)
        self.W = np.array(weights, dtype=float)
        self.degree = degree
        self.terms = self._build_terms(degree)

    def _build_terms(self, degree):
        terms = []
        for total_degree in range(degree + 1):
            for x_degree in range(total_degree + 1):
                y_degree = total_degree - x_degree
                terms.append((x_degree, y_degree))
        return terms

    def solve(self):
        X = self.X
        Y = self.Y
        Z = self.Z
        W = self.W
        terms = self.terms
        n = len(terms)

        values = np.zeros((n, len(X)), dtype=float)
        for i, (x_degree, y_degree) in enumerate(terms):
            values[i] = (X ** x_degree) * (Y ** y_degree)

        A = np.zeros((n, n), dtype=float)
        B = np.zeros(n, dtype=float)

        for i in range(n):
            B[i] = np.sum(W * values[i] * Z)
            for j in range(i, n):
                value = np.sum(W * values[i] * values[j])
                A[i, j] = value
                A[j, i] = value

        return Gauss(A, B).solve()

class MNK_Basis:
    def __init__(self, basis_func, value):
        # basis_func: список массивов [u1(x), u2(x), ..., um(x)]
        # target_values: массив значений правой части (B)        
        self.Phi = np.array(basis_func)
        self.Y = np.array(value)
        self.N = len(self.Y)
        self.m = len(basis_func)
        self.W = np.ones(self.N)

    def solve(self):
        A = np.zeros((self.m, self.m))
        B = np.zeros(self.m)

        for i in range(self.m):
            # Правая часть уравнения
            B[i] = np.sum(self.Phi[i] * self.Y)
            for j in range(self.m):
                # Элементы матрицы уравнения
                A[i, j] = np.sum(self.W * self.Phi[i] * self.Phi[j])
                
                
        return Gauss(A, B).solve()

class Gauss:
    def __init__(self, A, B):
        self.A = np.array(A, dtype=float)
        self.B = np.array(B, dtype=float)
        self.n = len(B)

    def solve(self):
        A = self.A.copy()
        B = self.B.copy()
        n = self.n

        # Прямой ход
        for i in range(n):
            # Поиск максимального элемента в столбце для выбора главного элемента
            max_row = i + np.argmax(np.abs(A[i:, i]))
            if abs(A[max_row, i]) < 1e-12:
                raise ValueError("Система не имеет единственного решения (нулевой столбец)")
            # Перестановка строк
            if max_row != i:
                A[[i, max_row]] = A[[max_row, i]]
                B[[i, max_row]] = B[[max_row, i]]

            # Приведение к треугольному виду
            for j in range(i + 1, n):
                factor = A[j, i] / A[i, i]
                A[j, i:] -= factor * A[i, i:]
                B[j] -= factor * B[i]

        # Обратный ход
        x = np.zeros(n)
        for i in range(n - 1, -1, -1):
            x[i] = (B[i] - np.dot(A[i, i + 1:], x[i + 1:])) / A[i, i]
        return x
