from __future__ import annotations

from parser import parse_data_file
from interpolation import interpolate_3d
from utils import read_float, read_int, read_menu_choice


DATA_FILE = "data.txt"


def main() -> None:
    grid = parse_data_file(DATA_FILE)

    print("Многомерная интерполяция табличной функции u = f(x, y, z)")
    print(f"Файл данных: {DATA_FILE}")
    print()
    print("Выберите способ интерполяции:")
    print("1. Полиномы Ньютона")
    print("2. Кубические сплайны")
    print("3. Смешанный метод")

    choice = read_menu_choice("Ваш выбор: ", {"1", "2", "3"})
    x = read_float("Введите x: ")
    y = read_float("Введите y: ")
    z = read_float("Введите z: ")

    degree_x = degree_y = degree_z = None

    if choice == "1":
        degree_x = read_int("Введите степень полинома по x (nx): ")
        degree_y = read_int("Введите степень полинома по y (ny): ")
        degree_z = read_int("Введите степень полинома по z (nz): ")
        result = interpolate_3d(
            grid, x, y, z,
            method_x="newton",
            method_y="newton",
            method_z="newton",
            degree_x=degree_x,
            degree_y=degree_y,
            degree_z=degree_z,
        )
    elif choice == "2":
        result = interpolate_3d(
            grid, x, y, z,
            method_x="spline",
            method_y="spline",
            method_z="spline",
        )
    else:
        print("Задайте метод по каждой оси: n - Ньютон, s - сплайн")
        mx = read_menu_choice("Метод по x: ", {"n", "s"})
        my = read_menu_choice("Метод по y: ", {"n", "s"})
        mz = read_menu_choice("Метод по z: ", {"n", "s"})

        method_x = "newton" if mx == "n" else "spline"
        method_y = "newton" if my == "n" else "spline"
        method_z = "newton" if mz == "n" else "spline"

        if method_x == "newton":
            degree_x = read_int("Введите степень полинома по x (nx): ")
        if method_y == "newton":
            degree_y = read_int("Введите степень полинома по y (ny): ")
        if method_z == "newton":
            degree_z = read_int("Введите степень полинома по z (nz): ")

        result = interpolate_3d(
            grid, x, y, z,
            method_x=method_x,
            method_y=method_y,
            method_z=method_z,
            degree_x=degree_x,
            degree_y=degree_y,
            degree_z=degree_z,
        )

    print()
    print(f"u({x:.6g}, {y:.6g}, {z:.6g}) = {result:.10g}")


if __name__ == "__main__":
    main()
