from __future__ import annotations

import numpy as np

from interpolation import NewtonInterpolator, SplineInterpolator


STEP = 0.25
NEWTON_DEGREE = 2


def f1(x: float, y: float) -> float:
    return x ** 2 + y ** 2 + x * y + x + y + 1


def f2(x: float, y: float) -> float:
    return (x ** 2 + y ** 2 + x * y) / (x ** 2 + y ** 2)


def f3(x: float, y: float) -> float:
    return np.sqrt(x ** 2 + y ** 2 + x * y + x + y + 1)


def interpolate_newton(
    func,
    xs: list[float],
    ys: list[float],
    x0: float,
    y0: float,
    degree: int,
) -> float:
    intermed = []
    for y in ys:
        row = [func(x, y) for x in xs]
        intermed.append(NewtonInterpolator(xs, row).interpolate(x0, degree))
    return NewtonInterpolator(ys, intermed).interpolate(y0, degree)


def interpolate_spline(
    func,
    xs: list[float],
    ys: list[float],
    x0: float,
    y0: float,
) -> float:
    intermed = []
    for y in ys:
        row = [func(x, y) for x in xs]
        intermed.append(SplineInterpolator(xs, row).interpolate(x0))
    return SplineInterpolator(ys, intermed).interpolate(y0)


def interpolate_mix(
    func,
    xs: list[float],
    ys: list[float],
    x0: float,
    y0: float,
    degree: int,
) -> float:
    intermed = []
    for y in ys:
        row = [func(x, y) for x in xs]
        intermed.append(NewtonInterpolator(xs, row).interpolate(x0, degree))
    return SplineInterpolator(ys, intermed).interpolate(y0)


def calc_errors(
    func,
    xs: list[float],
    ys: list[float],
    method_name: str,
    degree: int,
) -> tuple[float, float]:
    x_points = np.arange(min(xs), max(xs) + STEP, STEP)
    y_points = np.arange(min(ys), max(ys) + STEP, STEP)
    errors = []

    for x0 in x_points:
        for y0 in y_points:
            y = func(x0, y0)

            if method_name == "Newton":
                approx = interpolate_newton(func, xs, ys, x0, y0, degree)
            elif method_name == "Spline":
                approx = interpolate_spline(func, xs, ys, x0, y0)
            else:
                approx = interpolate_mix(func, xs, ys, x0, y0, degree)

            errors.append(abs(approx - y))

    err = np.asarray(errors, dtype=float)
    return float(err.mean()), float(err.max())


def format_table(rows: list[tuple[str, str, float, float]]) -> str:
    headers = ("Function", "Method", "Mean abs error", "Max abs error")
    body = [
        (func_name, method, f"{mean_err:.8f}", f"{max_err:.8f}")
        for func_name, method, mean_err, max_err in rows
    ]

    widths = [
        max(len(headers[i]), max(len(row[i]) for row in body))
        for i in range(len(headers))
    ]

    def format_row(row: tuple[str, str, str, str]) -> str:
        return " | ".join(row[i].ljust(widths[i]) for i in range(len(row)))

    separator = "-+-".join("-" * width for width in widths)
    lines = [format_row(headers), separator]
    lines.extend(format_row(row) for row in body)
    return "\n".join(lines)


def main() -> None:
    cases = [
        ("f1", f1, [0, 1, 2, 3, 4], [0, 1, 2, 3, 4]),
        ("f2", f2, [1, 2, 3, 4], [1, 2, 3, 4]),
        ("f3", f3, [0, 1, 2, 3, 4], [0, 1, 2, 3, 4]),
    ]
    methods = ("Newton", "Spline", "Mix")

    rows = []
    for func_name, func, xs, ys in cases:
        for method in methods:
            mean_err, max_err = calc_errors(func, xs, ys, method, NEWTON_DEGREE)
            rows.append((func_name, method, mean_err, max_err))

    print(f"Newton degree: {NEWTON_DEGREE}")
    print(f"Probe step: {STEP}")
    print()
    print(format_table(rows))


if __name__ == "__main__":
    main()
