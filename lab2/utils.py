from __future__ import annotations


def read_float(prompt: str) -> float:
    while True:
        try:
            return float(input(prompt).strip().replace(",", "."))
        except ValueError:
            print("Введите число.")


def read_int(prompt: str) -> int:
    while True:
        try:
            value = int(input(prompt).strip())

            if value < 0:
                raise ValueError
            
            return value
        except ValueError:
            print(f"Введите целое число.")


def read_menu_choice(prompt: str, allowed: set[str]) -> str:
    while True:
        value = input(prompt).strip()
        if value in allowed:
            return value
        print("Некорректный выбор.")
