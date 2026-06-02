from data_loader import load_data
from simulation import plot_results, print_results, run_simulation

TEXT = input("Введите имя файла: ")

def main():
    try:
        data = load_data(TEXT)
        results = run_simulation(data)
        print_results(results)
        plot_results(results)
    except FileNotFoundError:
        print(f"Файл {TEXT} не найден")
    except ValueError as e:
        print(f"Ошибка обработки данных: {e}")
        
if __name__ == "__main__":
    main()
