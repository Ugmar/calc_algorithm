from tasks import task1, task2, task3, task4


try:
    task2()
    # task1()
    # task3()
    # task4()
except Exception as e:
    print(f"Ошибка: {e}")
