def load_data(filename):
    # Словарь с данными из файла
    blocks = {}
    block_idx = 0
    current = []

    try:
    # открываем файл, читаем каждый блок отдельно
        with open(filename, "r", encoding="utf-8") as f:
            for raw in f:
                line = raw.strip()

                if line == "" or line.startswith("#"):
                    if current:
                        blocks[block_idx] = current
                        block_idx += 1
                        current = []
                    continue

                try:
                    row = [float(x) for x in line.split()]
                except ValueError:
                    raise ValueError("Значение должно иметь числовой формат")

                current.append(row)
    except FileNotFoundError:
        raise FileNotFoundError(f"Файл {filename} не найден")

    # Обрабатываем последний блок, не вошедший в цикл
    if current:
        blocks[block_idx] = current

    if len(blocks) < 5:
        raise ValueError("Ожидалось минимум 5 числовых блоков: I(t), Nh, sigma, c, q")

    # блоки разбитые по частям
    I_block = blocks[0]
    Nh_block = blocks[1]
    sigma_block = blocks[2]
    c_block = blocks[3]
    q_block = blocks[4]

    if len(I_block) == 0:
        raise ValueError("Пустой блок I(t)")

    t_I = []
    I_values = []
    for row in I_block:
        if len(row) < 3:
            raise ValueError("Строка I(t) должна содержать минимум 3 числа: №, t, I")
        t_I.append(row[1])
        I_values.append(row[2])

    # функция обрабатывающая двумерный массив с данными
    def unpack_surface(block, name):
        if len(block) < 2:
            raise ValueError(f"Пустой или неполный блок {name}")

        p_nodes = block[0]
        if len(p_nodes) < 1:
            raise ValueError(f"В блоке {name} строка узлов p должна содержать минимум 1 числа")

        expected = len(p_nodes) + 1
        T_nodes = []
        table = []
        for row in block[1:]:
            if len(row) != expected:
                raise ValueError(
                    f"В блоке {name} ожидалось {expected} чисел в строке (T + значения по p), получено {len(row)}"
                )
            T_nodes.append(row[0])
            table.append(row[1:])

        if len(table) == 0:
            raise ValueError(f"В блоке {name} нет строк таблицы")
        return p_nodes, T_nodes, table

    p_Nh, T_Nh, Nh_table = unpack_surface(Nh_block, "Nh")
    p_sigma, T_sigma, sigma_table = unpack_surface(sigma_block, "sigma")
    p_c, T_c, c_table = unpack_surface(c_block, "c")
    p_q, T_q, q_table = unpack_surface(q_block, "q")

    return {
        "t_I": t_I,
        "I_values": I_values,
        "T_nodes_Nh": T_Nh,
        "P_nodes_Nh": p_Nh,
        "Nh_table": Nh_table,
        "sigma_table": sigma_table,
        "c_table": c_table,
        "q_table": q_table,
        "T_nodes_sigma": T_sigma,
        "T_nodes_c": T_c,
        "T_nodes_q": T_q,
        "P_nodes_sigma": p_sigma,
        "P_nodes_c": p_c,
        "P_nodes_q": p_q
    }
