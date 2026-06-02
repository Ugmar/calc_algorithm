import matplotlib.pyplot as plt
import numpy as np

from constants import DEG_I, DEG_P, DEG_T, P_MAX, P_MIN, t0, tau, tk, tx, T0, Nh_const, R, L
from interpolation import NewtonInterpolator
from solver import find_Pn, interpolate_property


def calc_phi(j, T, p, T_nodes_sigma, P_nodes_sigma, sigma_table, T_nodes_q, P_nodes_q, q_table, T_nodes_c, P_nodes_c, c_table):
    sigma_val = interpolate_property(T, p, T_nodes_sigma, P_nodes_sigma, sigma_table, DEG_T, DEG_P)
    q_val = interpolate_property(T, p, T_nodes_q, P_nodes_q, q_table, DEG_T, DEG_P)
    c_val = interpolate_property(T, p, T_nodes_c, P_nodes_c, c_table, DEG_T, DEG_P)

    return (j ** 2 / sigma_val - q_val) / c_val


def run_simulation(data):
    t_I = data["t_I"]
    I = data["I_values"]
    
    T_nodes_Nh = data["T_nodes_Nh"]
    T_nodes_sigma = data["T_nodes_sigma"]
    T_nodes_c = data["T_nodes_c"]
    T_nodes_q = data["T_nodes_q"]

    P_nodes_sigma = data["P_nodes_sigma"]
    P_nodes_c = data["P_nodes_c"]
    P_nodes_q = data["P_nodes_q"]
    P_nodes_Nh = data["P_nodes_Nh"]

    Nh = data["Nh_table"]
    c_table = data["c_table"]
    sigma_table = data["sigma_table"]
    q_table = data["q_table"]

    I_interp = NewtonInterpolator(t_I, I)

    t = np.arange(t0, tk + tau, tau)
    n_steps = len(t)

    T = np.zeros(n_steps)
    P = np.zeros(n_steps)
    
    sigma = np.zeros(n_steps)
    q = np.zeros(n_steps)
    Rd = np.zeros(n_steps)
    Fr = np.zeros(n_steps)

    T[0] = T0
    P[0] = find_Pn(T[0], Nh_const, T_nodes_Nh, P_nodes_Nh, Nh, P_MIN, P_MAX, DEG_T, DEG_P)

    # метод Рунге-Кутты 2-го порядка
    for n in range(n_steps - 1):
        tn = t[n]

        I_n = I_interp.interpolate(tn, DEG_I) # сила тока в момент времени n
        j_n = I_n / (np.pi * R ** 2) # плотность тока в момент времени n

        phi_n = calc_phi(
            j_n, T[n], P[n],
            T_nodes_sigma, P_nodes_sigma, sigma_table,
            T_nodes_q, P_nodes_q, q_table,
            T_nodes_c, P_nodes_c, c_table
        )

        # Предсказание на полшага
        T_mid = T[n] + phi_n * tau / 2
        # Давление в середине
        p_mid = find_Pn(T_mid, Nh_const, T_nodes_Nh, P_nodes_Nh, Nh, P_MIN, P_MAX, DEG_T, DEG_P)

        # Ток в момент tn + tau / 2
        t_mid = tn + tau / 2
        I_mid = I_interp.interpolate(t_mid, DEG_I)
        j_mid = I_mid / (np.pi * R ** 2)

        phi_mid = calc_phi(
            j_mid, T_mid, p_mid,
            T_nodes_sigma, P_nodes_sigma, sigma_table,
            T_nodes_q, P_nodes_q, q_table,
            T_nodes_c, P_nodes_c, c_table
        )

        # Финальное значение
        T[n + 1] = T[n] + tau * phi_mid
        P[n + 1] = find_Pn(T[n + 1], Nh_const, T_nodes_Nh, P_nodes_Nh, Nh, P_MIN, P_MAX, DEG_T, DEG_P)

        # Вычисляем sigma, q в новый момент
        sigma[n + 1] = interpolate_property(T[n + 1], P[n + 1], T_nodes_sigma, P_nodes_sigma, sigma_table, DEG_T, DEG_P)
        q[n + 1] = interpolate_property(T[n + 1], P[n + 1], T_nodes_q, P_nodes_q, q_table, DEG_T, DEG_P)

        Rd[n + 1] = L / (np.pi * sigma[n + 1] * R**2)
        Fr[n + 1] = q[n + 1] * R / 2

    # Т.к в цикле начинаем заполнять с 0 + 1 элемента, нужно заполнить 0 значения
    sigma[0] = interpolate_property(T[0], P[0], T_nodes_sigma, P_nodes_sigma, sigma_table, DEG_T, DEG_P)
    q[0] = interpolate_property(T[0], P[0], T_nodes_q, P_nodes_q, q_table, DEG_T, DEG_P)
    Rd[0] = L / (np.pi * sigma[0] * R ** 2)
    Fr[0] = q[0] * R / 2

    return {
        "t": t,
        "T": T,
        "P": P,
        "sigma": sigma,
        "q": q,
        "Rd": Rd,
        "Fr": Fr,
    }


def plot_results(results):
    t = results["t"]
    T = results["T"]
    P = results["P"]
    sigma = results["sigma"]
    q = results["q"]
    Rd = results["Rd"]
    Fr = results["Fr"]

    plt.figure(figsize=(12, 10))

    plt.subplot(3, 2, 1)
    plt.plot(t * 1e6, T, "b-")
    plt.xlabel("t, мкс")
    plt.ylabel("T, K")
    plt.title("Температура")
    plt.grid(True)

    plt.subplot(3, 2, 2)
    plt.plot(t * 1e6, P, "r-")
    plt.xlabel("t, мкс")
    plt.ylabel("p, МПа")
    plt.title("Давление")
    plt.grid(True)

    plt.subplot(3, 2, 3)
    plt.plot(t * 1e6, sigma, "g-")
    plt.xlabel("t, мкс")
    plt.ylabel("σ, 1/(Ом·см)")
    plt.title("Электропроводность")
    plt.grid(True)

    plt.subplot(3, 2, 4)
    plt.plot(t * 1e6, q, "m-")
    plt.xlabel("t, мкс")
    plt.ylabel("q, Вт/см³")
    plt.title("Объёмная мощность излучения")
    plt.grid(True)

    plt.subplot(3, 2, 5)
    plt.plot(t * 1e6, Rd, "c-")
    plt.xlabel("t, мкс")
    plt.ylabel("R_d, Ом")
    plt.title("Сопротивление разряда")
    plt.grid(True)

    plt.subplot(3, 2, 6)
    plt.plot(t * 1e6, Fr, "y-")
    plt.xlabel("t, мкс")
    plt.ylabel("F_r, Вт/см²")
    plt.title("Поток излучения на поверхности")
    plt.grid(True)

    plt.tight_layout()
    plt.show()


def print_results(results):
    t = results["t"]
    T = results["T"]
    P = results["P"]
    sigma = results["sigma"]
    q = results["q"]
    Rd = results["Rd"]
    Fr = results["Fr"]

    print("Результаты:")
    print("t, мкс    T, K          p, МПа    sigma        q          Rd        Fr")
    step = max(1, len(t) // 20)
    for i in range(0, len(t), step):
        print(
            f"{t[i] * 1e6:<8.4g}  {T[i]:<12.4g}  {P[i]:<8.4g}  "
            f"{sigma[i]:<8.4g}  {q[i]:<12.4g}  {Rd[i]:<8.4g}  {Fr[i]:<8.4g}"
        )
