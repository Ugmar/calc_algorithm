from constants import EPS, MAX_ITER, P_MAX, P_MIN
from interpolation import interpolate_nd


def interpolate_property(t_val, p_val, t_nodes, p_nodes, table, deg_T=2, deg_p=2):
    return interpolate_nd([t_nodes, p_nodes], table, [t_val, p_val], [deg_T, deg_p])


# Поиск давления дихотомией
def find_Pn(t_val, Nh_const, t_nodes, p_nodes, nh_table, p_min=P_MIN, p_max=P_MAX, deg_T=2, deg_p=2, eps=EPS, max_iter=MAX_ITER):
    def f(p_val):
        Nh_val = interpolate_property(t_val, p_val, t_nodes, p_nodes, nh_table, deg_T, deg_p)
        return Nh_val - Nh_const

    f_low = f(p_min)
    f_high = f(p_max)
    p_mid = f_low

    if f_low * f_high > 0:
        return p_min if abs(f_low) < abs(f_high) else p_max

    for _ in range(max_iter):
        p_mid = (p_min + p_max) / 2
        f_mid = f(p_mid)

        if abs(f_mid) < eps:
            return p_mid

        if f_low * f_mid < 0:
            p_max = p_mid
            f_high = f_mid
        else:
            p_min = p_mid
            f_low = f_mid

    return p_mid
