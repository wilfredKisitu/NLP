import math

def learning_rate_schedule(
        t: int, 
        alpha_max: float, 
        alpha_min: float, 
        T_w: int, 
        T_c: int
    ):
    """
    Args:
        t (int) : current iteration
        alpha_max (float): maximum learning rate
        alpha_min (float): minimum learning rate
        T_w (int): the number of warm-up iterations
        T_c (int): final iterations of cosine annealing
    """

    if t < T_w:
        alpha_t = (t / T_w) * alpha_max

    elif t >= T_w and t <= T_c:

        alpha_t = (
            alpha_min + 0.5 * (1 + math.cos((t - T_w) / (T_c - T_w) * math.pi)) * \
            (alpha_max - alpha_min)
        )
    elif t > T_c:
        alpha_t = alpha_min

    return alpha_t