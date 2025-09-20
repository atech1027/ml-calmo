import math, random

def _sin_combo(t, T):
    return 1 + 0.5*math.sin(2*math.pi*t/T) + 0.3*math.sin(4*math.pi*t/T)

def generate_instance(n_customers=24, priority_prob=0.2, episode_minutes=240, time_step=5, seed=0):
    random.seed(seed)
    lam0_per_step = max(1, n_customers // (episode_minutes // time_step))
    T = episode_minutes

    def arrivals(t):
        lam_t = lam0_per_step * _sin_combo(t, T)
        k = max(0, int(random.gauss(lam_t, 0.5)))
        arr = []
        for _ in range(k):
            prio = random.random() < priority_prob
            deadline = t + random.choice([time_step, 2*time_step, 3*time_step, 4*time_step])
            arr.append({"priority": prio, "deadline": deadline, "loc": 0})
        return arr

    def traffic_factor(t):
        base = 1.0 + 0.2*math.sin(2*math.pi*t/max(1, T//4))
        noise = 0.05*random.random()
        return max(1.0, base + noise)

    return {"arrivals": arrivals, "traffic_factor": traffic_factor, "T": T}
