import math, random, numpy as np

class RoutingEnv:
    def __init__(self, num_vehicles, instance, window_minutes, time_step, queue_controller, costs):
        self.num_vehicles = num_vehicles
        self.inst = instance
        self.window = window_minutes
        self.dt = time_step
        self.qc = queue_controller
        self.costs = costs
        self.action_dim = num_vehicles * 2 + 1
        self.state_dim = 5
        self.reset()

    def reset(self):
        self.t = 0
        self.horizon = self.inst["T"]
        self.backlog = []
        self.vehicles = [{"busy_until":0, "loc":0, "working":False} for _ in range(self.num_vehicles)]
        self.metrics = {"delivered":0, "priority_ok":0, "penalty_cost":0.0, "preempt_cost":0.0, "wait_time":0.0, "travel_time":0.0}
        return self._state()

    def _state(self):
        util = np.mean([1.0 if v["busy_until"] > self.t else 0.0 for v in self.vehicles])
        backlog_len = len(self.backlog)
        avg_travel = self.inst["traffic_factor"](self.t)
        idle_ratio = 1.0 - util
        t_left = max(0.0, (self.horizon - self.t) / max(1.0, self.horizon))
        return np.array([util, backlog_len/50.0, avg_travel, idle_ratio, t_left], dtype=np.float32)

    def step(self, action, lstm, cnn):
        arrivals = self.inst["arrivals"](self.t)
        self.backlog.extend(arrivals)

        lam_p = 0.1 * len([o for o in self.backlog if o["priority"]])
        lam_r = 0.1 * len([o for o in self.backlog if not o["priority"]])
        mu_hat = max(0.1, sum(1.0 for v in self.vehicles if v["busy_until"] <= self.t))

        admit, rho_hat = self.qc.admit(predicted_lambda=(lam_p+lam_r), predicted_mu=mu_hat)
        if not admit:
            self.backlog = [o for o in self.backlog if o["priority"]]

        reward = 0.0
        preempt_cost = 0.0

        if action < self.action_dim - 1 and self.backlog:
            veh_idx = action % self.num_vehicles
            prio_first = action // self.num_vehicles == 1
            cand = [o for o in self.backlog if o["priority"]] if prio_first else [o for o in self.backlog if not o["priority"]]
            if not cand:
                cand = list(self.backlog)
            order = random.choice(cand)

            if order["priority"] and self.vehicles[veh_idx]["busy_until"] > self.t:
                preempt_cost = self.costs["beta_switch"] + self.costs["beta_delay"]
                self.metrics["preempt_cost"] += preempt_cost
                self.backlog.append({"priority": False, "deadline": self.t + 60, "loc": 0})

            travel_factor = self.inst["traffic_factor"](self.t)
            service_minutes = int(max(1, 5 * travel_factor))
            self.vehicles[veh_idx]["busy_until"] = self.t + service_minutes
            self.vehicles[veh_idx]["working"] = True
            self.metrics["travel_time"] += service_minutes

            deadline = order["deadline"]
            delay = max(0, (self.t + service_minutes) - deadline)
            penalty = self.costs["alpha_penalty"] * (delay/10.0)
            pr_bonus = self.costs["alpha_priority_reward"] if order["priority"] and delay == 0 else 0.0
            reward += - self.costs["alpha_delivery"] * (service_minutes/10.0) - self.costs["alpha_waiting"] * (len(self.backlog)/50.0) - penalty + pr_bonus - self.costs["alpha_preempt_cost"] * preempt_cost

            try:
                self.backlog.remove(order)
            except ValueError:
                pass
            self.metrics["delivered"] += 1
            if order["priority"] and delay == 0:
                self.metrics["priority_ok"] += 1
            self.metrics["penalty_cost"] += penalty
        else:
            reward -= 0.01

        self.t += self.dt
        for v in self.vehicles:
            if v["busy_until"] <= self.t:
                v["working"] = False

        done = self.t >= self.horizon
        return self._state(), float(reward), done, {"rho_hat": rho_hat}

    def get_metrics(self):
        return dict(self.metrics)
