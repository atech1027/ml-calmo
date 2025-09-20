import yaml, os
from pathlib import Path
from src.ml_calmo.data.generate_dynamic_instances import generate_instance
from src.ml_calmo.models.lstm_demand import TinyLSTM
from src.ml_calmo.models.cnn_traffic import TinyCNN
from src.ml_calmo.models.dqn_agent import DQNAgent
from src.ml_calmo.control.queue_controller import QueueController
from src.ml_calmo.routing.environment import RoutingEnv

def main():
    cfg = yaml.safe_load(open("config.yaml"))
    os.makedirs("outputs", exist_ok=True)

    inst = generate_instance(
        n_customers=cfg["num_customers"],
        priority_prob=cfg["priority_prob"],
        episode_minutes=cfg["episode_length_minutes"],
        time_step=cfg["time_step_minutes"],
        seed=cfg["seed"],
    )
    lstm = TinyLSTM(input_size=1, hidden_size=cfg["lstm_hidden"], num_layers=cfg["lstm_layers"])
    cnn = TinyCNN(in_channels=1, channels=cfg["cnn_channels"])
    qc = QueueController(epsilon=cfg["stability_epsilon"])
    env = RoutingEnv(
        num_vehicles=cfg["num_vehicles"],
        instance=inst,
        window_minutes=cfg["window_minutes"],
        time_step=cfg["time_step_minutes"],
        queue_controller=qc,
        costs={
            "alpha_delivery": cfg["alpha_delivery"],
            "alpha_waiting": cfg["alpha_waiting"],
            "alpha_penalty": cfg["alpha_penalty"],
            "alpha_priority_reward": cfg["alpha_priority_reward"],
            "alpha_preempt_cost": cfg["alpha_preempt_cost"],
            "beta_reposition": cfg["beta_reposition"],
            "beta_delay": cfg["beta_delay"],
            "beta_switch": cfg["beta_switch"],
        }
    )
    agent = DQNAgent(
        state_dim=env.state_dim, action_dim=env.action_dim, lr=cfg["lr"], gamma=cfg["gamma"],
        eps_start=cfg["epsilon_start"], eps_end=cfg["epsilon_end"], eps_decay_episodes=cfg["epsilon_decay_episodes"],
        batch_size=cfg["batch_size"], capacity=cfg["replay_capacity"], target_update=cfg["target_update"]
    )
    s = env.reset(); total_reward = 0.0; done = False
    while not done:
        a = agent.act(s, train=False)
        s, r, done, info = env.step(a, lstm=lstm, cnn=cnn)
        total_reward += r

    (Path("outputs")/"demo_summary.txt").write_text(f"Total reward: {total_reward:.3f}\nMetrics: {env.get_metrics()}\n")
    print("Demo finished. See outputs/demo_summary.txt")

if __name__ == "__main__":
    main()
