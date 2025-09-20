import argparse, yaml
from pathlib import Path
from tqdm import trange
from src.ml_calmo.data.generate_dynamic_instances import generate_instance
from src.ml_calmo.models.lstm_demand import TinyLSTM
from src.ml_calmo.models.cnn_traffic import TinyCNN
from src.ml_calmo.models.dqn_agent import DQNAgent
from src.ml_calmo.control.queue_controller import QueueController
from src.ml_calmo.routing.environment import RoutingEnv

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--save_path", type=str, default="outputs/dqn_policy.pth")
    args = ap.parse_args()

    cfg = yaml.safe_load(open("config.yaml"))
    Path("outputs").mkdir(exist_ok=True)

    env = RoutingEnv(
        num_vehicles=cfg["num_vehicles"],
        instance=generate_instance(
            n_customers=cfg["num_customers"],
            priority_prob=cfg["priority_prob"],
            episode_minutes=cfg["episode_length_minutes"],
            time_step=cfg["time_step_minutes"],
            seed=cfg["seed"]
        ),
        window_minutes=cfg["window_minutes"],
        time_step=cfg["time_step_minutes"],
        queue_controller=QueueController(epsilon=cfg["stability_epsilon"]),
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

    lstm = TinyLSTM(input_size=1, hidden_size=cfg["lstm_hidden"], num_layers=cfg["lstm_layers"])
    cnn = TinyCNN(in_channels=1, channels=cfg["cnn_channels"])

    for ep in trange(args.episodes, desc="Training"):
        agent.episode = ep + 1
        s = env.reset()
        done = False
        while not done:
            a = agent.act(s, train=True)
            ns, r, done, info = env.step(a, lstm=lstm, cnn=cnn)
            agent.push(s, a, r, ns, float(done))
            s = ns
            agent.update()
        if (ep+1) % agent.target_update == 0:
            agent.hard_update()

    import torch
    torch.save(agent.q.state_dict(), args.save_path)
    print(f"Saved trained policy to {args.save_path}")

if __name__ == "__main__":
    main()
