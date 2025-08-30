# ML-CALMO: Machine Learning-Enhanced Cloud-Assisted Last-Mile Delivery Optimization

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Overview

Implementation of the ML-CALMO framework for last-mile delivery optimization, integrating machine learning (LSTM, CNN, DQN) with queueing theory for stable and efficient delivery operations.

**Paper**: Machine Learning-Enhanced Cloud-Assisted Last-Mile Delivery Optimization with Priority Management Based on Queueing Theory

## Key Features

- **LSTM Demand Prediction**: Forecasts arrival rates for priority and regular orders
- **CNN Traffic Analysis**: Predicts travel times from spatiotemporal traffic data
- **DQN Route Optimization**: Deep reinforcement learning for dynamic routing
- **Queueing Theory Controller**: Ensures system stability with theoretical guarantees
- **Priority Order Management**: Handles preemptive priority orders

## Performance Results

| Metric | Improvement | 95% CI |
|--------|------------|--------|
| Delivery Time Reduction | 28.3% | [26.1%, 30.5%] |
| Service Efficiency Gain | 22.1% | [19.8%, 24.4%] |
| Service Success Rate | 89.7% | - |
| Priority Order Success | 93.1% | - |

## Installation

### Prerequisites
- Python 3.9+
- CUDA 11.7+ (for GPU support)
- 16GB+ RAM recommended

### Setup

```bash
# Clone repository
git clone https://github.com/ml-calmo/ml-calmo.git
cd ml-calmo

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Download benchmark data
python scripts/download_data.py
```

### Docker Installation (Recommended)

```bash
# Build Docker image
docker build -t ml-calmo .

# Run with GPU support
docker run --gpus all -v $(pwd)/data:/app/data -v $(pwd)/results:/app/results ml-calmo
```

## Quick Start

### 1. Generate Dynamic Scenarios

```bash
python scripts/generate_dynamic_scenarios.py \
    --static-dir data/solomon \
    --output-dir data/dynamic \
    --num-scenarios 100 \
    --seed 42
```

### 2. Train Models

```bash
# Train all components
python src/train.py \
    --config configs/default.yaml \
    --output-dir results/models

# Or train individual components
python src/models/train_lstm.py --data data/dynamic --epochs 100
python src/models/train_cnn.py --data data/traffic --epochs 50
python src/models/train_dqn.py --episodes 1000
```

### 3. Run Experiments

```bash
# Run complete ML-CALMO system
python src/run_mlcalmo.py \
    --scenario data/dynamic/test \
    --models results/models \
    --output results/experiment_1

# Evaluate performance
python scripts/evaluate.py \
    --results results/experiment_1 \
    --baselines configs/baselines.yaml
```

### 4. Reproduce Paper Results

```bash
# Run all experiments from the paper
bash scripts/reproduce_all.sh

# Generate tables and figures
python scripts/generate_tables.py --results results/all_experiments
python scripts/generate_figures.py --results results/all_experiments
```

## Repository Structure

```
ml-calmo/
├── src/
│   ├── models/              # ML models (LSTM, CNN, DQN)
│   ├── queueing/           # Queueing theory components
│   ├── optimization/       # Integrated optimizer
│   └── utils/              # Helper functions
├── data/
│   ├── solomon/            # Solomon benchmarks
│   ├── lilim/              # Li & Lim benchmarks
│   └── dynamic/            # Generated scenarios
├── configs/                # Configuration files
├── scripts/                # Utility scripts
├── experiments/            # Experiment definitions
├── results/                # Output directory
├── tests/                  # Unit tests
└── notebooks/              # Jupyter notebooks
```

## Model Architecture

### LSTM Demand Predictor
- Input: Historical order data (168 hours)
- Architecture: 2-layer LSTM with 128 hidden units
- Output: Predicted arrival rates λ_p(t), λ_c(t)

### CNN Traffic Analyzer
- Input: 20×20 traffic grid with 12 time steps
- Architecture: 3 conv layers + 2 FC layers
- Output: Travel time matrix T_ij(t)

### DQN Route Optimizer
- State: Vehicle positions, orders, traffic, utilization
- Action: Vehicle-order assignments
- Network: 3 FC layers (512, 256, 128)
- Training: Experience replay with ε-greedy exploration

## Experimental Results

### Performance Comparison

| Method | Efficiency (%) | Success Rate (%) | Delivery Time (min) |
|--------|---------------|------------------|-------------------|
| OR-Tools | 67.4 ± 2.3 | 82.1 ± 1.9 | 54.8 ± 3.1 |
| DRL-Stochastic | 73.8 ± 2.0 | 86.2 ± 1.5 | 49.7 ± 2.6 |
| Ensemble-MO | 75.4 ± 1.8 | 87.3 ± 1.4 | 47.2 ± 2.4 |
| **ML-CALMO** | **82.7 ± 1.9** | **89.7 ± 1.4** | **39.2 ± 2.1** |

### Stability Analysis

System maintains stability up to 2.2× normal load with admission control preventing overload.

## Configuration

Default configuration in `configs/default.yaml`:

```yaml
system:
  num_vehicles: 20
  capacity_range: [80, 150]
  time_window: 15  # minutes for piecewise-stationary
  stability_margin: 0.05

lstm:
  hidden_size: 128
  num_layers: 2
  sequence_length: 168
  learning_rate: 0.001

cnn:
  grid_size: 20
  time_steps: 12
  conv_channels: [32, 64, 128]
  learning_rate: 0.0001

dqn:
  hidden_layers: [512, 256, 128]
  replay_buffer: 10000
  batch_size: 256
  gamma: 0.95
  epsilon_start: 1.0
  epsilon_end: 0.01
  epsilon_decay: 0.995
```

## Testing

```bash
# Run all tests
pytest tests/

# Run specific test modules
pytest tests/test_stability.py
pytest tests/test_models.py

# Run with coverage
pytest --cov=src tests/
```

## Citation

```bibtex
@article{jiang2025mlcalmo,
  title={Machine Learning-Enhanced Cloud-Assisted Last-Mile Delivery Optimization with Priority Management Based on Queueing Theory},
  author={Jiang, Tsai Hsin and Chang, Yung Chia},
  journal={Journal Name},
  year={2025},
  volume={1},
  pages={1-30}
}
```

## License

MIT License - see [LICENSE](LICENSE) file for details.

## Contributing

We welcome contributions! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

## Contact

- Tsai Hsin Jiang - three.c@nycu.edu.tw
- Yung Chia Chang - jasmine.chang@g2.nctu.edu.tw

## Acknowledgments

- National Yang Ming Chiao Tung University
- Anonymous reviewers for valuable feedback