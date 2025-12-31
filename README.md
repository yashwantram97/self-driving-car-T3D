# 🚗 NeuralNav: Self-Driving Car with TD3

A self-driving car simulation using **TD3 (Twin Delayed Deep Deterministic Policy Gradient)** reinforcement learning with a beautiful PyQt6 interface. Watch the car learn to navigate through custom maps and reach multiple waypoints!

## 🎥 Demo Video

[![NeuralNav Demo](https://img.youtube.com/vi/kZXFHiMb4nE/maxresdefault.jpg)](https://www.youtube.com/watch?v=kZXFHiMb4nE)

**[Watch the full demo on YouTube →](https://www.youtube.com/watch?v=kZXFHiMb4nE)**

## ✨ Features

### 🧠 Reinforcement Learning
- **TD3 Algorithm**: State-of-the-art continuous control with twin critics and delayed policy updates
- **Experience Replay**: 100K buffer for efficient learning
- **Exploration Noise**: Adaptive Gaussian noise that decreases over time
- **Soft Target Updates**: Polyak averaging (τ=0.01) for stable training

### 🎯 Multi-Target Navigation
- Support for sequential waypoint navigation
- Visual target indicators with unique colors
- Automatic target switching upon reaching each waypoint
- Track completion progress

### 🔬 7-Sensor System
- Forward-facing sensors at: -45°, -30°, -15°, 0°, 15°, 30°, 45°
- Real-time visual feedback (Green = Road, Red = Obstacle)
- Animated pulsing effect for sensor visualization

### 📊 Real-Time Analytics
- Live reward chart with raw scores
- 10-episode moving average overlay
- Exploration noise tracking
- Replay buffer statistics
- Console logging with color-coded events

### 🎨 Beautiful UI
- Nordic-themed dark interface
- Smooth animations and transitions
- Interactive map setup
- Load custom maps (PNG/JPG)

## 🚀 Installation

### Prerequisites
- Python 3.8+
- PyTorch (with MPS support for Mac M1/M2 or CUDA for NVIDIA GPUs)

### Setup

1. **Clone the repository**
```bash
git clone <repository-url>
cd self-driving-car-T3D
```

2. **Install dependencies**

Using `uv` (recommended):
```bash
uv sync
```

Or using pip:
```bash
pip install torch torchvision PyQt6 numpy
```

3. **Run the application**
```bash
python citymap.py
```

## 🎮 Usage

### Getting Started

1. **Load a Map** (optional)
   - Click "📂 LOAD MAP" to use a custom map
   - Or use the default circular track

2. **Set Starting Position**
   - Click anywhere on the white road area to place the car

3. **Add Target Waypoints**
   - Left-click to add targets (you can add multiple)
   - Each target gets a unique color and number
   - Right-click when you're done setting targets

4. **Start Training**
   - Press **SPACE** or click "▶ START"
   - Watch the car learn in real-time!

### Controls

| Key/Button | Action |
|------------|--------|
| **SPACE** | Start/Pause training |
| **▶ START** | Begin training |
| **⏸ PAUSE** | Pause simulation |
| **↺ RESET ALL** | Clear everything and start over |
| **📂 LOAD MAP** | Load custom map image |

### Creating Custom Maps

Maps should be:
- PNG or JPEG format
- White areas = drivable road
- Dark areas = obstacles/walls
- The car detects road vs. obstacle based on pixel brightness

## 🔧 Technical Details

### Neural Network Architecture

**Actor Network** (Policy):
```
Input (9) → FC(400) → ReLU → FC(300) → ReLU → FC(1) → Tanh
```
- Input: 7 sensors + angle to target + distance to target
- Output: Continuous steering angle [-1, 1]

**Critic Networks** (Twin Q-Networks):
```
Input (State+Action) → FC(400) → ReLU → FC(300) → ReLU → FC(1)
```
- Two independent critics to reduce overestimation bias
- Takes state-action pairs as input

### Hyperparameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| **Batch Size** | 512 | Training batch size |
| **Gamma (γ)** | 0.98 | Discount factor |
| **Learning Rate** | 0.001 | Optimizer learning rate |
| **Tau (τ)** | 0.01 | Soft update coefficient |
| **Policy Noise** | 0.2 | Target policy smoothing |
| **Noise Clip** | 0.5 | Range to clip noise |
| **Policy Frequency** | 2 | Delayed policy updates |
| **Exploration Noise** | 0.2 → 0.01 | Decaying exploration |
| **Start Timesteps** | 1000 | Random action warmup |

### Reward Structure

| Event | Reward | Description |
|-------|--------|-------------|
| **Crash** | -100 | Car drives off road |
| **Target Reached** | +100 | Reaches waypoint |
| **Forward Progress** | 0-20 | Based on center sensor reading |
| **Distance Penalty** | -10 | Moving away from target |
| **Time Step** | -0.1 | Small penalty per step |

### State Space (9 dimensions)
1-7. **Sensor readings** [0, 1] - Normalized brightness at each sensor
8. **Angle to target** [-1, 1] - Normalized angle difference
9. **Distance to target** [0, 1] - Normalized distance

### Action Space (1 dimension)
- **Steering angle** [-1, 1] - Continuous rotation (scaled to ±30°)

## 📈 Training Features

### Crash Recovery System
- Tracks consecutive crashes
- After 2+ consecutive crashes, resets to starting position
- Helps the agent escape local minima

### Adaptive Exploration
- Starts with 20% Gaussian noise
- Decays by 0.1% per training step
- Minimum noise: 1%

### Experience Replay
- Circular buffer with 100K capacity
- Uniform random sampling
- Prevents correlation in training data

## 🛠️ Configuration

Edit these constants in `citymap.py` to customize behavior:

```python
# Physics
CAR_WIDTH = 14        # Car width in pixels
CAR_HEIGHT = 8        # Car height in pixels
SENSOR_DIST = 16      # Sensor range
SPEED = 2             # Movement speed
SHARP_TURN = 30       # Max turning angle

# RL Parameters
BATCH_SIZE = 512      # Training batch size
GAMMA = 0.98          # Discount factor
LR = 0.001            # Learning rate
TAU = 0.01            # Soft update rate
```

## 🎯 Tips for Best Results

1. **Map Design**: Create maps with clear roads and obstacles
2. **Target Placement**: Start with 2-3 targets, increase complexity gradually
3. **Initial Exploration**: Let it run for 1000+ steps before expecting good behavior
4. **Consecutive Crashes**: If the agent keeps crashing, try:
   - Simplifying the map
   - Increasing exploration noise
   - Adjusting reward structure

## 📦 Project Structure

```
self-driving-car-T3D/
├── citymap.py          # Main application
├── pyproject.toml      # UV project configuration
├── uv.lock            # Dependency lock file
├── city_map_2.jpeg    # Default map (generated if missing)
└── README.md          # This file
```

## 🧪 Technologies Used

- **PyTorch**: Deep learning framework
- **PyQt6**: GUI framework
- **NumPy**: Numerical computations
- **TD3**: Twin Delayed DDPG algorithm

## 🎓 Learning Resources

This project implements the **TD3 algorithm** from the paper:
> **"Addressing Function Approximation Error in Actor-Critic Methods"**  
> Scott Fujimoto, Herke van Hoof, David Meger (2018)

Key concepts:
- Continuous action spaces
- Actor-Critic architecture
- Experience replay
- Target networks
- Policy smoothing

## 📝 License

This project is part of ERA (Extensive and Rigorous AI) Session 17.

## 🤝 Contributing

Feel free to open issues or submit pull requests!

## 🌟 Acknowledgments

- TD3 algorithm by Fujimoto et al.
- PyQt6 for the amazing GUI framework
- Nordic color palette for the beautiful theme

---

**Happy Learning! 🚗💨**

