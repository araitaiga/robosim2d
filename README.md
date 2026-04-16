# robosim2d

A lightweight 2D robot simulator for machine learning research. Provides differential-drive and Ackermann kinematics, vectorized 2D LiDAR ray casting, and collision detection with minimal dependencies.

## Features

- **Two kinematics models**: Differential drive (`diff`) and Ackermann/bicycle (`acker`)
- **Vectorized 2D LiDAR**: Fast ray casting using NumPy broadcasting (ray-segment + ray-circle intersection)
- **Three obstacle shapes**: `rectangle`, `circle`, `linestring`
- **YAML configuration**: Separate robot and world config files (IR-SIM compatible schema)
- **Optional visualization**: Real-time matplotlib rendering
- **Minimal dependencies**: Core requires only NumPy + PyYAML

## Installation

```bash
pip install -e .            # core only (numpy + pyyaml)
pip install -e ".[viz]"     # with matplotlib visualization
pip install -e ".[dev]"     # with pytest
```

## Quick Start

### From YAML files

```python
import numpy as np
import robosim2d

sim = robosim2d.make(
    robot_file="robot.yaml",
    world_file="world.yaml",
    dt=0.1,
    collision_mode="stop",
)

scan = sim.reset()
for _ in range(1000):
    control = np.array([1.0, 0.3])  # [v, omega] for diff, [speed, steering] for acker
    scan, collision, info = sim.step(control)
    if collision:
        break
```

### Programmatic construction

```python
import numpy as np
from robosim2d import DiffDriveKinematics, Robot, World, Lidar2D, Simulator, RectangleObstacle

kinematics = DiffDriveKinematics()
lidar = Lidar2D(num_rays=1081, max_range=30.0)
robot = Robot(
    kinematics=kinematics,
    state=np.array([5.0, 5.0, 0.0]),
    vel_max=np.array([3.0, 1.5708]),
    shape_name="circle",
    shape_params={"radius": 0.3},
    sensors=[lidar],
)

world = World(width=50.0, height=50.0)
world.add_obstacle(RectangleObstacle(x=25.0, y=25.0, length=6.0, width=6.0))

sim = Simulator(world=world, robot=robot, dt=0.1)
scan = sim.reset()
scan, collision, info = sim.step(np.array([1.0, 0.0]))
```

### Visualization

```python
from robosim2d.viz import RealtimeVisualizer

viz = RealtimeVisualizer(sim)
viz.setup()
viz.render()
```

## YAML Configuration

Robot and world parameters are defined in separate YAML files.

### robot.yaml

```yaml
# Differential drive
kinematics: {name: 'diff'}
shape: {name: 'circle', radius: 0.3}
state: [5.0, 5.0, 0.0]          # [x, y, theta]
vel_max: [3.0, 1.5708]           # [max_linear, max_angular]
sensors:
  - type: 'lidar2d'
    range_min: 0.1
    range_max: 30.0
    angle_range: 6.28318          # 2*pi (360 degrees)
    number: 1081
    noise: false
```

```yaml
# Ackermann
kinematics: {name: 'acker'}
shape: {name: 'rectangle', length: 4.0, width: 1.8, wheelbase: 2.5}
state: [10.0, 50.0, 0.0, 0.0]   # [x, y, theta, steer]
vel_max: [10.0, 0.7854]          # [max_speed, max_steering]
sensors:
  - type: 'lidar2d'
    range_min: 0.1
    range_max: 30.0
    angle_range: 6.28318
    number: 1081
    noise: false
```

### world.yaml

```yaml
world:
  height: 60.0
  width: 100.0

obstacle:
  - shape: {name: 'rectangle', length: 60.0, width: 20.0}
    state: [50.0, 30.0, 0]       # [x, y, angle]

  - shape: {name: 'circle', radius: 1.0}
    state: [5, 5, 0]

  - shape: {name: 'linestring', vertices: [[0, 0], [100, 0], [100, 60], [0, 60], [0, 0]]}
    state: [0, 0, 0]             # [offset_x, offset_y, rotation]

# Optional: dynamic obstacles (library extension)
dynamic_obstacle:
  - shape: {name: 'rectangle', length: 2.0, width: 2.0}
    state: [15.0, 10.0, 0]
    velocity: {vx: 3.0, vy: 0.0}
    bounds: {x_min: 10.0, x_max: 40.0}
```

## API Reference

### Factory

| Function | Description |
|---|---|
| `robosim2d.make(robot_file, world_file, *, dt, collision_mode)` | Create a `Simulator` from YAML files |
| `robosim2d.load_robot(filepath)` | Load a `Robot` from YAML |
| `robosim2d.load_world(filepath)` | Load a `World` from YAML |

### Simulator

| Method | Description |
|---|---|
| `sim.step(control)` | Advance one step. Returns `(lidar_scan, collision, info)` |
| `sim.reset(state=None)` | Reset to initial state. Returns `lidar_scan` |
| `sim.get_lidar_scan()` | Get LiDAR scan at current position |
| `sim.start_recording()` / `sim.stop_recording()` | Record simulation steps |
| `sim.robot` | Access the `Robot` object |
| `sim.time` | Current simulation time |

### Kinematics

| Model | State | Control | Dynamics |
|---|---|---|---|
| `DiffDriveKinematics` | `[x, y, theta]` | `[v, omega]` | dx=v*cos(theta), dy=v*sin(theta), dtheta=omega |
| `AckermannKinematics(wheelbase)` | `[x, y, theta, steer]` | `[speed, steering]` | dx=v*cos(theta), dy=v*sin(theta), dtheta=v/L*tan(steer) |

### Obstacle Shapes

| Shape | YAML Parameters | Collision | LiDAR |
|---|---|---|---|
| `rectangle` | `length`, `width` | Circle-vs-rotated-rect | 4 edge segments |
| `circle` | `radius` | Circle-vs-circle | Ray-circle intersection |
| `linestring` | `vertices` | Circle-vs-segments | Edge segments |

## Package Structure

```
src/robosim2d/
  core/
    kinematics.py     # DiffDriveKinematics, AckermannKinematics
    obstacle.py        # RectangleObstacle, CircleObstacle, LinestringObstacle, DynamicObstacle
    world.py           # World (boundary walls + obstacles + collision)
    lidar.py           # Lidar2D (vectorized ray-segment + ray-circle)
    robot.py           # Robot, RobotState
    simulator.py       # Simulator, SimulationStep, SimulationRecord
  config/
    loader.py          # YAML loading (load_robot, load_world, load)
  viz/
    renderer.py        # RealtimeVisualizer (matplotlib, optional)
```

## License

MIT
