"""
Motion Controller Module
Handles object motion trajectories and temporal variations
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from enum import Enum


class MotionType(Enum):
    """Enumeration of motion types"""
    LINEAR = "linear"
    SINUSOIDAL = "sinusoidal"
    CIRCULAR = "circular"
    RANDOM_WALK = "random_walk"
    FIGURE_EIGHT = "figure_eight"
    STATIONARY = "stationary"


class MotionController:
    """Controls object motion and temporal variations"""

    def __init__(self, frame_size: Tuple[int, int], num_frames: int):
        """
        Initialize motion controller

        Args:
            frame_size: (width, height) of frames
            num_frames: Total number of frames
        """
        self.frame_size = frame_size
        self.num_frames = num_frames
        self.trajectories = {}
        self.temperature_profiles = {}
        self.initial_positions = {}
        self.initial_temperatures = {}

    def add_object_motion(self, object_id: int,
                         initial_position: Tuple[float, float],
                         motion_type: MotionType = MotionType.LINEAR,
                         velocity: Optional[Tuple[float, float]] = None,
                         amplitude: Optional[Tuple[float, float]] = None):
        """
        Add motion trajectory for an object

        Args:
            object_id: Unique object identifier
            initial_position: Starting (x, y) position
            motion_type: Type of motion pattern
            velocity: Velocity vector for linear motion
            amplitude: Amplitude for oscillatory motions
        """
        self.initial_positions[object_id] = initial_position

        # Generate trajectory based on motion type
        if motion_type == MotionType.LINEAR:
            trajectory = self._generate_linear_motion(initial_position, velocity)
        elif motion_type == MotionType.SINUSOIDAL:
            trajectory = self._generate_sinusoidal_motion(initial_position, amplitude)
        elif motion_type == MotionType.CIRCULAR:
            trajectory = self._generate_circular_motion(initial_position, amplitude)
        elif motion_type == MotionType.RANDOM_WALK:
            trajectory = self._generate_random_walk(initial_position)
        elif motion_type == MotionType.FIGURE_EIGHT:
            trajectory = self._generate_figure_eight(initial_position, amplitude)
        else:  # STATIONARY
            trajectory = self._generate_stationary(initial_position)

        self.trajectories[object_id] = trajectory

    def add_temperature_variation(self, object_id: int,
                                 base_temperature: float,
                                 variation_type: str = "periodic",
                                 amplitude: float = 2.0):
        """
        Add temperature variation profile for an object

        Args:
            object_id: Unique object identifier
            base_temperature: Base temperature in Celsius
            variation_type: Type of temperature variation
            amplitude: Temperature variation amplitude
        """
        self.initial_temperatures[object_id] = base_temperature

        if variation_type == "periodic":
            profile = self._generate_periodic_temperature(base_temperature, amplitude)
        elif variation_type == "random":
            profile = self._generate_random_temperature(base_temperature, amplitude)
        elif variation_type == "cooling":
            profile = self._generate_cooling_temperature(base_temperature, amplitude)
        elif variation_type == "warming":
            profile = self._generate_warming_temperature(base_temperature, amplitude)
        else:  # constant
            profile = np.full(self.num_frames, base_temperature)

        self.temperature_profiles[object_id] = profile

    def get_position(self, object_id: int, frame_idx: int) -> Tuple[float, float]:
        """
        Get object position at specific frame

        Args:
            object_id: Object identifier
            frame_idx: Frame index

        Returns:
            (x, y) position
        """
        if object_id not in self.trajectories:
            raise ValueError(f"No trajectory defined for object {object_id}")

        trajectory = self.trajectories[object_id]
        frame_idx = min(frame_idx, len(trajectory) - 1)

        return trajectory[frame_idx]

    def get_temperature(self, object_id: int, frame_idx: int) -> float:
        """
        Get object temperature at specific frame

        Args:
            object_id: Object identifier
            frame_idx: Frame index

        Returns:
            Temperature in Celsius
        """
        if object_id not in self.temperature_profiles:
            # Return initial temperature if no profile defined
            return self.initial_temperatures.get(object_id, 35.0)

        profile = self.temperature_profiles[object_id]
        frame_idx = min(frame_idx, len(profile) - 1)

        return profile[frame_idx]

    def _generate_linear_motion(self, start_pos: Tuple[float, float],
                               velocity: Optional[Tuple[float, float]]) -> List[Tuple[float, float]]:
        """Generate linear motion trajectory"""
        x0, y0 = start_pos

        if velocity is None:
            # Random velocity
            vx = np.random.uniform(-2, 2)
            vy = np.random.uniform(-2, 2)
        else:
            vx, vy = velocity

        trajectory = []
        for t in range(self.num_frames):
            x = x0 + vx * t
            y = y0 + vy * t

            # Bounce off walls
            if x < 0 or x >= self.frame_size[0]:
                vx = -vx
                x = np.clip(x, 0, self.frame_size[0] - 1)
            if y < 0 or y >= self.frame_size[1]:
                vy = -vy
                y = np.clip(y, 0, self.frame_size[1] - 1)

            trajectory.append((x, y))

        return trajectory

    def _generate_sinusoidal_motion(self, start_pos: Tuple[float, float],
                                   amplitude: Optional[Tuple[float, float]]) -> List[Tuple[float, float]]:
        """Generate sinusoidal motion trajectory"""
        x0, y0 = start_pos

        if amplitude is None:
            ax = np.random.uniform(20, 50)
            ay = np.random.uniform(20, 50)
        else:
            ax, ay = amplitude

        trajectory = []
        frequency = 2 * np.pi / self.num_frames  # One complete cycle

        for t in range(self.num_frames):
            x = x0 + ax * np.sin(frequency * t)
            y = y0 + ay * np.cos(frequency * t * 0.5)  # Different frequency for Lissajous pattern

            x = np.clip(x, 0, self.frame_size[0] - 1)
            y = np.clip(y, 0, self.frame_size[1] - 1)

            trajectory.append((x, y))

        return trajectory

    def _generate_circular_motion(self, center: Tuple[float, float],
                                 radius: Optional[Tuple[float, float]]) -> List[Tuple[float, float]]:
        """Generate circular motion trajectory"""
        cx, cy = center

        if radius is None:
            r = np.random.uniform(30, 60)
        else:
            r = radius[0] if isinstance(radius, tuple) else radius

        trajectory = []
        angle_step = 2 * np.pi / self.num_frames

        for t in range(self.num_frames):
            angle = angle_step * t
            x = cx + r * np.cos(angle)
            y = cy + r * np.sin(angle)

            x = np.clip(x, 0, self.frame_size[0] - 1)
            y = np.clip(y, 0, self.frame_size[1] - 1)

            trajectory.append((x, y))

        return trajectory

    def _generate_random_walk(self, start_pos: Tuple[float, float]) -> List[Tuple[float, float]]:
        """Generate random walk trajectory"""
        x, y = start_pos
        trajectory = [(x, y)]

        step_size = 5
        momentum_x, momentum_y = 0, 0
        momentum_decay = 0.9

        for _ in range(1, self.num_frames):
            # Add momentum for smoother motion
            dx = np.random.randn() * step_size + momentum_x
            dy = np.random.randn() * step_size + momentum_y

            momentum_x = momentum_decay * dx
            momentum_y = momentum_decay * dy

            x = np.clip(x + dx, 0, self.frame_size[0] - 1)
            y = np.clip(y + dy, 0, self.frame_size[1] - 1)

            trajectory.append((x, y))

        return trajectory

    def _generate_figure_eight(self, center: Tuple[float, float],
                              amplitude: Optional[Tuple[float, float]]) -> List[Tuple[float, float]]:
        """Generate figure-eight motion trajectory"""
        cx, cy = center

        if amplitude is None:
            ax = np.random.uniform(40, 60)
            ay = np.random.uniform(20, 40)
        else:
            ax, ay = amplitude

        trajectory = []
        angle_step = 4 * np.pi / self.num_frames  # Two loops

        for t in range(self.num_frames):
            angle = angle_step * t
            x = cx + ax * np.sin(angle)
            y = cy + ay * np.sin(angle * 2)  # Double frequency for figure-eight

            x = np.clip(x, 0, self.frame_size[0] - 1)
            y = np.clip(y, 0, self.frame_size[1] - 1)

            trajectory.append((x, y))

        return trajectory

    def _generate_stationary(self, position: Tuple[float, float]) -> List[Tuple[float, float]]:
        """Generate stationary trajectory (no motion)"""
        return [position] * self.num_frames

    def _generate_periodic_temperature(self, base_temp: float, amplitude: float) -> np.ndarray:
        """Generate periodic temperature variation (breathing, heartbeat)"""
        t = np.linspace(0, 4 * np.pi, self.num_frames)  # 2 complete cycles

        # Combine multiple frequencies for realistic variation
        variation = amplitude * (0.6 * np.sin(t) + 0.3 * np.sin(3 * t) + 0.1 * np.sin(5 * t))

        return base_temp + variation

    def _generate_random_temperature(self, base_temp: float, amplitude: float) -> np.ndarray:
        """Generate random temperature fluctuations"""
        # Use smoothed random walk
        random_walk = np.cumsum(np.random.randn(self.num_frames) * 0.1)
        random_walk = random_walk - np.mean(random_walk)  # Center around zero

        # Smooth the random walk
        from scipy.ndimage import gaussian_filter1d
        smoothed = gaussian_filter1d(random_walk, sigma=2)

        # Scale to amplitude
        variation = amplitude * smoothed / np.max(np.abs(smoothed))

        return base_temp + variation

    def _generate_cooling_temperature(self, start_temp: float, cooling_rate: float) -> np.ndarray:
        """Generate cooling temperature profile"""
        # Exponential decay
        t = np.arange(self.num_frames)
        ambient_temp = 22.0  # Room temperature

        temperature = ambient_temp + (start_temp - ambient_temp) * np.exp(-cooling_rate * t / self.num_frames)

        return temperature

    def _generate_warming_temperature(self, start_temp: float, warming_rate: float) -> np.ndarray:
        """Generate warming temperature profile"""
        # Exponential approach to maximum
        t = np.arange(self.num_frames)
        max_temp = start_temp + warming_rate * 10  # Maximum temperature

        temperature = max_temp - (max_temp - start_temp) * np.exp(-warming_rate * t / self.num_frames)

        return temperature

    def apply_global_effects(self, frame_idx: int) -> Dict[str, float]:
        """
        Get global environmental effects for current frame

        Args:
            frame_idx: Frame index

        Returns:
            Dictionary of global parameters
        """
        # Simulate day/night cycle
        time_of_day = (frame_idx / self.num_frames) * 24  # Map to 24 hours
        ambient_temp_variation = 5 * np.sin(2 * np.pi * time_of_day / 24 - np.pi/2)

        # Simulate changing atmospheric conditions
        humidity = 0.5 + 0.3 * np.sin(2 * np.pi * frame_idx / (self.num_frames * 0.7))

        # Wind effect (affects heat dissipation)
        wind_speed = np.abs(np.sin(2 * np.pi * frame_idx / (self.num_frames * 0.3))) * 10

        return {
            "ambient_temp_offset": ambient_temp_variation,
            "humidity": np.clip(humidity, 0.2, 0.9),
            "wind_speed": wind_speed
        }