"""
Thermal Objects Module
Defines various thermal objects with realistic heat signatures
"""

import numpy as np
import cv2
from typing import Tuple, Optional
from scipy.ndimage import gaussian_filter
from abc import ABC, abstractmethod


class ThermalObject(ABC):
    """Abstract base class for thermal objects"""

    def __init__(self,
                 temperature: float,
                 position: Tuple[int, int],
                 size: Tuple[int, int],
                 object_id: Optional[int] = None):
        """
        Initialize thermal object

        Args:
            temperature: Core temperature in Celsius
            position: (x, y) position in frame
            size: (width, height) of object
            object_id: Unique identifier for tracking
        """
        self.temperature = temperature
        self.position = list(position)  # Make mutable for motion
        self.size = size
        self.object_id = object_id if object_id is not None else id(self)
        self.velocity = [np.random.randn() * 0.5, np.random.randn() * 0.5]

    @abstractmethod
    def generate_heat_signature(self, frame_size: Tuple[int, int]) -> np.ndarray:
        """Generate the heat signature mask for this object"""
        pass

    def update_position(self, dx: float, dy: float):
        """Update object position"""
        self.position[0] += dx
        self.position[1] += dy

    def update_temperature(self, delta: float):
        """Update object temperature"""
        self.temperature += delta


class HumanSilhouette(ThermalObject):
    """Human-shaped thermal object with realistic heat distribution"""

    def generate_heat_signature(self, frame_size: Tuple[int, int]) -> np.ndarray:
        """
        Generate human heat signature with body part temperature variations

        Returns:
            Heat signature mask with temperature weights
        """
        height, width = frame_size
        mask = np.zeros((height, width), dtype=np.float32)

        # Simplified human proportions
        x, y = int(self.position[0]), int(self.position[1])
        w, h = self.size

        # Head (warmer - face temperature ~36°C)
        head_radius = int(h * 0.15)
        head_y = y - int(h * 0.35)
        cv2.circle(mask, (x, head_y), head_radius, 1.0, -1)

        # Torso (warm - core body temperature ~35°C)
        torso_height = int(h * 0.4)
        torso_width = int(w * 0.7)
        torso_top = head_y + head_radius
        cv2.ellipse(mask, (x, torso_top + torso_height // 2),
                   (torso_width // 2, torso_height // 2), 0, 0, 360, 0.95, -1)

        # Arms (cooler - peripheral temperature ~33°C)
        arm_width = int(w * 0.15)
        arm_height = int(h * 0.35)
        # Left arm
        cv2.ellipse(mask, (x - torso_width // 2 - arm_width // 2, torso_top + arm_height // 2),
                   (arm_width // 2, arm_height // 2), 15, 0, 360, 0.85, -1)
        # Right arm
        cv2.ellipse(mask, (x + torso_width // 2 + arm_width // 2, torso_top + arm_height // 2),
                   (arm_width // 2, arm_height // 2), -15, 0, 360, 0.85, -1)

        # Legs (cooler - ~32°C)
        leg_width = int(w * 0.2)
        leg_height = int(h * 0.35)
        leg_top = torso_top + torso_height
        # Left leg
        cv2.ellipse(mask, (x - leg_width // 2, leg_top + leg_height // 2),
                   (leg_width // 2, leg_height // 2), 0, 0, 360, 0.8, -1)
        # Right leg
        cv2.ellipse(mask, (x + leg_width // 2, leg_top + leg_height // 2),
                   (leg_width // 2, leg_height // 2), 0, 0, 360, 0.8, -1)

        # Apply Gaussian blur for realistic heat diffusion
        mask = gaussian_filter(mask, sigma=3)

        # Clip to frame boundaries
        mask = np.clip(mask, 0, 1)

        return mask


class EquipmentShape(ThermalObject):
    """Equipment/machinery thermal object with hot spots"""

    def generate_heat_signature(self, frame_size: Tuple[int, int]) -> np.ndarray:
        """
        Generate equipment heat signature with hot operational areas

        Returns:
            Heat signature mask with temperature weights
        """
        height, width = frame_size
        mask = np.zeros((height, width), dtype=np.float32)

        x, y = int(self.position[0]), int(self.position[1])
        w, h = self.size

        # Main body (moderate temperature)
        body_rect = (x - w // 2, y - h // 2, w, h)
        cv2.rectangle(mask, (body_rect[0], body_rect[1]),
                     (body_rect[0] + body_rect[2], body_rect[1] + body_rect[3]),
                     0.7, -1)

        # Add hot spots (engine, exhaust, etc.)
        num_hotspots = np.random.randint(2, 4)
        for _ in range(num_hotspots):
            hs_x = x + np.random.randint(-w // 3, w // 3)
            hs_y = y + np.random.randint(-h // 3, h // 3)
            hs_radius = np.random.randint(w // 8, w // 4)
            cv2.circle(mask, (hs_x, hs_y), hs_radius, 1.0, -1)

        # Add cooling vents (cooler areas)
        num_vents = np.random.randint(1, 3)
        for _ in range(num_vents):
            vent_x = x + np.random.randint(-w // 3, w // 3)
            vent_y = y + np.random.randint(-h // 3, h // 3)
            vent_w = np.random.randint(w // 6, w // 4)
            vent_h = np.random.randint(h // 10, h // 6)
            cv2.rectangle(mask, (vent_x - vent_w // 2, vent_y - vent_h // 2),
                         (vent_x + vent_w // 2, vent_y + vent_h // 2), 0.5, -1)

        # Apply thermal diffusion
        mask = gaussian_filter(mask, sigma=2.5)
        mask = np.clip(mask, 0, 1)

        return mask


class BlobShape(ThermalObject):
    """Abstract blob-shaped thermal object with organic heat distribution"""

    def generate_heat_signature(self, frame_size: Tuple[int, int]) -> np.ndarray:
        """
        Generate blob heat signature with organic shape

        Returns:
            Heat signature mask with temperature weights
        """
        height, width = frame_size
        mask = np.zeros((height, width), dtype=np.float32)

        x, y = int(self.position[0]), int(self.position[1])
        w, h = self.size

        # Create irregular blob using multiple overlapping ellipses
        num_ellipses = np.random.randint(3, 6)
        for i in range(num_ellipses):
            # Random offset from center
            offset_x = np.random.randint(-w // 4, w // 4)
            offset_y = np.random.randint(-h // 4, h // 4)

            # Random size variation
            ellipse_w = np.random.randint(w // 2, w)
            ellipse_h = np.random.randint(h // 2, h)

            # Random rotation
            angle = np.random.randint(0, 180)

            # Temperature variation within blob
            temp_weight = 0.7 + np.random.random() * 0.3

            cv2.ellipse(mask, (x + offset_x, y + offset_y),
                       (ellipse_w // 2, ellipse_h // 2),
                       angle, 0, 360, temp_weight, -1)

        # Apply strong Gaussian blur for organic appearance
        mask = gaussian_filter(mask, sigma=4)

        # Add internal temperature variations
        noise = np.random.normal(0, 0.1, mask.shape)
        mask = mask + noise * mask  # Noise proportional to heat

        mask = np.clip(mask, 0, 1)

        return mask


class VehicleShape(ThermalObject):
    """Vehicle-shaped thermal object with engine heat signature"""

    def generate_heat_signature(self, frame_size: Tuple[int, int]) -> np.ndarray:
        """
        Generate vehicle heat signature with engine and exhaust heat

        Returns:
            Heat signature mask with temperature weights
        """
        height, width = frame_size
        mask = np.zeros((height, width), dtype=np.float32)

        x, y = int(self.position[0]), int(self.position[1])
        w, h = self.size

        # Main body (moderate temperature from cabin)
        body_rect = (x - w // 2, y - h // 3, w, int(h * 0.6))
        cv2.rectangle(mask, (body_rect[0], body_rect[1]),
                     (body_rect[0] + body_rect[2], body_rect[1] + body_rect[3]),
                     0.6, -1)

        # Engine compartment (hot)
        engine_x = x + int(w * 0.3)  # Front engine
        engine_y = y
        engine_w = int(w * 0.3)
        engine_h = int(h * 0.4)
        cv2.ellipse(mask, (engine_x, engine_y),
                   (engine_w // 2, engine_h // 2), 0, 0, 360, 0.95, -1)

        # Exhaust pipe (very hot)
        exhaust_x = x - int(w * 0.4)
        exhaust_y = y + int(h * 0.2)
        cv2.circle(mask, (exhaust_x, exhaust_y), int(w * 0.05), 1.0, -1)

        # Tires (warm from friction)
        tire_positions = [
            (x - int(w * 0.3), y + int(h * 0.3)),
            (x + int(w * 0.3), y + int(h * 0.3))
        ]
        for tire_x, tire_y in tire_positions:
            cv2.circle(mask, (tire_x, tire_y), int(w * 0.08), 0.7, -1)

        # Apply thermal diffusion
        mask = gaussian_filter(mask, sigma=2)
        mask = np.clip(mask, 0, 1)

        return mask


def create_random_object(frame_size: Tuple[int, int],
                        temp_range: Tuple[float, float] = (30, 40)) -> ThermalObject:
    """
    Create a random thermal object

    Args:
        frame_size: (width, height) of the frame
        temp_range: Temperature range for objects

    Returns:
        Random ThermalObject instance
    """
    width, height = frame_size

    # Random object type
    object_types = [HumanSilhouette, EquipmentShape, BlobShape, VehicleShape]
    ObjectClass = np.random.choice(object_types)

    # Random temperature
    temperature = np.random.uniform(temp_range[0], temp_range[1])

    # Random position (avoid edges)
    x = np.random.randint(width // 4, 3 * width // 4)
    y = np.random.randint(height // 4, 3 * height // 4)

    # Random size
    if ObjectClass == HumanSilhouette:
        # Human proportions
        w = np.random.randint(30, 50)
        h = int(w * 2.2)  # Human height/width ratio
    else:
        w = np.random.randint(40, 80)
        h = np.random.randint(40, 80)

    return ObjectClass(temperature=temperature,
                      position=(x, y),
                      size=(w, h))