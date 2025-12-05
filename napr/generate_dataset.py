"""
Main script for generating synthetic infrared dataset
"""

import os
import sys
import numpy as np
import cv2
import yaml
from pathlib import Path
from tqdm import tqdm
from typing import List, Dict, Any

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from ir_generator import IRGenerator
from thermal_objects import (
    ThermalObject, HumanSilhouette, EquipmentShape,
    BlobShape, VehicleShape, create_random_object
)
from sensor_effects import SensorEffects
from motion_controller import MotionController, MotionType


class IRDatasetGenerator:
    """Main class for generating synthetic IR dataset"""

    def __init__(self, config_path: str = "config/config.yaml"):
        """
        Initialize dataset generator

        Args:
            config_path: Path to configuration file
        """
        self.config = self._load_config(config_path)
        self.output_dir = Path(self.config["output"]["directory"])
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Initialize components
        self.ir_gen = IRGenerator(
            frame_size=(self.config["frame"]["width"], self.config["frame"]["height"]),
            temp_range=(self.config["temperature"]["min_display"],
                       self.config["temperature"]["max_display"])
        )

        self.sensor = SensorEffects(
            netd=self.config["sensor"]["netd"],
            bit_depth=self.config["sensor"]["bit_depth"],
            focal_blur=self.config["sensor"]["focal_blur"]
        )

        self.motion_ctrl = MotionController(
            frame_size=(self.config["frame"]["width"], self.config["frame"]["height"]),
            num_frames=self.config["frame"]["num_frames"]
        )

        self.objects = []

    def _load_config(self, config_path: str) -> Dict[str, Any]:
        """Load configuration from file or use defaults"""
        default_config = {
            "frame": {
                "width": 256,
                "height": 256,
                "num_frames": 30
            },
            "temperature": {
                "background_min": 20,
                "background_max": 25,
                "object_min": 30,
                "object_max": 40,
                "min_display": 15,
                "max_display": 45
            },
            "objects": {
                "num_objects": 4,
                "types": ["human", "equipment", "blob", "vehicle"]
            },
            "sensor": {
                "netd": 0.05,
                "bit_depth": 12,
                "focal_blur": 1.0,
                "noise_level": 0.02,
                "bad_pixel_rate": 0.001
            },
            "motion": {
                "types": ["linear", "circular", "sinusoidal", "random_walk"],
                "max_velocity": 3.0
            },
            "output": {
                "directory": "output/frames",
                "format": "png"
            }
        }

        # Try to load config file if it exists
        config_file = Path(config_path)
        if config_file.exists():
            with open(config_file, 'r') as f:
                loaded_config = yaml.safe_load(f)
                # Merge with defaults
                for key in default_config:
                    if key in loaded_config:
                        default_config[key].update(loaded_config[key])

        return default_config

    def create_objects(self) -> List[ThermalObject]:
        """Create thermal objects based on configuration"""
        objects = []
        num_objects = self.config["objects"]["num_objects"]
        object_types = self.config["objects"]["types"]

        frame_width = self.config["frame"]["width"]
        frame_height = self.config["frame"]["height"]

        for i in range(num_objects):
            # Choose object type
            obj_type = np.random.choice(object_types)

            # Random temperature in object range
            temp = np.random.uniform(
                self.config["temperature"]["object_min"],
                self.config["temperature"]["object_max"]
            )

            # Random position (keep away from edges)
            x = np.random.randint(frame_width // 4, 3 * frame_width // 4)
            y = np.random.randint(frame_height // 4, 3 * frame_height // 4)

            # Create object based on type
            if obj_type == "human":
                w = np.random.randint(30, 45)
                h = int(w * 2.2)  # Human proportions
                obj = HumanSilhouette(
                    temperature=temp,
                    position=(x, y),
                    size=(w, h),
                    object_id=i
                )
            elif obj_type == "equipment":
                w = np.random.randint(40, 70)
                h = np.random.randint(40, 70)
                obj = EquipmentShape(
                    temperature=temp,
                    position=(x, y),
                    size=(w, h),
                    object_id=i
                )
            elif obj_type == "vehicle":
                w = np.random.randint(60, 90)
                h = np.random.randint(40, 60)
                obj = VehicleShape(
                    temperature=temp,
                    position=(x, y),
                    size=(w, h),
                    object_id=i
                )
            else:  # blob
                w = np.random.randint(35, 65)
                h = np.random.randint(35, 65)
                obj = BlobShape(
                    temperature=temp,
                    position=(x, y),
                    size=(w, h),
                    object_id=i
                )

            objects.append(obj)

            # Add motion for this object
            motion_type = np.random.choice(self.config["motion"]["types"])
            self._setup_object_motion(obj, motion_type)

        return objects

    def _setup_object_motion(self, obj: ThermalObject, motion_type: str):
        """Setup motion and temperature variation for an object"""
        # Convert string to MotionType enum
        motion_map = {
            "linear": MotionType.LINEAR,
            "circular": MotionType.CIRCULAR,
            "sinusoidal": MotionType.SINUSOIDAL,
            "random_walk": MotionType.RANDOM_WALK,
            "figure_eight": MotionType.FIGURE_EIGHT,
            "stationary": MotionType.STATIONARY
        }

        motion_enum = motion_map.get(motion_type, MotionType.LINEAR)

        # Add motion trajectory
        self.motion_ctrl.add_object_motion(
            object_id=obj.object_id,
            initial_position=tuple(obj.position),
            motion_type=motion_enum,
            velocity=(np.random.randn() * 2, np.random.randn() * 2)
        )

        # Add temperature variation
        variation_types = ["periodic", "random", "constant"]
        if isinstance(obj, HumanSilhouette):
            # Humans have periodic temperature (breathing, heartbeat)
            var_type = "periodic"
            amplitude = 1.5
        elif isinstance(obj, EquipmentShape) or isinstance(obj, VehicleShape):
            # Equipment might warm up or cool down
            var_type = np.random.choice(["warming", "cooling", "periodic"])
            amplitude = 3.0
        else:
            var_type = np.random.choice(variation_types)
            amplitude = 2.0

        self.motion_ctrl.add_temperature_variation(
            object_id=obj.object_id,
            base_temperature=obj.temperature,
            variation_type=var_type,
            amplitude=amplitude
        )

    def generate_frame(self, frame_idx: int) -> np.ndarray:
        """
        Generate a single frame

        Args:
            frame_idx: Frame index

        Returns:
            Generated IR frame as numpy array
        """
        # Get global effects for this frame
        global_effects = self.motion_ctrl.apply_global_effects(frame_idx)

        # Create background
        base_temp = np.random.uniform(
            self.config["temperature"]["background_min"],
            self.config["temperature"]["background_max"]
        )
        base_temp += global_effects["ambient_temp_offset"]

        background = self.ir_gen.create_thermal_background(
            base_temp=base_temp,
            variation=3.0,
            noise_scale=0.01
        )

        # Add atmospheric effects to background
        background = self.ir_gen.add_atmospheric_effects(
            background,
            humidity=global_effects["humidity"],
            distance=50
        )

        # Add objects to the scene
        for obj in self.objects:
            # Get current position and temperature
            x, y = self.motion_ctrl.get_position(obj.object_id, frame_idx)
            temp = self.motion_ctrl.get_temperature(obj.object_id, frame_idx)

            # Update object state
            obj.position = [x, y]
            obj.temperature = temp

            # Generate heat signature
            obj_mask = obj.generate_heat_signature(
                (self.config["frame"]["height"], self.config["frame"]["width"])
            )

            # Composite onto background
            background = self.ir_gen.composite_objects(background, obj_mask, temp)

        # Apply sensor effects
        frame = self.sensor.apply_all_effects(
            background,
            temperature_span=30.0,
            humidity=global_effects["humidity"],
            distance=100.0
        )

        # Add vignetting for lens effect
        frame = self.ir_gen.add_vignetting(frame, strength=0.2)

        # Convert to grayscale
        frame_gray = self.ir_gen.temperature_to_grayscale(frame)

        return frame_gray

    def generate_dataset(self):
        """Generate complete IR dataset"""
        print("=" * 50)
        print("Synthetic IR Dataset Generator")
        print("=" * 50)
        print(f"Configuration:")
        print(f"  - Frame size: {self.config['frame']['width']}x{self.config['frame']['height']}")
        print(f"  - Number of frames: {self.config['frame']['num_frames']}")
        print(f"  - Number of objects: {self.config['objects']['num_objects']}")
        print(f"  - Output directory: {self.output_dir}")
        print()

        # Create objects
        print("Creating thermal objects...")
        self.objects = self.create_objects()

        # Generate frames
        print("Generating frames...")
        for frame_idx in tqdm(range(self.config["frame"]["num_frames"]),
                            desc="Progress", unit="frame"):
            # Generate frame
            frame = self.generate_frame(frame_idx)

            # Save frame
            filename = f"frame_{frame_idx + 1:03d}.{self.config['output']['format']}"
            filepath = self.output_dir / filename
            cv2.imwrite(str(filepath), frame)

        print(f"\nDataset generation complete!")
        print(f"Generated {self.config['frame']['num_frames']} frames")
        print(f"Saved to: {self.output_dir}")

        # Create summary
        self._create_summary()

    def _create_summary(self):
        """Create dataset summary and sample visualization"""
        summary_path = self.output_dir / "dataset_summary.txt"

        with open(summary_path, 'w', encoding='utf-8') as f:
            f.write("Synthetic IR Dataset Summary\n")
            f.write("=" * 40 + "\n\n")
            f.write(f"Frame size: {self.config['frame']['width']}x{self.config['frame']['height']}\n")
            f.write(f"Number of frames: {self.config['frame']['num_frames']}\n")
            f.write(f"Number of objects: {len(self.objects)}\n\n")

            f.write("Objects in scene:\n")
            for i, obj in enumerate(self.objects):
                f.write(f"  {i+1}. {obj.__class__.__name__}\n")
                f.write(f"     - Initial temperature: {obj.temperature:.1f}°C\n")
                f.write(f"     - Size: {obj.size}\n")

            f.write(f"\nSensor characteristics:\n")
            f.write(f"  - NETD: {self.config['sensor']['netd']}\n")
            f.write(f"  - Bit depth: {self.config['sensor']['bit_depth']}\n")
            f.write(f"  - Focal blur: {self.config['sensor']['focal_blur']}\n")

            f.write(f"\nTemperature ranges:\n")
            f.write(f"  - Background: {self.config['temperature']['background_min']}-")
            f.write(f"{self.config['temperature']['background_max']}°C\n")
            f.write(f"  - Objects: {self.config['temperature']['object_min']}-")
            f.write(f"{self.config['temperature']['object_max']}°C\n")

        print(f"Summary saved to: {summary_path}")


def main():
    """Main entry point"""
    # Check if config exists, if not create default
    config_dir = Path("config")
    config_dir.mkdir(exist_ok=True)

    config_file = config_dir / "config.yaml"
    if not config_file.exists():
        # Create default config
        default_config = """# IR Dataset Generator Configuration

frame:
  width: 256
  height: 256
  num_frames: 30

temperature:
  background_min: 20
  background_max: 25
  object_min: 30
  object_max: 40
  min_display: 15
  max_display: 45

objects:
  num_objects: 4
  types: ["human", "equipment", "blob", "vehicle"]

sensor:
  netd: 0.05
  bit_depth: 12
  focal_blur: 1.0
  noise_level: 0.02
  bad_pixel_rate: 0.001

motion:
  types: ["linear", "circular", "sinusoidal", "random_walk"]
  max_velocity: 3.0

output:
  directory: "output/frames"
  format: "png"
"""
        with open(config_file, 'w') as f:
            f.write(default_config)
        print(f"Created default configuration at: {config_file}")

    # Generate dataset
    generator = IRDatasetGenerator(str(config_file))
    generator.generate_dataset()


if __name__ == "__main__":
    main()