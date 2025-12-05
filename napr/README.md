# Synthetic Infrared (IR) Dataset Generator

## Overview

This project generates realistic synthetic infrared thermal image datasets for computer vision research and development. It simulates thermal cameras by creating grayscale images with temperature-based intensity values, complete with realistic sensor effects and temporal variations.

## Features

### Core Capabilities
- **Synthetic IR Frame Generation**: Creates 15-30 grayscale frames (configurable) representing thermal imagery
- **Realistic Temperature Modeling**:
  - Cooler backgrounds (20-25°C)
  - Warmer objects of interest (30-40°C)
  - Natural temperature gradients and variations

### Object Types
The generator includes multiple thermal object types with realistic heat signatures:

1. **Human Silhouettes**: Anatomically accurate heat distribution
   - Head: ~36°C (warmest)
   - Torso: ~35°C (core body temperature)
   - Limbs: ~32-33°C (peripheral temperature)

2. **Equipment Shapes**: Industrial machinery patterns
   - Hot operational areas
   - Cooling vents
   - Variable heat spots

3. **Vehicle Shapes**: Vehicle thermal signatures
   - Engine compartment (hot)
   - Exhaust system (very hot)
   - Tire friction heat

4. **Abstract Blobs**: Organic heat patterns
   - Irregular shapes
   - Natural heat diffusion

### Motion Patterns
Objects move across frames using various trajectories:
- Linear motion with boundary bouncing
- Circular orbits
- Sinusoidal (wave-like) paths
- Random walk (Brownian motion)
- Figure-eight patterns
- Stationary positions

### Sensor Effects
Realistic IR sensor simulation includes:

1. **Thermal Noise (NETD)**: Shot noise and read noise simulation
2. **Optical Blur**: Lens system Point Spread Function
3. **Bit-Depth Quantization**: 12-bit ADC simulation
4. **Atmospheric Attenuation**: Distance-based IR absorption
5. **Thermal Diffusion**: Heat spread at object boundaries
6. **Fixed Pattern Noise**: Pixel non-uniformity
7. **Bad Pixels**: Dead and hot pixel simulation
8. **Vignetting**: Lens edge darkening effect

### Temporal Variations
- Object movement across frames
- Temperature fluctuations (breathing, operational cycles)
- Environmental changes (ambient temperature, humidity)

## Installation

### Prerequisites
- Python 3.7 or higher
- Windows/Linux/MacOS

### Setup

1. Clone or download this repository:
```bash
cd napr
```

2. Install required dependencies:
```bash
pip install -r requirements.txt
```

Note: If you encounter issues with the `noise` package, the code includes a fallback implementation.

## Usage

### Quick Start

Generate a dataset with default settings:

```bash
python generate_dataset.py
```

This will:
- Create 30 frames at 256×256 resolution
- Generate 5 thermal objects with random types
- Apply comprehensive sensor effects
- Save frames to `output/frames/`

### Configuration

Customize the generation by editing `config/config.yaml`:

```yaml
frame:
  width: 256          # Frame width in pixels
  height: 256         # Frame height in pixels
  num_frames: 30      # Number of frames to generate

temperature:
  background_min: 20  # Min background temp (°C)
  background_max: 25  # Max background temp (°C)
  object_min: 30      # Min object temp (°C)
  object_max: 40      # Max object temp (°C)

objects:
  num_objects: 5      # Number of objects in scene
  types: ["human", "equipment", "blob", "vehicle"]

sensor:
  netd: 0.05          # Noise level
  bit_depth: 12       # ADC resolution
  focal_blur: 1.0     # Optical blur strength
```

### Visualization

Use the included Jupyter notebook for dataset analysis:

```bash
jupyter notebook ir_dataset_visualization.ipynb
```

The notebook provides:
- Frame visualization with IR colormaps
- Temperature distribution analysis
- Motion tracking visualization
- Sensor effects analysis
- Statistical summaries
- Video generation from frames

## Project Structure

```
napr/
├── src/                        # Source code modules
│   ├── ir_generator.py        # Core IR image generation
│   ├── thermal_objects.py     # Object heat signatures
│   ├── sensor_effects.py      # Sensor simulation
│   └── motion_controller.py   # Motion and temporal control
├── config/
│   └── config.yaml            # Configuration file
├── output/
│   └── frames/                # Generated IR frames
│       ├── frame_001.png
│       ├── frame_002.png
│       └── ...
├── generate_dataset.py        # Main generation script
├── ir_dataset_visualization.ipynb  # Analysis notebook
├── requirements.txt           # Python dependencies
└── README.md                 # This file
```

## Technical Details

### Temperature Mapping
- Temperature range: 15-45°C mapped to grayscale 0-255
- Linear mapping with configurable ranges
- Realistic temperature gradients using Perlin-like noise

### Frame Generation Pipeline
1. Create thermal background with natural variations
2. Generate objects with heat signatures
3. Apply motion trajectories
4. Update temperatures (temporal variation)
5. Composite objects onto background
6. Apply atmospheric effects
7. Add sensor characteristics
8. Convert to 8-bit grayscale
9. Save as PNG

### Sensor Modeling
The sensor simulation is based on real IR camera characteristics:
- **NETD (Noise Equivalent Temperature Difference)**: Typically 0.02-0.1°C
- **Spatial Resolution**: Configurable frame size
- **Temporal Resolution**: 10-30 FPS equivalent
- **Dynamic Range**: 12-14 bit ADC simulation

## Output

### Generated Files
- **Frames**: `frame_001.png` through `frame_030.png`
- **Summary**: `dataset_summary.txt` with generation details
- **Format**: 8-bit grayscale PNG images

### Dataset Characteristics
- Realistic thermal patterns
- Smooth temporal continuity
- Natural sensor noise and artifacts
- Physically-inspired heat diffusion
- Multiple moving objects with varying temperatures

## Applications

This synthetic IR dataset is suitable for:
- Computer vision algorithm development
- Object detection and tracking in thermal imagery
- Deep learning model training for IR analysis
- Sensor simulation and testing
- Research in thermal imaging applications
- GANs and generative model training

## Customization

### Adding New Object Types
Edit `src/thermal_objects.py` to create custom thermal objects:

```python
class CustomObject(ThermalObject):
    def generate_heat_signature(self, frame_size):
        # Implement custom heat pattern
        pass
```

### Custom Motion Patterns
Add new trajectories in `src/motion_controller.py`:

```python
def _generate_custom_motion(self, start_pos):
    # Implement custom trajectory
    pass
```

### Sensor Effect Tuning
Adjust sensor parameters in `config/config.yaml` or modify `src/sensor_effects.py` for custom effects.

## Deliverables

For the assignment submission:

1. **Generated Frames**: 30 PNG files in `output/frames/`
2. **Python Code**: Complete source code with modular design
3. **Jupyter Notebook**: `ir_dataset_visualization.ipynb` for analysis
4. **Documentation**: This README and inline code documentation

## Key Features Demonstrated

✓ **Temperature Regions**: Clear distinction between cool background and warm objects
✓ **Multiple Objects**: 4-5 different thermal signatures per scene
✓ **Sensor Effects**: Comprehensive simulation including noise, blur, quantization, atmospheric attenuation, and diffusion
✓ **Temporal Variation**: Smooth motion and temperature changes across frames
✓ **Realistic IR Appearance**: Physically-inspired thermal modeling

## Technical Highlights

- **Modular Architecture**: Clean separation of concerns with dedicated modules
- **Configurable Parameters**: YAML-based configuration for easy customization
- **Physically-Based Modeling**: Temperature diffusion, atmospheric effects, and realistic heat signatures
- **Comprehensive Sensor Simulation**: Multiple layers of realistic sensor effects
- **Scalable Design**: Easy to extend with new objects, motions, or effects

## License

This project is created for educational and research purposes.

## Author

Developed as part of a technical assessment for infrared image generation and computer vision applications.