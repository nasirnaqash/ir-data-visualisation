"""
IR Image Generator Module
Handles the creation of synthetic infrared thermal images
"""

import numpy as np
import cv2
from typing import Tuple, Optional
from scipy.ndimage import gaussian_filter
import random


class IRGenerator:
    """Main class for generating synthetic IR images"""

    def __init__(self,
                 frame_size: Tuple[int, int] = (256, 256),
                 temp_range: Tuple[float, float] = (15.0, 45.0)):
        """
        Initialize IR Generator

        Args:
            frame_size: (width, height) of the output frame
            temp_range: (min_temp, max_temp) in Celsius for mapping to grayscale
        """
        self.width, self.height = frame_size
        self.min_temp, self.max_temp = temp_range
        self.temp_span = self.max_temp - self.min_temp

    def temperature_to_grayscale(self, temp_array: np.ndarray) -> np.ndarray:
        """
        Convert temperature values to grayscale (0-255)

        Args:
            temp_array: Array of temperature values in Celsius

        Returns:
            Grayscale image array (0-255)
        """
        # Normalize to 0-1 range
        normalized = (temp_array - self.min_temp) / self.temp_span
        normalized = np.clip(normalized, 0, 1)

        # Convert to 8-bit grayscale
        grayscale = (normalized * 255).astype(np.uint8)
        return grayscale

    def create_thermal_background(self,
                                  base_temp: float = 22.0,
                                  variation: float = 3.0,
                                  noise_scale: float = 0.01) -> np.ndarray:
        """
        Create a realistic thermal background with natural variations

        Args:
            base_temp: Base temperature of the background in Celsius
            variation: Temperature variation range
            noise_scale: Scale for Perlin noise (smaller = smoother)

        Returns:
            Temperature field array
        """
        # Create base temperature field
        temp_field = np.full((self.height, self.width), base_temp, dtype=np.float32)

        # Add gradient (cooler at top, warmer at bottom - heat rises)
        gradient = np.linspace(-variation/2, variation/2, self.height)
        temp_field += gradient[:, np.newaxis]

        # Add smooth noise for natural variations (Perlin-like)
        # Create multiple octaves of noise and combine them
        noise_field = np.zeros((self.height, self.width))
        amplitude = 1.0
        frequency = noise_scale

        for octave in range(4):
            # Generate random noise at this octave
            octave_noise = np.random.randn(
                max(1, self.height // (2**octave)),
                max(1, self.width // (2**octave))
            )
            # Upscale to full size
            if octave > 0:
                octave_noise = cv2.resize(octave_noise, (self.width, self.height),
                                         interpolation=cv2.INTER_CUBIC)
            # Apply Gaussian smoothing for continuity
            octave_noise = gaussian_filter(octave_noise, sigma=2.0/(octave+1))

            # Add to combined noise with decreasing amplitude
            noise_field += octave_noise * amplitude
            amplitude *= 0.5  # persistence
            frequency *= 2.0  # lacunarity

        # Normalize and apply to temperature field
        noise_field = (noise_field - np.mean(noise_field)) / (np.std(noise_field) + 1e-8)
        temp_field += noise_field * variation * 0.3

        # Add some random hot/cold spots
        num_spots = random.randint(3, 7)
        for _ in range(num_spots):
            x = random.randint(0, self.width - 1)
            y = random.randint(0, self.height - 1)
            spot_temp = base_temp + random.uniform(-variation, variation)
            spot_size = random.randint(10, 30)

            # Create Gaussian spot
            y_indices, x_indices = np.ogrid[:self.height, :self.width]
            dist = np.sqrt((x_indices - x)**2 + (y_indices - y)**2)
            gaussian_spot = np.exp(-(dist**2) / (2 * spot_size**2))

            # Blend with existing field
            temp_field = temp_field * (1 - gaussian_spot * 0.3) + \
                        spot_temp * gaussian_spot * 0.3

        # Apply slight blur for smoother transitions
        temp_field = gaussian_filter(temp_field, sigma=1.5)

        return temp_field

    def add_atmospheric_effects(self,
                               temp_field: np.ndarray,
                               humidity: float = 0.5,
                               distance: float = 10.0) -> np.ndarray:
        """
        Simulate atmospheric attenuation effects on IR

        Args:
            temp_field: Temperature field array
            humidity: Relative humidity (0-1)
            distance: Distance to objects in meters

        Returns:
            Attenuated temperature field
        """
        # Simplified Beer-Lambert law for IR absorption
        # Higher humidity = more absorption
        absorption_coeff = 0.01 * (1 + humidity)
        transmission = np.exp(-absorption_coeff * distance)

        # Atmospheric scattering adds uniform background radiation
        ambient_temp = 20.0  # Ambient atmospheric temperature

        # Apply attenuation
        attenuated = temp_field * transmission + ambient_temp * (1 - transmission)

        return attenuated

    def add_vignetting(self, image: np.ndarray, strength: float = 0.3) -> np.ndarray:
        """
        Add lens vignetting effect (darker at edges)

        Args:
            image: Input image
            strength: Vignetting strength (0-1)

        Returns:
            Image with vignetting
        """
        rows, cols = image.shape[:2]

        # Create radial gradient
        center_x, center_y = cols // 2, rows // 2
        y_indices, x_indices = np.ogrid[:rows, :cols]

        # Calculate distance from center
        dist_from_center = np.sqrt((x_indices - center_x)**2 + (y_indices - center_y)**2)
        max_dist = np.sqrt(center_x**2 + center_y**2)

        # Normalize and create vignette mask
        vignette = 1 - (dist_from_center / max_dist) * strength
        vignette = np.clip(vignette, 0, 1)

        # Apply vignetting
        if len(image.shape) == 3:
            vignette = np.expand_dims(vignette, axis=2)

        vignetted = image * vignette
        return vignetted.astype(image.dtype)

    def composite_objects(self,
                         background: np.ndarray,
                         object_mask: np.ndarray,
                         object_temp: float) -> np.ndarray:
        """
        Composite thermal objects onto background

        Args:
            background: Background temperature field
            object_mask: Binary mask or alpha mask for object
            object_temp: Temperature of the object

        Returns:
            Composited temperature field
        """
        # Ensure mask is normalized
        if object_mask.max() > 1:
            object_mask = object_mask / 255.0

        # Apply thermal diffusion at boundaries
        blurred_mask = gaussian_filter(object_mask, sigma=2)

        # Composite using alpha blending
        result = background * (1 - blurred_mask) + object_temp * blurred_mask

        return result