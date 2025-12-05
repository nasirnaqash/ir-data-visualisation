"""
Sensor Effects Module
Simulates realistic infrared sensor characteristics and noise
"""

import numpy as np
import cv2
from scipy.ndimage import gaussian_filter
from typing import Optional, Tuple


class SensorEffects:
    """Class for applying various sensor effects to IR images"""

    def __init__(self,
                 netd: float = 0.05,  # Noise Equivalent Temperature Difference
                 bit_depth: int = 12,
                 focal_blur: float = 1.0):
        """
        Initialize sensor effects parameters

        Args:
            netd: Noise Equivalent Temperature Difference (typical 0.02-0.1°C)
            bit_depth: ADC bit depth (typical 12-14 bits for IR sensors)
            focal_blur: Focal blur kernel size
        """
        self.netd = netd
        self.bit_depth = bit_depth
        self.focal_blur = focal_blur

    def add_thermal_noise(self, image: np.ndarray, temperature_span: float = 30.0) -> np.ndarray:
        """
        Add realistic thermal noise (NETD simulation)

        Args:
            image: Input image (normalized 0-1)
            temperature_span: Temperature range of the scene in Celsius

        Returns:
            Image with thermal noise
        """
        # Convert NETD to normalized units
        noise_std = self.netd / temperature_span

        # Shot noise (Poisson-distributed)
        # IR detectors have photon shot noise
        if image.dtype != np.float32:
            image = image.astype(np.float32) / 255.0

        # Approximate Poisson noise with Gaussian for computational efficiency
        shot_noise = np.random.normal(0, np.sqrt(image) * noise_std * 0.5, image.shape)

        # Read noise (Gaussian, independent of signal)
        read_noise = np.random.normal(0, noise_std * 0.5, image.shape)

        # Temporal noise (1/f noise simulation)
        temporal_noise = self._generate_1f_noise(image.shape, noise_std * 0.3)

        # Combine noise sources
        noisy = image + shot_noise + read_noise + temporal_noise

        return np.clip(noisy, 0, 1)

    def _generate_1f_noise(self, shape: Tuple[int, int], amplitude: float) -> np.ndarray:
        """
        Generate 1/f (pink) noise for temporal noise simulation

        Args:
            shape: Output shape
            amplitude: Noise amplitude

        Returns:
            1/f noise pattern
        """
        # Generate white noise in frequency domain
        white_noise = np.random.randn(*shape)
        fft = np.fft.fft2(white_noise)

        # Create 1/f filter
        rows, cols = shape
        crow, ccol = rows // 2, cols // 2
        y, x = np.ogrid[:rows, :cols]
        distance = np.sqrt((x - ccol)**2 + (y - crow)**2)
        distance[crow, ccol] = 1  # Avoid division by zero

        # Apply 1/f filter
        pink_fft = fft / np.sqrt(distance)

        # Convert back to spatial domain
        pink_noise = np.real(np.fft.ifft2(pink_fft))
        pink_noise = pink_noise * amplitude / np.std(pink_noise)

        return pink_noise

    def add_optical_blur(self, image: np.ndarray, kernel_size: Optional[int] = None) -> np.ndarray:
        """
        Simulate optical blur from lens system

        Args:
            image: Input image
            kernel_size: Blur kernel size (odd number)

        Returns:
            Blurred image
        """
        if kernel_size is None:
            kernel_size = int(self.focal_blur * 2) + 1

        # Ensure kernel size is odd
        if kernel_size % 2 == 0:
            kernel_size += 1

        # Create realistic PSF (Point Spread Function)
        # Airy disk approximation for circular aperture
        psf = self._create_airy_disk_psf(kernel_size)

        # Apply convolution
        blurred = cv2.filter2D(image, -1, psf)

        return blurred

    def _create_airy_disk_psf(self, size: int) -> np.ndarray:
        """
        Create Airy disk PSF for realistic optical blur

        Args:
            size: Kernel size

        Returns:
            PSF kernel
        """
        center = size // 2
        y, x = np.ogrid[:size, :size]
        r = np.sqrt((x - center)**2 + (y - center)**2)

        # Airy pattern: J1(r) / r where J1 is Bessel function
        # Approximation using Gaussian with slight ring
        psf = np.exp(-r**2 / (2 * (size/6)**2))

        # Add slight ring for Airy pattern
        ring_radius = size / 4
        ring = np.exp(-((r - ring_radius)**2) / (2 * (size/12)**2))
        psf = psf + 0.1 * ring

        # Normalize
        psf = psf / np.sum(psf)

        return psf

    def quantize_bit_depth(self, image: np.ndarray, bit_depth: Optional[int] = None) -> np.ndarray:
        """
        Simulate ADC quantization

        Args:
            image: Input image (normalized 0-1)
            bit_depth: Number of bits (default uses instance bit_depth)

        Returns:
            Quantized image
        """
        if bit_depth is None:
            bit_depth = self.bit_depth

        # Number of discrete levels
        levels = 2 ** bit_depth

        # Quantize
        quantized = np.floor(image * levels) / levels

        # Add slight quantization noise
        quant_noise = np.random.uniform(-0.5/levels, 0.5/levels, image.shape)
        quantized = quantized + quant_noise

        return np.clip(quantized, 0, 1)

    def add_bad_pixels(self, image: np.ndarray, dead_pixel_rate: float = 0.001,
                      hot_pixel_rate: float = 0.001) -> np.ndarray:
        """
        Simulate dead and hot pixels

        Args:
            image: Input image
            dead_pixel_rate: Fraction of dead pixels
            hot_pixel_rate: Fraction of hot pixels

        Returns:
            Image with bad pixels
        """
        result = image.copy()
        h, w = image.shape[:2]
        total_pixels = h * w

        # Dead pixels (always cold/dark)
        num_dead = int(total_pixels * dead_pixel_rate)
        dead_indices = np.random.choice(total_pixels, num_dead, replace=False)
        dead_y, dead_x = np.unravel_index(dead_indices, (h, w))
        result[dead_y, dead_x] = 0

        # Hot pixels (always hot/bright)
        num_hot = int(total_pixels * hot_pixel_rate)
        hot_indices = np.random.choice(total_pixels, num_hot, replace=False)
        hot_y, hot_x = np.unravel_index(hot_indices, (h, w))
        result[hot_y, hot_x] = 1

        return result

    def add_non_uniformity(self, image: np.ndarray, gain_std: float = 0.02,
                          offset_std: float = 0.01) -> np.ndarray:
        """
        Simulate Fixed Pattern Noise (FPN) - pixel non-uniformity

        Args:
            image: Input image
            gain_std: Standard deviation of gain variation
            offset_std: Standard deviation of offset variation

        Returns:
            Image with FPN
        """
        h, w = image.shape[:2]

        # Generate fixed gain and offset patterns (these would be fixed per sensor)
        np.random.seed(42)  # Fixed seed for consistent pattern
        gain_map = 1 + np.random.normal(0, gain_std, (h, w))
        offset_map = np.random.normal(0, offset_std, (h, w))
        np.random.seed()  # Reset seed

        # Apply non-uniformity
        result = image * gain_map + offset_map

        return np.clip(result, 0, 1)

    def add_atmospheric_effects(self, image: np.ndarray, humidity: float = 0.5,
                              distance: float = 100.0) -> np.ndarray:
        """
        Simulate atmospheric absorption and scattering

        Args:
            image: Input image (temperature normalized)
            humidity: Relative humidity (0-1)
            distance: Distance to target in meters

        Returns:
            Image with atmospheric effects
        """
        # Atmospheric transmission (simplified Beer-Lambert law)
        # IR absorption increases with humidity and distance
        absorption_coeff = 0.001 * (1 + humidity * 2)  # Simplified model
        transmission = np.exp(-absorption_coeff * distance)

        # Apply uniform atmospheric attenuation
        attenuated = image * transmission

        # Add atmospheric emission (path radiance)
        # Atmosphere adds its own thermal signature
        path_radiance = 0.1 * (1 - transmission) * humidity

        # Atmospheric turbulence (random local distortions)
        if distance > 50:
            turbulence_strength = min(distance / 500, 0.5)
            turbulence = self._generate_turbulence(image.shape, turbulence_strength)
            attenuated = self._apply_turbulence(attenuated, turbulence)

        result = attenuated + path_radiance

        return np.clip(result, 0, 1)

    def _generate_turbulence(self, shape: Tuple[int, int], strength: float) -> np.ndarray:
        """
        Generate atmospheric turbulence distortion field

        Args:
            shape: Image shape
            strength: Turbulence strength

        Returns:
            Distortion field
        """
        # Create low-frequency distortion field
        distortion_x = gaussian_filter(np.random.randn(*shape), sigma=10) * strength * 5
        distortion_y = gaussian_filter(np.random.randn(*shape), sigma=10) * strength * 5

        return np.stack([distortion_x, distortion_y], axis=-1)

    def _apply_turbulence(self, image: np.ndarray, distortion: np.ndarray) -> np.ndarray:
        """
        Apply turbulence distortion to image

        Args:
            image: Input image
            distortion: Distortion field

        Returns:
            Distorted image
        """
        h, w = image.shape[:2]
        y, x = np.mgrid[:h, :w]

        # Apply distortion
        new_x = (x + distortion[..., 0]).astype(np.float32)
        new_y = (y + distortion[..., 1]).astype(np.float32)

        # Remap image
        distorted = cv2.remap(image.astype(np.float32), new_x, new_y,
                            cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

        return distorted

    def apply_all_effects(self, image: np.ndarray, temperature_span: float = 30.0,
                         humidity: float = 0.5, distance: float = 100.0) -> np.ndarray:
        """
        Apply complete sensor effects pipeline

        Args:
            image: Input image (normalized temperature)
            temperature_span: Temperature range in Celsius
            humidity: Relative humidity
            distance: Distance to target

        Returns:
            Image with all sensor effects applied
        """
        # Physical effects first
        result = self.add_atmospheric_effects(image, humidity, distance)

        # Optical effects
        result = self.add_optical_blur(result)

        # Sensor characteristics
        result = self.add_non_uniformity(result)
        result = self.add_thermal_noise(result, temperature_span)
        result = self.quantize_bit_depth(result)
        result = self.add_bad_pixels(result)

        return np.clip(result, 0, 1)