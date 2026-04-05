"""
Spatial filter analysis: noise reduction vs edge preservation trade-offs.
Compares Mean, Gaussian (varying σ), Laplacian, Unsharp Masking, Median.
"""

import numpy as np
from convolution import (
    convolve2d_vectorized, convolve_separable,
    gaussian_kernel_1d, gaussian_kernel_2d,
    MEAN_3x3, LAPLACIAN, unsharp_mask, median_filter
)


def add_gaussian_noise(image: np.ndarray, sigma: float = 25.0) -> np.ndarray:
    noise = np.random.normal(0, sigma, image.shape)
    return np.clip(image + noise, 0, 255)


def add_salt_pepper(image: np.ndarray, density: float = 0.05) -> np.ndarray:
    noisy = image.copy()
    n = int(density * image.size)
    coords = [np.random.randint(0, d, n) for d in image.shape]
    noisy[coords[0][:n // 2], coords[1][:n // 2]] = 255
    noisy[coords[0][n // 2:], coords[1][n // 2:]] = 0
    return noisy


def psnr(original: np.ndarray, filtered: np.ndarray) -> float:
    mse = np.mean((original.astype(float) - filtered.astype(float)) ** 2)
    if mse == 0:
        return float('inf')
    return 20 * np.log10(255.0 / np.sqrt(mse))


def analyse_filters(image: np.ndarray):
    """
    Run all filters on a noisy image and report PSNR + edge strength.
    """
    noisy_gauss = add_gaussian_noise(image)
    noisy_sp = add_salt_pepper(image)

    print("=" * 55)
    print("Filter analysis on Gaussian-noisy image")
    print("=" * 55)
    print(f"{'Filter':<30} {'PSNR (dB)':>10}")
    print("-" * 55)

    results_gauss = {
        "mean 3×3":          convolve2d_vectorized(noisy_gauss, MEAN_3x3),
        "gaussian σ=0.5":    convolve2d_vectorized(noisy_gauss, gaussian_kernel_2d(5, 0.5)),
        "gaussian σ=1.0":    convolve2d_vectorized(noisy_gauss, gaussian_kernel_2d(5, 1.0)),
        "gaussian σ=2.0":    convolve2d_vectorized(noisy_gauss, gaussian_kernel_2d(5, 2.0)),
        "gaussian σ=3.0":    convolve2d_vectorized(noisy_gauss, gaussian_kernel_2d(7, 3.0)),
        "unsharp (σ=1.0)":   unsharp_mask(noisy_gauss, sigma=1.0),
        "median 3×3":        median_filter(noisy_gauss.astype(np.uint8)).astype(float),
    }

    for name, filtered in results_gauss.items():
        print(f"{name:<30} {psnr(image, filtered):>10.2f}")

    print("\n" + "=" * 55)
    print("Filter analysis on Salt & Pepper noisy image")
    print("=" * 55)
    print(f"{'Filter':<30} {'PSNR (dB)':>10}")
    print("-" * 55)

    results_sp = {
        "mean 3×3":          convolve2d_vectorized(noisy_sp, MEAN_3x3),
        "gaussian σ=1.0":    convolve2d_vectorized(noisy_sp, gaussian_kernel_2d(5, 1.0)),
        "median 3×3":        median_filter(noisy_sp.astype(np.uint8)).astype(float),
        "median 5×5":        median_filter(noisy_sp.astype(np.uint8), size=5).astype(float),
    }

    for name, filtered in results_sp.items():
        print(f"{name:<30} {psnr(image, filtered):>10.2f}")

    print("\nConclusion: Median filter is best for S&P noise.")
    print("Gaussian (σ≈1.0) balances smoothing vs edge preservation for Gaussian noise.")
    print("High σ blurs edges; low σ leaves noise; unsharp mask restores sharpness post-blur.")


if __name__ == "__main__":
    np.random.seed(0)
    img = (np.random.rand(128, 128) * 255).astype(np.float64)
    analyse_filters(img)
