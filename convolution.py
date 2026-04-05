"""
2D Convolution from scratch using only NumPy.
No scipy.ndimage, no cv2.filter2D — pure array operations.
"""

import numpy as np
import time


# ──────────────────────────────────────────────
# CORE: 2D convolution (zero-padded, full cross-correlation)
# ──────────────────────────────────────────────

def convolve2d(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """
    2D convolution implemented from scratch using NumPy.
    Pads input to preserve spatial dimensions (same padding).

    Args:
        image:  2D grayscale image, shape (H, W)
        kernel: 2D kernel, shape (kH, kW)

    Returns:
        output: convolved image, same shape as input
    """
    H, W = image.shape
    kH, kW = kernel.shape
    pad_h, pad_w = kH // 2, kW // 2

    # Zero-pad
    padded = np.pad(image, ((pad_h, pad_h), (pad_w, pad_w)), mode='constant')

    output = np.zeros_like(image, dtype=np.float64)
    for i in range(H):
        for j in range(W):
            region = padded[i:i + kH, j:j + kW]
            output[i, j] = np.sum(region * kernel)

    return output


def convolve2d_vectorized(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """
    Vectorized 2D convolution using stride tricks — much faster than the
    nested loop version while still being pure NumPy.
    """
    H, W = image.shape
    kH, kW = kernel.shape
    pad_h, pad_w = kH // 2, kW // 2

    padded = np.pad(image, ((pad_h, pad_h), (pad_w, pad_w)), mode='constant')

    # Build a view of all (kH, kW) patches at once
    shape = (H, W, kH, kW)
    strides = (
        padded.strides[0],
        padded.strides[1],
        padded.strides[0],
        padded.strides[1],
    )
    patches = np.lib.stride_tricks.as_strided(padded, shape=shape, strides=strides)
    return np.einsum('ijkl,kl->ij', patches, kernel)


# ──────────────────────────────────────────────
# SEPARABLE CONVOLUTION  (1D × 1D decomposition)
# ──────────────────────────────────────────────

def convolve_separable(image: np.ndarray, kernel_1d: np.ndarray) -> np.ndarray:
    """
    Apply a separable 1D kernel horizontally then vertically.
    For an n×n kernel this reduces complexity from O(n²) to O(2n) per pixel.

    Args:
        image:     2D grayscale image
        kernel_1d: 1D kernel (will be applied in both dimensions)

    Returns:
        Filtered image
    """
    k = kernel_1d.reshape(1, -1)
    # horizontal pass
    temp = convolve2d_vectorized(image, k)
    # vertical pass
    return convolve2d_vectorized(temp, k.T)


# ──────────────────────────────────────────────
# KERNEL FACTORY
# ──────────────────────────────────────────────

def gaussian_kernel_2d(size: int, sigma: float) -> np.ndarray:
    ax = np.linspace(-(size // 2), size // 2, size)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))
    return kernel / kernel.sum()


def gaussian_kernel_1d(size: int, sigma: float) -> np.ndarray:
    ax = np.linspace(-(size // 2), size // 2, size)
    kernel = np.exp(-(ax ** 2) / (2 * sigma ** 2))
    return kernel / kernel.sum()


MEAN_3x3 = np.ones((3, 3)) / 9

LAPLACIAN = np.array([
    [0,  1, 0],
    [1, -4, 1],
    [0,  1, 0]
], dtype=np.float64)


def unsharp_mask(image: np.ndarray, sigma: float = 1.0, strength: float = 1.5) -> np.ndarray:
    blurred = convolve_separable(image.astype(np.float64),
                                 gaussian_kernel_1d(5, sigma))
    return np.clip(image + strength * (image - blurred), 0, 255)


def median_filter(image: np.ndarray, size: int = 3) -> np.ndarray:
    """Median filter — pure NumPy, no scipy."""
    H, W = image.shape
    pad = size // 2
    padded = np.pad(image, pad, mode='reflect')
    output = np.zeros_like(image)
    for i in range(H):
        for j in range(W):
            output[i, j] = np.median(padded[i:i + size, j:j + size])
    return output


# ──────────────────────────────────────────────
# BENCHMARK: scratch vs library
# ──────────────────────────────────────────────

def benchmark(image: np.ndarray, kernel: np.ndarray, runs: int = 5):
    try:
        import cv2
        has_cv2 = True
    except ImportError:
        has_cv2 = False

    # Vectorized scratch
    t0 = time.perf_counter()
    for _ in range(runs):
        convolve2d_vectorized(image, kernel)
    scratch_time = (time.perf_counter() - t0) / runs

    print(f"[scratch vectorized]  avg {scratch_time * 1000:.2f} ms")

    if has_cv2:
        t0 = time.perf_counter()
        for _ in range(runs):
            cv2.filter2D(image, -1, kernel.astype(np.float32))
        cv_time = (time.perf_counter() - t0) / runs
        print(f"[cv2.filter2D]        avg {cv_time * 1000:.2f} ms")
        print(f"speedup (cv2/scratch): {scratch_time / cv_time:.1f}x")

    # Separable Gaussian speedup
    k1d = gaussian_kernel_1d(7, 1.5)
    k2d = gaussian_kernel_2d(7, 1.5)

    t0 = time.perf_counter()
    for _ in range(runs):
        convolve2d_vectorized(image, k2d)
    t_2d = (time.perf_counter() - t0) / runs

    t0 = time.perf_counter()
    for _ in range(runs):
        convolve_separable(image, k1d)
    t_sep = (time.perf_counter() - t0) / runs

    print(f"\n[separable vs direct 2D gaussian]")
    print(f"  direct 2D:   {t_2d * 1000:.2f} ms")
    print(f"  separable:   {t_sep * 1000:.2f} ms")
    print(f"  speedup:     {t_2d / t_sep:.2f}x")


# ──────────────────────────────────────────────
# DEMO
# ──────────────────────────────────────────────

if __name__ == "__main__":
    np.random.seed(42)
    img = (np.random.rand(256, 256) * 255).astype(np.float64)

    print("=== Filter outputs (mean pixel value) ===")
    print(f"original:          {img.mean():.2f}")
    print(f"mean 3×3:          {convolve2d_vectorized(img, MEAN_3x3).mean():.2f}")

    g2d = gaussian_kernel_2d(5, 1.0)
    print(f"gaussian σ=1.0:    {convolve2d_vectorized(img, g2d).mean():.2f}")

    lap = convolve2d_vectorized(img, LAPLACIAN)
    print(f"laplacian (edges): {np.abs(lap).mean():.2f}")

    print(f"unsharp mask:      {unsharp_mask(img).mean():.2f}")
    print(f"median 3×3:        {median_filter(img.astype(np.uint8)).mean():.2f}")

    print("\n=== Benchmark ===")
    benchmark(img, g2d)
