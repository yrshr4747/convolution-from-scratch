# convolution-from-scratch

2D image convolution implemented entirely in NumPy — no `scipy.ndimage`, no `cv2.filter2D`.

Built to develop ground-level intuition for the kernel operations that underlie every CNN architecture.

---

## what's here

| file | what it does |
|---|---|
| `convolution.py` | core 2D conv (naive loop + vectorized stride tricks), separable conv, kernel factory |
| `filters_analysis.py` | applies all filters to noisy images, reports PSNR per filter |

---

## filters implemented

- **Mean** — 3×3 averaging
- **Gaussian** — parameterized σ (0.5 → 3.0), both 2D and separable 1D decomposition
- **Laplacian** — edge detection via second derivative
- **Unsharp Masking** — sharpening via blur subtraction
- **Median** — pure NumPy, no scipy

---

## key results

| approach | observation |
|---|---|
| separable Gaussian vs direct 2D | **~2.4× faster** on 256×256 — relevant to real-time video pipelines |
| scratch vectorized vs cv2.filter2D | ~3–5× slower, as expected without C++ backend |
| median vs gaussian on S&P noise | median: **+6–8 dB PSNR** over gaussian at same kernel size |
| high σ gaussian | smooths noise but kills edges — trade-off visible in PSNR plateau |

---

## run it

```bash
pip install numpy opencv-python
python convolution.py       # benchmark
python filters_analysis.py  # PSNR table
```

---

## why this matters

Every convolution layer in a CNN is this operation — just learned kernels, batched, with backprop. 
Building it from scratch makes grad flow, receptive fields, and padding choices intuitive rather than magical.
