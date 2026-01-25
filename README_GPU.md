# GPU-Accelerated Orbit Estimation

This codebase includes GPU acceleration for the multistart orbit estimation pipeline using **Numba CUDA** and **CuPy**.

## Installation

### Prerequisites

1. **NVIDIA GPU** with CUDA support (compute capability 3.5+)
2. **CUDA Toolkit** (version 11.0+ recommended)
3. **Python 3.8+**

### Install Dependencies

```bash
# Install CuPy (matches your CUDA version)
# For CUDA 11.x:
pip install cupy-cuda11x

# For CUDA 12.x:
pip install cupy-cuda12x

# Install Numba with CUDA support
pip install numba

# Other dependencies (if not already installed)
pip install numpy scipy matplotlib
```

**Note**: If you don't have a GPU or CUDA installed, the code will automatically fall back to CPU-only mode.

## Usage

### Enable GPU Acceleration

Set `use_gpu_stage1=True` in `EstimatorConfig`:

```python
from orbit_estimator import EstimatorConfig, estimate_orbit_from_spaceborne_images

cfg = EstimatorConfig(
    # ... other parameters ...
    use_gpu_stage1=True,      # Enable GPU filtering
    gpu_dt=10.0,              # Fixed step size for GPU RK4 (seconds)
    gpu_topk_filter=200,      # Keep top 200 seeds from GPU before CPU LM
)
```

### Run Demo

```bash
python main_gpu_demo.py
```

This will:
1. Run estimation on CPU
2. Run estimation on GPU (if available)
3. Compare results and timing
4. Save comprehensive CSV outputs to `gpu_demo_outputs/`

### CSV Outputs

The demo saves:
- `camera_ephemeris.csv`: Observer position/velocity over time
- `measurements.csv`: LOS vectors and ranges
- `cpu_results.csv`: CPU estimation results (orbit params, elements, diagnostics)
- `gpu_results.csv`: GPU estimation results
- `cpu_track.csv` / `gpu_track.csv`: Propagated tracks with covariance bounds
- `comparison.txt`: CPU vs GPU timing and accuracy comparison

## How It Works

### GPU Pipeline

1. **Seed Generation** (CPU): Generate candidate initial states
2. **GPU Batch Propagation**: Propagate all seeds in parallel using fixed-step RK4 + J2
3. **GPU Cost Evaluation**: Compute LOS/range residuals and costs for all seeds
4. **Top-K Filtering**: Select best K seeds based on GPU costs
5. **CPU LM Refinement**: Run full Levenberg-Marquardt optimization on filtered seeds (with adaptive integrator + STM)

### Performance

GPU acceleration is most beneficial when:
- Large number of seeds (`max_seeds > 1000`)
- Many measurement times
- Long propagation arcs

Typical speedups: **5-50x** for stage-1 filtering (depending on problem size and GPU).

## Architecture

- **`gpu_orbit.py`**: CUDA kernels for batch propagation and cost evaluation
- **`csv_export.py`**: Utilities for saving orbit parameters, ephemeris, and results
- **`orbit_estimator.py`**: Main estimator with GPU integration (automatic fallback to CPU)

## Troubleshooting

### "GPU not available" message

- Check CUDA installation: `nvidia-smi`
- Verify CuPy: `python -c "import cupy; print(cupy.cuda.runtime.getDeviceCount())"`
- Check Numba CUDA: `python -c "from numba import cuda; print(cuda.is_available())"`

### Performance not as expected

- Ensure `gpu_topk_filter` is set appropriately (too small = wasted GPU work, too large = slow CPU LM)
- Adjust `gpu_dt` based on your dynamics (smaller = more accurate but slower)
- Check GPU memory usage (very large batches may need chunking)

### Results differ between CPU and GPU

- Small differences are expected (fixed-step vs adaptive integrator)
- If differences are large, check `gpu_dt` is small enough for your problem
- GPU uses RK4 with fixed step; CPU uses adaptive DOP853 (more accurate but slower)
