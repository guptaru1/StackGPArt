import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import hsv_to_rgb
import copy
import StackGP as sgp
from equation_printer import print_pixel_equations, diagnose_model

from StackGP import (
    evaluateGPModel, evolve, paretoTournament,
    stackGPModelComplexity, add, sub, mult,
    sin, cos, tanh, abs1, neg
)
 

 
def sawtooth(a):
    return 2.0 * (a / 2.0 - np.floor(a / 2.0 + 0.5))
 
def triangle_wave(a):
    return 2.0 * np.abs(sawtooth(a)) - 1.0
 
def div_safe(a, b):
    return np.where(np.abs(b) < 1e-6, 0.0, a / b)
 
def mod_safe(a, b):
    return np.where(np.abs(b) < 1e-6, 0.0, np.mod(a, b))
 
def fold(a):
    """Absolute-value of sin — creates mirror/wing symmetry."""
    return np.abs(np.sin(a * np.pi))
 
def wedge(a, b):
    """Polar wedge — creates angular sweeps like the reference image."""
    return np.sin(a) / (np.abs(b) + 0.1)
 
def art_ops():
    return [
        add, sub, mult, div_safe,          # arithmetic
        sin, cos, tanh,                    # periodic + smooth
        sawtooth, triangle_wave, fold,     # sharp / mirror patterns
        wedge,                             # polar sweeps  ← KEY for wing shapes
        abs1, neg,                         # shaping
       
        "pop", "pop", "pop", "pop", "pop", "pop"
    ]
 
# =============================================================================
# 2. PIXEL GRID
#    Feeds pixel coordinates as GP inputs instead of experimental data.
#    6 terminals: x, y, r, theta, theta*r, sin(theta)*r
# =============================================================================
 
def make_pixel_grid(resolution=256):
    xs = np.linspace(-1, 1, resolution)
    ys = np.linspace(-1, 1, resolution)
    x_grid, y_grid = np.meshgrid(xs, ys)
    r     = np.sqrt(x_grid**2 + y_grid**2)
    theta = np.arctan2(y_grid, x_grid)
    return [
        x_grid.ravel(),
        y_grid.ravel(),
        r.ravel(),
        theta.ravel(),
        (theta * r).ravel(),          # rotational sweep → creates wing curves
        (np.sin(theta) * r).ravel()   # angular modulation → creates the fine texture
    ]
 

 
def normalize_channel(arr):
    arr = np.nan_to_num(np.array(arr, dtype=float),
                        nan=0.0, posinf=1.0, neginf=0.0)
    lo = np.nanpercentile(arr, 2)
    hi = np.nanpercentile(arr, 98)
    if hi - lo < 1e-9:
        return np.zeros_like(arr)   # flat output → caught by fitness
    return np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
 
# =============================================================================
# 4. FITNESS
#    Rewards visual complexity (entropy + spatial frequency).
#    Punishes flat/static outputs.
#    Convention: lower = better
# =============================================================================
 
def art_fitness(model, inputData, response):
    try:
        out = np.array(evaluateGPModel(model, inputData), dtype=float)
        out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    except Exception:
        return 1.0   # worst possible fitness
 
    # Anti-static guard
    if np.std(out) < 0.01:
        return 1.0
 
    norm = normalize_channel(out)
 
    # Spatial frequency: reward mid-range (not too smooth, not pure noise)
    fft        = np.abs(np.fft.fft(norm))
    freq_score = np.sum(fft[2:len(fft)//4]) / (np.sum(fft) + 1e-9)
 
    # Entropy: reward variety in pixel value distribution
    hist, _      = np.histogram(norm, bins=32, range=(0, 1))
    hist         = hist / (hist.sum() + 1e-9)
    entropy      = -np.sum(hist * np.log2(hist + 1e-9))
    entropy_norm = entropy / np.log2(32)
 
    score = 1.0 - 0.5 * freq_score - 0.5 * entropy_norm
    return float(np.clip(score, 0.0, 1.0))
 
# =============================================================================
# FULL COLOR (3 evolved HSV trees)
# =============================================================================
 
def models_to_image_color(model_H, model_S, model_V, resolution=512):
    grid = make_pixel_grid(resolution)
    H = normalize_channel(evaluateGPModel(model_H, grid)).reshape(resolution, resolution)
    S = normalize_channel(evaluateGPModel(model_S, grid)).reshape(resolution, resolution)
    V = normalize_channel(evaluateGPModel(model_V, grid)).reshape(resolution, resolution)
    hsv = np.stack([H, S, V], axis=-1)
    return hsv_to_rgb(hsv)
 
# =============================================================================
# 5B. RENDER — MONOCHROME 
#    Fix hue + saturation, only evolve V (luminance).
#    hue=0.17 → olive/yellow-green like the reference
#    saturation=0.45 → muted, not garish
# =============================================================================
 
def models_to_image_mono(model_V, resolution=512, hue=0.17, saturation=0.45):
    grid = make_pixel_grid(resolution)
    V    = normalize_channel(evaluateGPModel(model_V, grid)).reshape(resolution, resolution)
    hsv  = np.stack([
        np.full_like(V, hue),
        np.full_like(V, saturation),
        V
    ], axis=-1)
    return hsv_to_rgb(hsv)
 
# =============================================================================
# 6. EVOLVE
# =============================================================================
 
def _run_evolve(grid, dummy_resp, ops, consts, generations, pop_size):
    """Single channel evolution. Returns model list."""
    result = evolve(
        grid, dummy_resp,
        generations=generations,
        popSize=pop_size,
        ops=ops,
        const=consts,
        modelEvaluationMetrics=[art_fitness, stackGPModelComplexity],
        align=False,
        maxComplexity=30
    )
    # evolve() returns (models, distributions) — unpack safely
    if isinstance(result, tuple):
        return result[0]
    return result
 
 
def evolve_art_color(resolution=128, generations=50, pop_size=100):
    """Evolves 3 independent trees for H, S, V. → colorful outputs."""
    grid       = make_pixel_grid(resolution)
    dummy_resp = np.zeros(resolution * resolution)
    ops        = art_ops()
    consts     = [np.pi, np.e, lambda: np.random.uniform(-2, 2)]
 
    print("Evolving H channel...")
    models_H = _run_evolve(grid, dummy_resp, ops, consts, generations, pop_size)
    print("Evolving S channel...")
    models_S = _run_evolve(grid, dummy_resp, ops, consts, generations, pop_size)
    print("Evolving V channel...")
    models_V = _run_evolve(grid, dummy_resp, ops, consts, generations, pop_size)
 
    return models_H, models_S, models_V
 
 
def evolve_art_mono(resolution=128, generations=50, pop_size=100):
    """Evolves 1 tree for V only"""
    grid       = make_pixel_grid(resolution)
    dummy_resp = np.zeros(resolution * resolution)
    ops        = art_ops()
    consts     = [np.pi, np.e, lambda: np.random.uniform(-2, 2)]
 
    print("Evolving V channel (monochrome)...")
    models_V = _run_evolve(grid, dummy_resp, ops, consts, generations, pop_size)
    return models_V
 
 
def render_color(models_H, models_S, models_V, resolution=512,
                 save_path="gp_art_color.png"):
    best_H = paretoTournament(models_H)[0]
    best_S = paretoTournament(models_S)[0]
    best_V = paretoTournament(models_V)[0]
    img    = models_to_image_color(best_H, best_S, best_V, resolution)
 
    fig, ax = plt.subplots(figsize=(8, 8), facecolor='black')
    ax.imshow(img, interpolation='bilinear')
    ax.axis('off')
    plt.tight_layout(pad=0)
    plt.savefig(save_path, dpi=200, bbox_inches='tight', facecolor='black')
    plt.show()
    print(f"Saved → {save_path}")
    return img
 
 
def render_mono(models_V, resolution=512, hue=0.17, saturation=0.45,
                save_path="gp_art_mono.png"):
    """
    hue=0.17, sat=0.45  → olive/yellow-green (matches reference image)
    hue=0.55, sat=0.60  → teal/blue
    hue=0.00, sat=0.50  → red/warm
    """
    best_V = paretoTournament(models_V)[0]
    img    = models_to_image_mono(best_V, resolution, hue, saturation)
 
    fig, ax = plt.subplots(figsize=(8, 8), facecolor='black')
    ax.imshow(img, interpolation='bilinear')
    ax.axis('off')
    plt.tight_layout(pad=0)
    plt.savefig(save_path, dpi=200, bbox_inches='tight', facecolor='black')
    plt.show()

    print("Best GP MODEL")
    print(sgp.printGPModel(best_V))
    print(f"Saved → {save_path}")
    return img
 
 
# =============================================================================
# 8. RUN
#    Toggle MODE between "mono" and "color"
# =============================================================================
 
if __name__ == "__main__":
 
    MODE = "mono"   # ← "mono" reproduces reference image style
                    
 
    RESOLUTION_DEV  = 128   # fast dev resolution
    RESOLUTION_FINAL = 512  # final render resolution
    GENERATIONS     = 100   # increase to 200+ for richer results
    POP_SIZE        = 100
 
    if MODE == "mono":
        models_V = evolve_art_mono(
            resolution=RESOLUTION_DEV,
            generations=GENERATIONS,
            pop_size=POP_SIZE
        )
        render_mono(
            models_V,
            resolution=RESOLUTION_FINAL,
            hue=0.17,          # olive-green like reference
            saturation=0.45,
            save_path="gp_art_mono.png"
        )
        best = paretoTournament(models_V)

        diagnose_model(best[0], "V channel best")
        print_pixel_equations(models_V)
 
    elif MODE == "color":
        models_H, models_S, models_V = evolve_art_color(
            resolution=RESOLUTION_DEV,
            generations=GENERATIONS,
            pop_size=POP_SIZE
        )
        render_color(
            models_H, models_S, models_V,
            resolution=RESOLUTION_FINAL,
            save_path="gp_art_color.png"
        )
        print_pixel_equations(models_V, models_H, models_S)