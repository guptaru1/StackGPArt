
#
# THREE RENDERING MODES — all plug into your existing GP evolved trees:
#
#   1. Samila-style point displacement  (scatter plot of transformed coords)
#   2. Pollock-style drip simulation    (flow field + gravity + viscosity)
#   3. Projection modes                 (polar, F1_VS_X1, F1_VS_F2, etc.)


import numpy as np
import matplotlib.pyplot as plt
import matplotlib.collections as mc
from matplotlib.colors import hsv_to_rgb
from matplotlib.patches import PathPatch
from matplotlib.path import Path
import copy
from equation_printer import print_scatter_equations, diagnose_model



from StackGP import (
    evaluateGPModel, evolve, paretoTournament,
    stackGPModelComplexity, add, sub, mult,
    sin, cos, tanh, abs1, neg
)
from gp_equation_print import read_both, safe_consts

POLLOCK_COLORS = [
    (0.9, 0.0, 0.0), # Pollock Red
    (1.0, 1.0, 1.0), # Pollock White
    (1.0, 0.9, 0.0), # Pollock Yellow
    (0.0, 0.1, 0.6), # Pollock Dark Blue
    (0.0, 0.0, 0.0)  # Pollock Black
]

# =============================================================================
#  SHARED UTILITIES
# =============================================================================

def make_point_grid(resolution=200, x_range=(-1, 1), y_range=(-1, 1), t_val=0.0):
    """
    Dense 2D point grid - which we expand 
    Returns inputData compatible with evaluateGPModel.
    """
    xs = np.linspace(x_range[0], x_range[1], resolution)
    ys = np.linspace(y_range[0], y_range[1], resolution)
    x_grid, y_grid = np.meshgrid(xs, ys)
    r     = np.sqrt(x_grid**2 + y_grid**2)
    theta = np.arctan2(y_grid, x_grid)
    t_grid = np.full_like(x_grid, t_val)
    return {
        'x': x_grid.ravel(),
        'y': y_grid.ravel(),
        'r': r.ravel(),

        'theta': theta.ravel(),
        'grid_shape': (resolution, resolution),
        'input': [x_grid.ravel(), y_grid.ravel(), r.ravel(), theta.ravel(),
                  (theta * r).ravel(), (np.sin(theta) * r).ravel()]
    }


def safe_eval(model, inputData):
    """Evaluate GP model, clamp infinities, return finite array."""
    out = np.array(evaluateGPModel(model, inputData), dtype=float)
    out = np.nan_to_num(out, nan=0.0, posinf=5.0, neginf=-5.0)
    return out


def norm01(arr):
    """Normalize array to [0, 1] using robust percentile clipping."""
    lo = np.nanpercentile(arr, 2)
    hi = np.nanpercentile(arr, 98)
    if hi - lo < 1e-9:
        return np.zeros_like(arr)
    return np.clip((arr - lo) / (hi - lo), 0.0, 1.0)


# =============================================================================
#  1. SAMILA-STYLE POINT DISPLACEMENT RENDERER
#
#  Paper: A0 → A1 via (f1(x,y), f2(x,y))
#  Modes match Table 1 from the Samila paper exactly.
# =============================================================================

SAMILA_MODES = [
    'F1_VS_F2',    # (f1(x,y), f2(x,y))          — both axes transformed
    'F2_VS_F1',    # (f2(x,y), f1(x,y))
    'F1_VS_X1',    # (f1(x,y), x)                 — stretching/wing effect
    'F2_VS_X1',    # (f2(x,y), x)
    'F1_VS_X2',    # (f1(x,y), y)
    'F2_VS_X2',    # (f2(x,y), y)
    'X1_VS_F1',    # (x, f1(x,y))
    'X1_VS_F2',    # (x, f2(x,y))
    'X2_VS_F1',    # (y, f1(x,y))
    'X2_VS_F2',    # (y, f2(x,y))
    'F1_VS_INDEX', # (f1(x,y), i)
    'F2_VS_INDEX', # (f2(x,y), i)
    'POLAR',       # polar: (theta=f1, r=f2) → (r*cos(θ), r*sin(θ))
]


def samila_displace(model_f1, model_f2, grid, mode='F1_VS_F2'):
    """
    Apply Samila mapping mode to produce (px, py) scatter coordinates.

    Parameters
    ----------
    model_f1, model_f2 : GP models (evolved trees)
    grid               : dict from make_point_grid()
    mode               : one of SAMILA_MODES

    Returns
    -------
    px, py : arrays of displaced point coordinates
    """
    x  = grid['x']
    y  = grid['y']
    idx = np.arange(len(x), dtype=float)

    f1 = safe_eval(model_f1, grid['input'])
    f2 = safe_eval(model_f2, grid['input'])

    if mode == 'F1_VS_F2':
        px, py = f1, f2
    elif mode == 'F2_VS_F1':
        px, py = f2, f1
    elif mode == 'F1_VS_X1':
        px, py = f1, x
    elif mode == 'F2_VS_X1':
        px, py = f2, x
    elif mode == 'F1_VS_X2':
        px, py = f1, y
    elif mode == 'F2_VS_X2':
        px, py = f2, y
    elif mode == 'X1_VS_F1':
        px, py = x, f1
    elif mode == 'X1_VS_F2':
        px, py = x, f2
    elif mode == 'X2_VS_F1':
        px, py = y, f1
    elif mode == 'X2_VS_F2':
        px, py = y, f2
    elif mode == 'F1_VS_INDEX':
        px, py = f1, idx
    elif mode == 'F2_VS_INDEX':
        px, py = f2, idx
    elif mode == 'POLAR':
        # polar: f1 = theta, f2 = r  →  cartesian
        theta_p = f1 * np.pi   # scale to [-π, π]
        r_p     = np.abs(f2)
        px      = r_p * np.cos(theta_p)
        py      = r_p * np.sin(theta_p)
    else:
        raise ValueError(f"Unknown mode: {mode}. Choose from {SAMILA_MODES}")

    # Filter out extreme outlier points (keep 98th percentile range)
    mask = (
        np.isfinite(px) & np.isfinite(py) &
        (np.abs(px) < np.nanpercentile(np.abs(px), 99)) &
        (np.abs(py) < np.nanpercentile(np.abs(py), 99))
    )
    return px[mask], py[mask], f1[mask], f2[mask]


def render_samila(model_f1, model_f2, mode='F1_VS_F2', resolution=300,
                  cmap='inferno', point_size=0.3, alpha=0.6,
                  bgcolor='black', color_by='f1',
                  save_path=None, figsize=(10, 10)):
    """
    Render Samila-style displaced point scatter.

    Parameters
    ----------
    model_f1, model_f2 : evolved GP trees
    mode               : Samila mapping mode (see SAMILA_MODES)
    resolution         : grid density (resolution x resolution points)
    cmap               : matplotlib colormap
    point_size         : scatter point size
    alpha              : point transparency
    bgcolor            : background color
    color_by           : 'f1', 'f2', 'radius', 'angle', or 'index'
    save_path          : file path to save (None = don't save)
    """
    grid = make_point_grid(resolution)
    px, py, f1, f2 = samila_displace(model_f1, model_f2, grid, mode)

    # Choose color channel
    if color_by == 'f1':
        color_vals = norm01(f1)
    elif color_by == 'f2':
        color_vals = norm01(f2)
    elif color_by == 'radius':
        color_vals = norm01(np.sqrt(px**2 + py**2))
    elif color_by == 'angle':
        color_vals = norm01(np.arctan2(py, px))
    elif color_by == 'index':
        color_vals = norm01(np.arange(len(px), dtype=float))
    else:
        color_vals = norm01(f1)

    fig, ax = plt.subplots(figsize=figsize, facecolor=bgcolor)
    ax.set_facecolor(bgcolor)
    sc = ax.scatter(px, py, c=color_vals, cmap=cmap,
                    s=point_size, alpha=alpha, linewidths=0)
    ax.set_aspect('equal')
    ax.axis('off')
    plt.tight_layout(pad=0)

    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches='tight', facecolor=bgcolor)
        print(f"Saved → {save_path}")
    plt.show()
    return fig, ax


def render_samila_all_modes(model_f1, model_f2, resolution=150,
                             cmap='inferno', save_path='samila_modes.png'):
    """
    Renders all 13 Samila modes in a grid — great for the paper figure.
    """
    modes = SAMILA_MODES
    grid = make_point_grid(resolution)
    n = len(modes)
    cols = 4
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 4),
                              facecolor='black')
    axes = axes.ravel()

    for i, mode in enumerate(modes):
        ax = axes[i]
        ax.set_facecolor('black')
        try:
            px, py, f1, f2 = samila_displace(model_f1, model_f2, grid, mode)
            color_vals = norm01(f1)
            ax.scatter(px, py, c=color_vals, cmap=cmap,
                       s=0.2, alpha=0.5, linewidths=0)
        except Exception as e:
            ax.text(0.5, 0.5, f"Error:\n{e}", color='white',
                    ha='center', va='center', transform=ax.transAxes, fontsize=7)
        ax.set_aspect('equal')
        ax.axis('off')
        ax.set_title(mode, color='white', fontsize=9, pad=4)

    # Hide unused panels
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    plt.tight_layout(pad=0.5)
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='black')
        print(f"Saved mode grid → {save_path}")
    plt.show()
    return fig


# =============================================================================
#  2. POLLOCK-STYLE DRIP SIMULATION
#
#  Three physical properties:
#    - Gravity      : constant downward pull on each drip path
#    - Viscosity    : velocity decay → thicker strokes where slow
#    - Splatter     : stochastic branching from main trajectories
# =============================================================================

def pollock_drip_paths(model_f1, model_f2, grid,
                        n_drips=2000,
                        steps=400,
                        dt=0.02,
                        gravity=0.08,
                        viscosity=0.85,
                        splatter_prob=0.04,
                        splatter_branches=3,
                        noise_scale=0.03,
                        seed=None):
    """
    Simulate Pollock-style drip paths through a GP vector field.

    The GP trees f1, f2 define the vector field direction at each point.
    Each drip path:
      1. Starts at a random seed point
      2. Steps in the direction (f1(pos), f2(pos)) + gravity + noise
      3. Velocity decays by viscosity factor each step
      4. May branch (splatter) stochastically

    Returns
    -------
    paths : list of dicts with keys:
        'points'   : (N, 2) array of path coordinates
        'widths'   : (N,)   array of stroke widths (velocity-based)
        'color_t'  : float in [0,1] for colormap lookup
    """
    if seed is not None:
        np.random.seed(seed)

    # Pre-compute vector field on a dense grid for fast lookup
    res = 150
    xs = np.linspace(-3, 3, res)
    ys = np.linspace(-3, 3, res)
    xg, yg = np.meshgrid(xs, ys)
    rg = np.sqrt(xg**2 + yg**2)
    tg = np.arctan2(yg, xg)
    field_input = [xg.ravel(), yg.ravel(), rg.ravel(), tg.ravel(),
                   (tg * rg).ravel(), (np.sin(tg) * rg).ravel()]

    vx_field = safe_eval(model_f1, field_input).reshape(res, res)
    vy_field = safe_eval(model_f2, field_input).reshape(res, res)

    def lookup_field(px, py):
        """Bilinear interpolation into pre-computed field."""
        ix = np.clip((px - xs[0]) / (xs[-1] - xs[0]) * (res - 1), 0, res - 2)
        iy = np.clip((py - ys[0]) / (ys[-1] - ys[0]) * (res - 1), 0, res - 2)
        ix0, iy0 = int(ix), int(iy)
        fx, fy = ix - ix0, iy - iy0
        vx = (vx_field[iy0, ix0] * (1 - fx) * (1 - fy) +
              vx_field[iy0, ix0+1] * fx * (1 - fy) +
              vx_field[iy0+1, ix0] * (1 - fx) * fy +
              vx_field[iy0+1, ix0+1] * fx * fy)
        vy = (vy_field[iy0, ix0] * (1 - fx) * (1 - fy) +
              vy_field[iy0, ix0+1] * fx * (1 - fy) +
              vy_field[iy0+1, ix0] * (1 - fx) * fy +
              vy_field[iy0+1, ix0+1] * fx * fy)
        return vx, vy

    def simulate_path(start_x, start_y, color_t, max_steps, vscale=1.0):
        pts = [(start_x, start_y)]
        widths = [1.0]
        vx, vy = lookup_field(start_x, start_y)
        speed = vscale

        for _ in range(max_steps):
            cx, cy = pts[-1]
            if abs(cx) > 4 or abs(cy) > 4:
                break

            dvx, dvy = lookup_field(cx, cy)
            # Normalize field direction
            mag = np.sqrt(dvx**2 + dvy**2) + 1e-8
            dvx, dvy = dvx / mag, dvy / mag

            # Apply noise (turbulence)
            noise_x = np.random.normal(0, noise_scale)
            noise_y = np.random.normal(0, noise_scale)

            # Step: field direction + gravity pull + noise
            nx = cx + dt * speed * dvx + noise_x
            ny = cy + dt * speed * dvy - gravity * dt + noise_y

            pts.append((nx, ny))
            # Stroke width inversely proportional to speed (slow = thick)
            widths.append(max(0.3, 2.5 / (speed + 0.5)))
            speed *= viscosity   # velocity decay

        return {
            'points': np.array(pts),
            'widths': np.array(widths),
            'color_t': color_t
        }

    all_paths = []
    seed_xs = np.random.uniform(-2.5, 2.5, n_drips)
    seed_ys = np.random.uniform(-2.5, 2.5, n_drips)

    for i in range(n_drips):

        #color_t = float(i) / n_drips
        color_index = np.random.randint(0, len(POLLOCK_COLORS))
        base_color = POLLOCK_COLORS[color_index]
        # Make the color slightly transparent and attach it to the entire drip
        color_t = (*base_color, 0.75)

        path = simulate_path(seed_xs[i], seed_ys[i], color_t, steps)
        all_paths.append(path)

        # Splatter: stochastic branching
        if len(path['points']) > 5:
            for _ in range(steps):
                if np.random.random() < splatter_prob:
                    branch_idx = np.random.randint(2, len(path['points']))
                    bx, by = path['points'][branch_idx]
                    angle = np.random.uniform(0, 2 * np.pi)
                    speed = np.random.uniform(0.3, 1.2)
                    for _ in range(splatter_branches):
                        a = angle + np.random.normal(0, 0.5)
                        sbx = bx + speed * np.cos(a) * 0.2
                        sby = by + speed * np.sin(a) * 0.2
                        branch = simulate_path(sbx, sby,
                                               color_t + np.random.uniform(-0.1, 0.1),
                                               max_steps=max(8, steps // 6),
                                               vscale=speed * 0.6)
                        all_paths.append(branch)
                    break

    return all_paths


def render_pollock(model_f1, model_f2,
                   n_drips=1500,
                   steps=800,
                   gravity=0.06,
                   viscosity=0.88,
                   splatter_prob=0.05,
                   noise_scale=0.0025,
                   cmap='plasma',
                   bgcolor='#0a0a0a',
                   alpha=0.7,
                   lw_scale=1.0,
                   figsize=(12, 12),
                   save_path=None,
                   seed=None):
    """
    Render Pollock-style drip painting using GP vector field.

    Parameters
    ----------
    model_f1, model_f2 : evolved GP trees (define the flow field)
    n_drips            : number of primary drip paths
    steps              : max steps per path
    gravity            : downward pull strength (0 = no gravity)
    viscosity          : velocity decay per step (0-1, higher = slower decay)
    splatter_prob      : probability of branching per path
    noise_scale        : turbulence amount
    cmap               : matplotlib colormap
    bgcolor            : background color
    alpha              : path transparency
    lw_scale           : multiplier for stroke widths
    save_path          : file path to save
    seed               : random seed for reproducibility
    """
    grid = make_point_grid(100)
    paths = pollock_drip_paths(
        model_f1, model_f2, grid,
        n_drips=n_drips, steps=steps,
        gravity=gravity, viscosity=viscosity,
        splatter_prob=splatter_prob, noise_scale=noise_scale,
        seed=seed
    )

    cmap_fn = plt.get_cmap(cmap)
    fig, ax = plt.subplots(figsize=figsize, facecolor=bgcolor)
    ax.set_facecolor(bgcolor)

    for path in paths:
        pts = path['points']
        if len(pts) < 2:
            continue

        widths = path['widths'] * lw_scale
        color  = cmap_fn(np.clip(path['color_t'], 0, 1))
        rgba   = (*color[:3], alpha)

        # Draw path as series of line segments with varying width
        for j in range(len(pts) - 1):
            ax.plot([pts[j, 0], pts[j+1, 0]],
                    [pts[j, 1], pts[j+1, 1]],
                    color=rgba,
                    linewidth=widths[j],
                    solid_capstyle='round')

    ax.set_xlim(-3, 3)
    ax.set_ylim(-3, 3)
    ax.set_aspect('equal')
    ax.axis('off')
    plt.tight_layout(pad=0)

    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches='tight', facecolor=bgcolor)
        print(f"Saved → {save_path}")
    plt.show()
    return fig, ax





# =============================================================================
#  4. ART FITNESS FUNCTION (unchanged from before, included for completeness)
# =============================================================================

def art_fitness(model, inputData, response):
    try:
        out = np.array(evaluateGPModel(model, inputData), dtype=float)
        out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    except Exception:
        return 1.0
    if np.std(out) < 0.01:
        return 1.0
    norm = norm01(out)
    fft  = np.abs(np.fft.fft(norm))
    freq_score = np.sum(fft[2:len(fft)//4]) / (np.sum(fft) + 1e-9)
    hist, _ = np.histogram(norm, bins=32, range=(0, 1))
    hist = hist / (hist.sum() + 1e-9)
    entropy = -np.sum(hist * np.log2(hist + 1e-9))
    entropy_norm = entropy / np.log2(32)
    score = 1.0 - 0.5 * freq_score - 0.5 * entropy_norm
    return float(np.clip(score, 0.0, 1.0))


# ── FITNESS 2: EDGE DENSITY (COMPLEXITY / DETAIL) ────────────────────────────
# Rewards outputs with lots of sharp transitions.
# Produces: highly detailed, jagged, complex forms — maximum visual noise
def fitness_edge_density(model, inputData, response):
    try:
        out = np.array(evaluateGPModel(model, inputData), dtype=float)
        out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    except Exception:
        return 1.0
    
    if out.size < 4:
        return 1.0
    norm = norm01(out)
    res = int(np.sqrt(len(norm)))
    if res * res != len(norm):
        return 1.0
    
    grid = norm.reshape(res, res)
    
    # Sobel-style gradient magnitude
    gx = np.diff(grid, axis=1)
    gy = np.diff(grid, axis=0)
    edge_strength = np.mean(gx**2) + np.mean(gy**2)
    
    # We WANT high edges so invert (minimize 1 - edge)
    return float(np.clip(1.0 - edge_strength * 10, 0.0, 1.0))


def fitness_fractal(model, inputData, response):
    """
    Approximates the Minkowski-Bouligand (box-counting) fractal dimension
    of the output field. Rewards self-similar complexity at multiple scales.
    
    Mathematical basis:
        D_box = lim_{eps->0} log(N(eps)) / log(1/eps)
    
    We approximate this by counting 'active' boxes at 3 scales
    and measuring how that count scales — a linear relationship
    in log-log space indicates fractal self-similarity.
    
    References:
        Mandelbrot (1982) The Fractal Geometry of Nature
        Machado & Cardoso (2002) All the Truth About NEvAr, Applied Intelligence
    """
    try:
        out = np.array(evaluateGPModel(model, inputData), 
                       dtype=float).ravel()
        out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    except Exception:
        return 1.0

    # ── Anti-flatness guard (fixes black image problem) ──────────────────
    if out.size < 4:
        return 1.0
    if np.std(out) < 0.01:
        return 1.0  # flat output → worst score, no further computation

    norm = norm01(out)  # normalise to [0,1]

    # ── Need a square grid for box counting ──────────────────────────────
    n = len(norm)
    res = int(np.sqrt(n))
    if res < 8:
        return 1.0
    # Trim to largest perfect square if needed
    norm = norm[:res * res].reshape(res, res)

    # ── Binarise at median threshold ──────────────────────────────────────
    # Box counting works on a binary image
    threshold = np.median(norm)
    binary = (norm > threshold).astype(float)

    # ── Count boxes at 3 scales ───────────────────────────────────────────
    # Scale s means we divide the grid into s×s boxes
    scales = [res // 4, res // 8, res // 16]
    scales = [s for s in scales if s >= 2]  # only valid scales

    if len(scales) < 2:
        return 1.0

    log_counts = []
    log_scales = []

    for s in scales:
        # Reshape into boxes of size (res//s, s, res//s, s)
        # and count boxes containing at least one 'active' pixel
        blocks_per_row = res // s
        count = 0
        for i in range(blocks_per_row):
            for j in range(blocks_per_row):
                box = binary[i*s:(i+1)*s, j*s:(j+1)*s]
                if box.sum() > 0:
                    count += 1
        if count > 0:
            log_counts.append(np.log(count + 1e-9))
            log_scales.append(np.log(1.0 / s))

    if len(log_counts) < 2:
        return 1.0

    # ── Fractal dimension = slope in log-log space ────────────────────────
    log_scales = np.array(log_scales)
    log_counts = np.array(log_counts)
    
    # Linear fit: slope ≈ fractal dimension D
    slope = np.polyfit(log_scales, log_counts, 1)[0]
    
    # Ideal fractal D is between 1.2 and 1.8 for visually interesting art
    # D=1.0 → simple lines; D=2.0 → pure noise
    # We reward D in [1.2, 1.8] — the "interesting" zone
    D = np.clip(slope, 0.5, 2.5)
    
    # Distance from ideal range [1.2, 1.8]
    if 1.2 <= D <= 1.8:
        score = 0.0   # perfect
    elif D < 1.2:
        score = (1.2 - D) / 1.2
    else:
        score = (D - 1.8) / 0.7

    return float(np.clip(score, 0.0, 1.0))


# ── FITNESS 4: GOLDEN RATIO COMPOSITION ──────────────────────────────────────
# Rewards energy concentrated near golden ratio divisions of the canvas.
# Produces: naturally "pleasing" off-center compositions (rule of thirds cousin)
def fitness_golden_ratio(model, inputData, response):
    try:
        out = np.array(evaluateGPModel(model, inputData), dtype=float)
        out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    except Exception:
        return 1.0

    if out.size < 4:
        return 1.0
    norm = norm01(out)
    res = int(np.sqrt(len(norm)))
    if res * res != len(norm):
        return 1.0

    grid = norm.reshape(res, res)
    phi = 0.618  # golden ratio

    # Golden ratio split points on canvas
    gr_x = int(res * phi)
    gr_y = int(res * phi)

    # Energy in a band around the golden ratio lines
    band = max(1, res // 12)
    energy_at_golden = (
        np.mean(grid[:, max(0, gr_x-band):gr_x+band]**2) +
        np.mean(grid[max(0, gr_y-band):gr_y+band, :]**2)
    )
    total_energy = np.mean(grid**2) + 1e-9

    # Reward high ratio of golden-zone energy to total
    ratio = energy_at_golden / total_energy
    return float(np.clip(1.0 - ratio, 0.0, 1.0))

# =============================================================================
#  5. OPERATORS
# =============================================================================

def sawtooth(a):
    return 2.0 * (a / 2.0 - np.floor(a / 2.0 + 0.5))

def triangle_wave(a):
    return 2.0 * np.abs(sawtooth(a)) - 1.0

def div_safe(a, b):
    return np.where(np.abs(b) < 1e-6, 0.0, a / b)

def fold(a):
    return np.abs(np.sin(a * np.pi))

def wedge(a, b):
    return np.sin(a) / (np.abs(b) + 0.1)

def art_ops():
    return [
        add, sub, mult, div_safe,
        sin, cos, tanh,
        sawtooth, triangle_wave, fold,
        wedge,
        abs1, neg,
        "pop", "pop", "pop", "pop", "pop", "pop"
    ]


# =============================================================================
#  6. EVOLUTION + FULL PIPELINE
# =============================================================================

def evolve_two_trees(resolution=128, generations=80, pop_size=100):
    """
    Evolve two GP trees: f1 and f2.
    Both used as the vector field for all three renderers.
    """
    grid       = make_point_grid(resolution)
    dummy_resp = np.zeros(len(grid['x']))
    ops        = art_ops()
    #     = [np.pi, np.e, lambda: np.random.uniform(-2, 2)]
    consts = safe_consts()

    def _evolve(label):
        print(f"Evolving {label}...")
        result = evolve(
            grid['input'], dummy_resp,
            generations=generations, popSize=pop_size,
            ops=ops, const=consts,
            modelEvaluationMetrics=[art_fitness, stackGPModelComplexity],
            align=False, maxComplexity=30
        )
        models = result[0] if isinstance(result, tuple) else result
        #return models[-1]
        pareto = paretoTournament(models)
        candidates = [m for m in pareto if m[2][1] > 3]  # complexity > 3
        if not candidates:
            candidates = pareto  # fallback
        
        # Sort by fitness score (index 0 of metrics), take best
        best = min(candidates, key=lambda m: m[2][0])
        return best
    

    model_f1 = _evolve("f1 (x-field)")
    model_f2 = _evolve("f2 (y-field)")
    return model_f1, model_f2

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

def render_ribbon_mode(model_f1, model_f2, resolution=150, cmap='rainbow', bgcolor='white', save_path=None):
    """
    Mode 3: Parametric Ribbon 
    Creates the '3D fabric' illusion by connecting displaced grid points with lines.
    """
    grid = make_point_grid(resolution)
    
    # Evaluate the evolved functions
    f1 = safe_eval(model_f1, grid['input'])
    f2 = safe_eval(model_f2, grid['input'])
    
    # F1_VS_F2 mapping (you can swap this to POLAR or F1_VS_X1)
    px = f1
    py = f2
    
    # We clip outliers instead of filtering them out so we don't break the grid shape!
    px = np.clip(px, np.nanpercentile(px, 1), np.nanpercentile(px, 99))
    py = np.clip(py, np.nanpercentile(py, 1), np.nanpercentile(py, 99))
    
    # Reshape the flat arrays back into our 2D grid
    px_grid = px.reshape(resolution, resolution)
    py_grid = py.reshape(resolution, resolution)
    
    fig, ax = plt.subplots(figsize=(10, 10), facecolor=bgcolor)
    ax.set_facecolor(bgcolor)
    
    # Create line segments for each row in the grid
    lines = []
    colors = []
    cmap_fn = plt.get_cmap(cmap)
    
    for i in range(resolution):
        # Grab all X and Y coordinates for this single row
        row_x = px_grid[i, :]
        row_y = py_grid[i, :]
        points = np.column_stack([row_x, row_y])
        lines.append(points)
        
        # Color by the row index to create the smooth rainbow gradient
        colors.append(cmap_fn(i / resolution))
        
    # Draw them all at once with low opacity (alpha) to create the 3D folding illusion
    lc = LineCollection(lines, colors=colors, linewidths=0.5, alpha=0.4)
    ax.add_collection(lc)
    
    ax.autoscale()
    ax.axis('off')
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor=bgcolor)
    plt.show()
    return fig, ax

# =============================================================================
#  7. RUN — FULL DEMO
# =============================================================================

if __name__ == "__main__":

    # ── Step 1: Evolve ──────────────────────────────────────────────────────
    model_f1, model_f2 = evolve_two_trees(
        resolution=64,    # start small — scale to 128 when it works
        generations=800,
        pop_size=200
    )
    diagnose_model(model_f1, "f1")
    diagnose_model(model_f2, "f2")
    print_scatter_equations(model_f1, model_f2)
    read_both(model_f1, model_f2)


    render_samila(
        model_f1, model_f2,
        mode='F1_VS_F2',       # change to any SAMILA_MODES entry
        resolution=400,
        cmap='inferno',
        point_size=0.5,
        alpha=0.6,
        color_by='f1',
        save_path='output_samila_F1_VS_F2.png'
    )
    render_ribbon_mode(
        model_f1, model_f2,
        resolution=150,       # Keep resolution lower (100-200) for distinct lines
        cmap='rainbow',       # The gradient used in the reference image
        bgcolor='white',      # White background makes the sheer fabric look pop
        save_path='output_ribbon.png'
    )

    # --- 2b. Try the wing/sweep mode (F1_VS_X1) that matches your reference image ---
    render_samila(
        model_f1, model_f2,
        mode='F1_VS_X1',
        resolution=400,
        cmap='viridis',
        point_size=0.4,
        alpha=0.5,
        color_by='radius',
        save_path='output_samila_F1_VS_X1.png'
    )

    # --- 2c. Polar mode — radial/mandala-like structures ---
    render_samila(
        model_f1, model_f2,
        mode='POLAR',
        resolution=400,
        cmap='twilight',
        point_size=0.4,
        alpha=0.6,
        save_path='output_samila_polar.png'
    )

    # --- 2d. All modes in one figure (for paper comparison figure) ---
    # render_samila_all_modes(
    #     model_f1, model_f2,
    #     resolution=120,
    #     cmap='inferno',
    #     save_path='output_all_modes.png'
    # )

    # --- 2e. Pollock drip rendering ---
    # render_pollock(
    #     model_f1, model_f2,
    #     n_drips=500,
    #     steps=150,
    #     gravity=0.06,
    #     viscosity=0.88,
    #     splatter_prob=0.05,
    #     noise_scale=0.025,
    #     cmap='plasma',
    #     bgcolor='#080808',
    #     alpha=0.75,
    #     save_path='output_pollock.png',
    #     seed=42
    # )

