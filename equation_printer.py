# ================================================================
# equation_printer_v2.py  — fixed for StackGP's actual model format
#
# ROOT CAUSE OF nan / x2 ERRORS:
#   StackGP models are stored as lists: [tree, something, [metrics]]
#   printGPModel() needs the RAW TREE (model[0] or model[1]),
#   not the whole model list.
#   Also, printGPModel() returns a numpy expression string with
#   variable names like x0, x1 ... xN — NOT x, y, r, theta.
#   We must map those indices back to our terminal names.
# ================================================================

import numpy as np
import StackGP as sgp
from StackGP import evaluateGPModel, paretoTournament

# ── Terminal index → human name mapping ─────────────────────────
# Must match the ORDER in make_pixel_grid() / make_point_grid()
# Index: 0=x, 1=y, 2=r, 3=theta, 4=theta*r, 5=sin(theta)*r
TERMINAL_NAMES = {
    'x0': 'x',
    'x1': 'y',
    'x2': 'r',
    'x3': 'theta',
    'x4': 'theta cdot r',       # LaTeX: \theta \cdot r
    'x5': 'sin(theta) cdot r',  # LaTeX: \sin(\theta) \cdot r
}

TERMINAL_LATEX = {
    'x0': 'x',
    'x1': 'y',
    'x2': 'r',
    'x3': r'\theta',
    'x4': r'\theta r',
    'x5': r'\sin(\theta)\,r',
}


def _extract_tree(model):
    """
    StackGP models are lists. The printable tree is model[0].
    This function safely extracts it and validates.
    
    StackGP model format (from source inspection):
      model[0]  = the GP program tree / stack
      model[1]  = something internal  
      model[2]  = [fitness_score, complexity, ...]
    """
    if isinstance(model, list):
        return model[0]   # the actual tree
    return model          # fallback: already a tree


def _raw_string(model):
    """
    Get the raw string from StackGP, then replace xN with names.
    Handles the case where printGPModel returns nan (model evaluated
    to a scalar — StackGP can't print it symbolically).
    """
    tree = _extract_tree(model)
    
    try:
        raw = sgp.printGPModel(tree)
    except Exception as e:
        return None, f"[print error: {e}]"
    
    # If StackGP returned nan or a float, the model collapsed
    # to a constant — evaluate numerically to confirm
    raw_str = str(raw)
    if raw_str in ('nan', 'None', '') or raw_str.replace('.','').replace('-','').isnumeric():
        return None, raw_str
    
    return raw_str, None


def _to_latex(raw_str):
    """
    Convert StackGP's raw output string to LaTeX.
    StackGP uses: x0, x1, x2 ... for terminals
                  standard Python math notation for operators
    We convert to proper LaTeX.
    """
    if raw_str is None:
        return r'\text{[constant]}', '[constant]'

    latex = raw_str

    # ── Step 1: Replace terminal variable names ──────────────────
    # Do longest first to avoid partial replacement (x10 before x1)
    for i in range(5, -1, -1):
        key = f'x{i}'
        if key in TERMINAL_LATEX:
            latex = latex.replace(key, TERMINAL_LATEX[key])

    # ── Step 2: Replace Python math with LaTeX ───────────────────
    replacements = [
        ('**',          '^'),
        ('sqrt(',       r'\sqrt{'),
        ('abs(',        r'\left|'),          # imperfect but readable
        ('sin(',        r'\sin('),
        ('cos(',        r'\cos('),
        ('tanh(',       r'\tanh('),
        ('log(',        r'\log('),
        ('exp(',        r'\exp('),
        ('*',           r'\cdot '),
        ('3.14159265358979', r'\pi'),
        ('2.71828182845905', 'e'),
    ]
    for old, new in replacements:
        latex = latex.replace(old, new)

    # ── Step 3: Clean up double spaces ───────────────────────────
    while '  ' in latex:
        latex = latex.replace('  ', ' ')

    # human readable version (for terminal display)
    human = raw_str
    for i in range(5, -1, -1):
        key = f'x{i}'
        if key in TERMINAL_NAMES:
            human = human.replace(key, TERMINAL_NAMES[key])

    return latex, human


def _get_metrics(model):
    """Safely extract fitness and complexity from model."""
    try:
        if isinstance(model, list) and len(model) > 2:
            metrics = model[2]
            fitness    = metrics[0] if len(metrics) > 0 else '?'
            complexity = metrics[1] if len(metrics) > 1 else '?'
            return fitness, complexity
    except Exception:
        pass
    return '?', '?'


def _pick_best(models):
    """
    Pick the best non-trivial model from a population or Pareto front.
    Avoids f=0, f=r (complexity <= 1 node).
    Picks lowest fitness among models with complexity > 3.
    """
    try:
        pareto = paretoTournament(models)
    except Exception:
        pareto = models

    # Filter: complexity > 3 nodes
    candidates = []
    for m in pareto:
        _, complexity = _get_metrics(m)
        if complexity != '?' and complexity > 3:
            candidates.append(m)

    if not candidates:
        candidates = pareto  # fallback: take anything

    # Sort by fitness (lower = better)
    def get_fitness(m):
        f, _ = _get_metrics(m)
        return f if f != '?' else 1.0

    return min(candidates, key=get_fitness)


def print_equation_box(label, model):
    """Print one equation box. Returns the LaTeX string."""
    print("\n" + "="*60)
    print(f"  {label}")
    print("="*60)

    fitness, complexity = _get_metrics(model)
    raw_str, error = _raw_string(model)

    if error:
        print(f"  WARNING: StackGP returned '{error}'")
        print(f"  This means the model collapsed to a constant.")
        print(f"  Try increasing generations or minComplexity.")
        latex_str = r'\text{[collapsed to constant]}'
        human_str = '[collapsed]'
    else:
        latex_str, human_str = _to_latex(raw_str)
        print(f"  Raw:    {raw_str}")
        print(f"  Human:  {human_str}")
        print(f"  LaTeX:  ${latex_str}$")

    print(f"  Nodes:  {complexity}")
    if fitness != '?':
        print(f"  Fitness: {float(fitness):.4f}")
    print("="*60)

    return latex_str


def print_scatter_equations(model_f1, model_f2):
    """
    For gp_art_v2.py — two displacement models f1, f2.
    Call after evolve_two_trees().
    """
    print("\n" + "█"*60)
    print("  POINT DISPLACEMENT MODE — EVOLVED EQUATIONS")
    print("█"*60)

    latex_f1 = print_equation_box("f1(x,y)  [x-displacement]", model_f1)
    latex_f2 = print_equation_box("f2(x,y)  [y-displacement]", model_f2)

    print("\n── LaTeX block (paste into paper) ───────────────────────")
    print("\\begin{align}")
    print(f"  f_1(x,y) &= {latex_f1} \\\\")
    print(f"  f_2(x,y) &= {latex_f2}")
    print("\\end{align}")

    return latex_f1, latex_f2


def print_pixel_equations(models_V, models_H=None, models_S=None):
    """
    For gp_art.py — pixel synthesis models.
    Call after evolve_art_mono() or evolve_art_color().
    Pass the full model LIST (before paretoTournament), 
    or a single model — both are handled.
    """
    print("\n" + "█"*60)
    print("  PIXEL SYNTHESIS MODE — EVOLVED EQUATIONS")
    print("█"*60)

    # Handle both: a list of models OR a single already-picked model
    def _resolve(models):
        if models is None:
            return None
        # If it looks like a population list, pick best
        if isinstance(models, list) and len(models) > 0:
            first = models[0]
            # Single model: model[0] is the tree (not a list of models)
            if isinstance(first, list) and len(first) > 0 and \
               not isinstance(first[0], list):
                return _pick_best(models)
            else:
                # Already a single model passed directly
                return models
        return models

    best_V = _resolve(models_V)
    latex_V = print_equation_box("f_V(x,y)  [luminance / Value]", best_V)

    latex_H, latex_S = None, None
    if models_H is not None:
        best_H = _resolve(models_H)
        latex_H = print_equation_box("f_H(x,y)  [Hue]", best_H)
    if models_S is not None:
        best_S = _resolve(models_S)
        latex_S = print_equation_box("f_S(x,y)  [Saturation]", best_S)

    print("\n── LaTeX block (paste into paper) ───────────────────────")
    print("\\begin{align}")
    if latex_H:
        print(f"  f_H(x,y) &= {latex_H} \\\\")
    if latex_S:
        print(f"  f_S(x,y) &= {latex_S} \\\\")
    print(f"  f_V(x,y) &= {latex_V}")
    print("\\end{align}")

    return latex_V


# ================================================================
# DIAGNOSTIC TOOL — run this to debug what StackGP actually stores
# ================================================================

def diagnose_model(model, label="model"):
    """
    Prints the full internal structure of a StackGP model.
    Run this first to understand what you're working with.
    """
    print(f"\n── DIAGNOSTIC: {label} ──────────────────────────────")
    print(f"  type(model):     {type(model)}")

    if isinstance(model, list):
        print(f"  len(model):      {len(model)}")
        for i, part in enumerate(model):
            print(f"  model[{i}] type:  {type(part)}")
            if not callable(part):
                try:
                    print(f"  model[{i}] value: {str(part)[:120]}")
                except Exception:
                    print(f"  model[{i}] value: [unprintable]")

    print(f"\n  printGPModel output:")
    try:
        tree = _extract_tree(model)
        out = sgp.printGPModel(tree)
        print(f"    '{out}'")
    except Exception as e:
        print(f"    ERROR: {e}")
    print("─"*50)