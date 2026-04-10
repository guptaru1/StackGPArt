#!/usr/bin/env python
# read_equation.py
#
# STANDALONE equation reader for StackGP models.
# Does NOT use printGPModel — directly interprets the stack.
# 
# Just call:   read_model(model_f1, "f1")
#              read_model(model_f2, "f2")

import numpy as np
import sympy as sym
import inspect, copy

from StackGP import (
    add, sub, mult, protectDiv, exp, sqrt, sqrd,
    inv, neg, sin, cos, tan, arccos, arcsin, arctan,
    tanh, log, abs1
)

# =============================================================================
#  STEP 1: Map every numeric operator → its sympy equivalent
# =============================================================================

x0, x1, x2, x3, x4, x5 = sym.symbols('x y r theta tr sin_theta_r')

OP_TO_SYMPY = {
    add:        lambda a, b: a + b,
    sub:        lambda a, b: a - b,
    mult:       lambda a, b: a * b,
    protectDiv: lambda a, b: a / b,
    exp:        lambda a: sym.exp(a),
    sqrt:       lambda a: sym.sqrt(a),
    sqrd:       lambda a: a**2,
    inv:        lambda a: 1 / a,
    neg:        lambda a: -a,
    sin:        lambda a: sym.sin(a),
    cos:        lambda a: sym.cos(a),
    tan:        lambda a: sym.tan(a),
    arccos:     lambda a: sym.acos(a),
    arcsin:     lambda a: sym.asin(a),
    arctan:     lambda a: sym.atan(a),
    tanh:       lambda a: sym.tanh(a),
    log:        lambda a: sym.log(a),
    abs1:       lambda a: sym.Abs(a),
}

# Add art-specific ops if they exist in the renderer file
try:
    from gp_art_renderer import sawtooth, triangle_wave, div_safe, fold, wedge
    OP_TO_SYMPY[div_safe]       = lambda a, b: a / b
    OP_TO_SYMPY[fold]           = lambda a: sym.Abs(sym.sin(sym.pi * a))
    OP_TO_SYMPY[wedge]          = lambda a, b: sym.sin(a) / (sym.Abs(b) + sym.Rational(1,10))
    OP_TO_SYMPY[sawtooth]       = lambda a: 2*(a/2 - sym.floor(a/2 + sym.Rational(1,2)))
    OP_TO_SYMPY[triangle_wave]  = lambda a: 2*sym.Abs(2*(a/2 - sym.floor(a/2 + sym.Rational(1,2)))) - 1
except ImportError:
    pass  # art ops not available — fine


# =============================================================================
#  STEP 2: Map variable index → sympy symbol
#  Your grid has 6 inputs: x, y, r, theta, theta*r, sin(theta)*r
# =============================================================================

VAR_SYMBOLS = {
    0: sym.Symbol('x'),
    1: sym.Symbol('y'),
    2: sym.Symbol('r'),
    3: sym.Symbol('theta'),
    4: sym.Symbol('t_r'),          # theta * r
    5: sym.Symbol('s_theta_r'),    # sin(theta)*r
}


def get_var_index(var_fn):
    """
    Extract which variable index a variableSelect lambda selects.
    variableSelect(n) returns lambda variables: variables[n]
    We call it with a list [0,1,2,...] to find out which index it picks.
    """
    try:
        probe = list(range(20))
        result = var_fn(probe)
        if isinstance(result, int) and 0 <= result < len(VAR_SYMBOLS):
            return result
    except Exception:
        pass
    return None


def resolve_leaf(v):
    """
    Turn a variable stack entry into a sympy expression.
    Handles: variableSelect lambdas, numeric constants, callables.
    """
    if callable(v):
        # Try variableSelect probe
        idx = get_var_index(v)
        if idx is not None and idx in VAR_SYMBOLS:
            return VAR_SYMBOLS[idx]
        # Try calling it (e.g. ranReal, random constant)
        try:
            val = float(v())
            return sym.Float(round(val, 4))
        except Exception:
            return sym.Symbol('c')
    elif isinstance(v, (int, float, np.floating, np.integer)):
        return sym.Float(round(float(v), 4))
    elif isinstance(v, sym.Expr):
        return v
    else:
        return sym.Symbol('c')


# =============================================================================
#  STEP 3: Stack evaluator — direct symbolic execution
# =============================================================================

def stack_to_sympy(model):
    """
    Directly evaluate the StackGP model symbolically.
    Returns a sympy expression or None on failure.
    """
    ops  = model[0]   # operator stack (numpy array)
    vars = model[1]   # variable/constant stack (list)

    sym_stack = []    # computation stack (sympy exprs)
    var_idx   = 0     # pointer into vars

    for op in ops:
        if op == "pop":
            # Push next variable/constant onto stack
            if var_idx < len(vars):
                leaf = resolve_leaf(vars[var_idx])
                sym_stack.append(leaf)
                var_idx += 1
            else:
                sym_stack.append(sym.Symbol('c'))

        elif callable(op):
            sym_fn = OP_TO_SYMPY.get(op, None)
            if sym_fn is None:
                # Unknown op — treat as identity
                sym_stack.append(sym_stack[-1] if sym_stack else sym.Integer(0))
                continue

            arity = len(inspect.signature(op).parameters)

            # Pull arguments off the stack (need arity args)
            while len(sym_stack) < arity and var_idx < len(vars):
                leaf = resolve_leaf(vars[var_idx])
                sym_stack.append(leaf)
                var_idx += 1

            if len(sym_stack) < arity:
                continue  # not enough args — skip

            args = []
            for _ in range(arity):
                args.insert(0, sym_stack.pop())

            try:
                result = sym_fn(*args)
                sym_stack.append(result)
            except Exception as e:
                # Push a placeholder rather than crashing
                sym_stack.append(sym.Integer(0))
        else:
            # Shouldn't happen — skip
            pass

    if sym_stack:
        return sym_stack[-1]
    return None


# =============================================================================
#  STEP 4: The function you actually call
# =============================================================================

def read_model(model, label="f", simplify=False, print_latex=True):
    """
    Print the equation for a GP model.
    
    Parameters
    ----------
    model      : GP model from evolve()
    label      : name string, e.g. "f1", "f2"
    simplify   : attempt sympy simplification (slow for complex exprs)
    print_latex: also print the LaTeX string
    
    Returns
    -------
    expr : sympy expression (or None)
    """
    print(f"\n{'='*65}")
    print(f"  Equation: {label}(x, y)")
    print(f"{'='*65}")

    expr = stack_to_sympy(model)

    if expr is None:
        print("  Could not extract equation.")
        print(f"{'='*65}\n")
        return None

    print(f"\n  Sympy:\n    {expr}")

    if simplify:
        try:
            expr_s = sym.simplify(expr)
            print(f"\n  Simplified:\n    {expr_s}")
            expr = expr_s
        except Exception:
            print("  (simplification skipped)")

    if print_latex:
        try:
            ltx = sym.latex(expr)
            print(f"\n  LaTeX (paste into paper):\n    ${ltx}$")
        except Exception as e:
            print(f"  LaTeX failed: {e}")

    from StackGP import stackGPModelComplexity
    print(f"\n  Nodes: {stackGPModelComplexity(model)}")
    print(f"{'='*65}\n")
    return expr


def read_both(model_f1, model_f2, simplify=False):
    """Read and print both f1 and f2. Returns (expr1, expr2)."""
    e1 = read_model(model_f1, label="f1", simplify=simplify)
    e2 = read_model(model_f2, label="f2", simplify=simplify)
    return e1, e2

def safe_consts():
    """
    Use this instead of:  consts = [np.pi, np.e, lambda: np.random.uniform(-2,2)]
    
    The lambda causes printGPModel to return NaN because sympy
    can't trace through an unevaluated callable.
    
    Solution: use ranReal from StackGP (which is already handled),
    or pre-sample a fixed set of constants.
    """
    # Option A: use fixed numeric constants (safest for symbolic printing)
    fixed_consts = [np.pi, np.e, 0.5, -1.0, 2.0, -2.0, 0.1, 3.0]

    # Option B: pre-sample randoms at init time (not at eval time)
    random_consts = [float(np.random.uniform(-2, 2)) for _ in range(8)]

    return fixed_consts + random_consts


