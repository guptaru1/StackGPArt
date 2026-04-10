
import numpy as np
import matplotlib
matplotlib.use('Agg')   # no display needed — saves directly to file
import matplotlib.pyplot as plt
from matplotlib.colors import hsv_to_rgb

# Adjust paths if needed
from gp_art import (
    make_pixel_grid,
    normalize_channel,
    art_fitness,
    art_ops,
    evolve_art_mono       # pixel mode uses this
)
from gp_art_v2 import (
    make_point_grid,
    norm01,
    fitness_fractal,
    samila_displace,
    evolve_two_trees      # scatter mode uses this
)
from StackGP import (
    evaluateGPModel, evolve, paretoTournament,
    stackGPModelComplexity
)


def _pick_best(models):
    """
    Pick best model from Pareto front — avoids trivial f=0 or f=r.
    Filters for complexity > 3, then picks lowest fitness score.
    """
    pareto = paretoTournament(models)
    # m[2][0] = fitness score, m[2][1] = complexity
    candidates = [m for m in pareto if m[2][1] > 3]
    if not candidates:
        candidates = pareto
    return min(candidates, key=lambda m: m[2][0])


def render_evolution_grid_dual(
        generations_to_capture=[1, 5, 20, 50, 100],
        resolution_dev=64,        # small for fast evolution
        resolution_render=128,    # larger for nicer snapshots
        pop_size=60,
        hue=0.55,                 # pixel mode colour (0.55=teal)
        saturation=0.7,
        save_path="evolution_dual.png", save_clean=True):
    """
    Produces a 2-row figure:
      Row 1: Pixel synthesis snapshots (gp_art style)
      Row 2: Point displacement snapshots (gp_art_v2 / Samila style)
    Each column is a generation checkpoint.
    Perfect for a CVPR paper figure showing evolution over time.
    """

    ops    = art_ops()
    consts = [np.pi, np.e, lambda: np.random.uniform(-2, 2)]

    # ── Shared evolution state ────────────────────────────────────
    # Both modes evolve independently; we track cumulative gens
    # by running evolve() incrementally.

    pixel_snapshots   = []   # list of (gen, H×W×3 image)
    scatter_snapshots = []   # list of (gen, H×W×3 image)

    prev_gen = 0

    # ── PIXEL MODE setup ─────────────────────────────────────────
    pixel_grid  = make_pixel_grid(resolution_dev)
    pixel_dummy = np.zeros(resolution_dev * resolution_dev)

    # ── SCATTER MODE setup ───────────────────────────────────────
    scatter_grid_dict = make_point_grid(resolution_dev)
    scatter_input     = scatter_grid_dict['input']
    scatter_dummy     = np.zeros(len(scatter_grid_dict['x']))

    # Accumulate populations across steps
    pixel_models   = None
    scatter_f1     = None
    scatter_f2     = None

    for target_gen in generations_to_capture:
        gens_this_step = target_gen - prev_gen
        if gens_this_step < 1:
            gens_this_step = 1

        print(f"\n── Evolving to generation {target_gen} "
              f"({gens_this_step} steps) ──")

        # ── Evolve PIXEL model (V channel only) ──────────────────
        pixel_result = evolve(
            pixel_grid, pixel_dummy,
            generations=gens_this_step,
            popSize=pop_size,
            ops=ops,
            const=consts,
            modelEvaluationMetrics=[art_fitness,
                                     stackGPModelComplexity],
            align=False,
            maxComplexity=30
        )
        pixel_models = (pixel_result[0]
                        if isinstance(pixel_result, tuple)
                        else pixel_result)
        best_pixel = _pick_best(pixel_models)

        # Render pixel snapshot at higher resolution
        render_grid = make_pixel_grid(resolution_render)
        V_vals = normalize_channel(
            evaluateGPModel(best_pixel, render_grid)
        ).reshape(resolution_render, resolution_render)
        hsv = np.stack([
            np.full_like(V_vals, hue),
            np.full_like(V_vals, saturation),
            V_vals
        ], axis=-1)
        pixel_img = hsv_to_rgb(hsv)
        pixel_snapshots.append((target_gen, pixel_img))
        print(f"  [pixel]   captured gen {target_gen}")

        # ── Evolve SCATTER f1 ─────────────────────────────────────
        scatter_result_f1 = evolve(
            scatter_input, scatter_dummy,
            generations=gens_this_step,
            popSize=pop_size,
            ops=ops,
            const=consts,
            modelEvaluationMetrics=[art_fitness,
                                     stackGPModelComplexity],
            align=False,
            maxComplexity=30
        )
        f1_models = (scatter_result_f1[0]
                     if isinstance(scatter_result_f1, tuple)
                     else scatter_result_f1)
        scatter_f1 = _pick_best(f1_models)

        # ── Evolve SCATTER f2 ─────────────────────────────────────
        scatter_result_f2 = evolve(
            scatter_input, scatter_dummy,
            generations=gens_this_step,
            popSize=pop_size,
            ops=ops,
            const=consts,
            modelEvaluationMetrics=[fitness_fractal,
                                     stackGPModelComplexity],
            align=False,
            maxComplexity=30
        )
        f2_models = (scatter_result_f2[0]
                     if isinstance(scatter_result_f2, tuple)
                     else scatter_result_f2)
        scatter_f2 = _pick_best(f2_models)

        # Render scatter snapshot
        render_scatter_dict = make_point_grid(resolution_render)
        try:
            px, py, f1v, f2v = samila_displace(
                scatter_f1, scatter_f2,
                render_scatter_dict,
                mode='F1_VS_F2'
            )
            # Draw scatter to offscreen figure → convert to array
            fig_tmp, ax_tmp = plt.subplots(
                figsize=(2, 2), facecolor='black',
                dpi=resolution_render // 2)
            ax_tmp.set_facecolor('black')
            color_vals = norm01(f1v)
            ax_tmp.scatter(px, py,
                           c=color_vals, cmap='inferno',
                           s=0.4, alpha=0.7, linewidths=0)
            ax_tmp.set_aspect('equal')
            ax_tmp.axis('off')
            plt.tight_layout(pad=0)
            fig_tmp.canvas.draw()

            # ── Convert figure to numpy array ────────────────────
            buf = np.frombuffer(
                fig_tmp.canvas.tostring_rgb(), dtype=np.uint8)
            w, h = fig_tmp.canvas.get_width_height()
            scatter_img = buf.reshape(h, w, 3) / 255.0
            plt.close(fig_tmp)

        except Exception as e:
            print(f"  [scatter] render error at gen {target_gen}: {e}")
            # Fallback: black image
            scatter_img = np.zeros(
                (resolution_render, resolution_render, 3))

        scatter_snapshots.append((target_gen, scatter_img))
        print(f"  [scatter] captured gen {target_gen}")

        prev_gen = target_gen

    n_cols = len(generations_to_capture)
    # ══════════════════════════════════════════════════════════════
    # VERSION 1: WITH TEXT (for slides, workshop posters, talks)
    # ══════════════════════════════════════════════════════════════
    fig, axes = plt.subplots(
        2, n_cols,
        figsize=(n_cols * 3, 6.5),
        facecolor='black'
    )

    row_labels = ["Pixel Synthesis\n(HSV direct)",
                  "Point Displacement\n(Samila-style)"]

    for row, (snapshots, label) in enumerate(
            zip([pixel_snapshots, scatter_snapshots], row_labels)):
        for col, (gen, img) in enumerate(snapshots):
            ax = axes[row, col]
            ax.imshow(img, interpolation='bilinear', aspect='equal')
            ax.axis('off')
            if row == 0:
                ax.set_title(f"Gen {gen}",
                             color='white', fontsize=10,
                             fontweight='bold', pad=5)
        axes[row, 0].set_ylabel(label,
                                color='white', fontsize=9,
                                rotation=90, labelpad=8)

    #plt.suptitle("StackGP Art Evolution: Two Rendering Paradigms",
                # color='white', fontsize=12, fontweight='bold', y=1.01)
    plt.tight_layout(pad=0.4)
    plt.savefig(save_path, dpi=200,
                bbox_inches='tight', facecolor='black')
    print(f"Saved with text → {save_path}")
    plt.close()

    # ══════════════════════════════════════════════════════════════
    # VERSION 2: CLEAN / NO TEXT (for LaTeX \includegraphics)
    # Caption in LaTeX will describe rows and columns.
    # Each image is tightly cropped with zero padding.
    # ══════════════════════════════════════════════════════════════
    if save_clean:
        clean_path = save_path.replace('.png', '_clean.png')

        fig2, axes2 = plt.subplots(
            2, n_cols,
            figsize=(n_cols * 2.5, 5.0),  # slightly smaller
            facecolor='black'
        )
        # Remove ALL spacing between subplots
        fig2.subplots_adjust(
            left=0, right=1,
            top=1, bottom=0,
            wspace=0.02,   # tiny gap between columns
            hspace=0.02    # tiny gap between rows
        )

        for row, snapshots in enumerate(
                [pixel_snapshots, scatter_snapshots]):
            for col, (gen, img) in enumerate(snapshots):
                ax = axes2[row, col]
                ax.imshow(img, interpolation='bilinear',
                          aspect='equal')
                ax.set_xticks([])
                ax.set_yticks([])
                # Keep a thin white border between panels
                for spine in ax.spines.values():
                    spine.set_edgecolor('white')
                    spine.set_linewidth(0.5)

        plt.savefig(clean_path, dpi=300,   # higher DPI for print
                    bbox_inches='tight',
                    facecolor='black',
                    pad_inches=0.02)
        print(f"Saved clean (no text) → {clean_path}")
        plt.close()

        # ── Also save INDIVIDUAL panels for maximum flexibility ──
        # Sometimes CVPR reviewers prefer subfigures side by side
        # controlled entirely in LaTeX via \subcaptionbox or minipage
        for row, (snapshots, mode_name) in enumerate(zip(
                [pixel_snapshots, scatter_snapshots],
                ['pixel', 'scatter'])):
            for col, (gen, img) in enumerate(snapshots):
                fig_single, ax_single = plt.subplots(
                    1, 1,
                    figsize=(2.5, 2.5),
                    facecolor='black'
                )
                fig_single.subplots_adjust(
                    left=0, right=1, top=1, bottom=0)
                ax_single.imshow(img, interpolation='bilinear',
                                 aspect='equal')
                ax_single.axis('off')
                single_path = save_path.replace(
                    '.png',
                    f'_{mode_name}_gen{gen:04d}.png'
                )
                plt.savefig(single_path, dpi=300,
                            bbox_inches='tight',
                            facecolor='black',
                            pad_inches=0)
                plt.close()
                print(f"  Saved panel → {single_path}")

        # ── Print final evolved equations ─────────────────────────────
    # These print after the last generation snapshot is captured
    print("\n" + "="*50)
    print("FINAL EVOLVED EQUATIONS (paste into LaTeX)")
    print("="*50)

    from equation_printer import print_scatter_equations
    # scatter_f1 and scatter_f2 are the last evolved models
    print_scatter_equations(scatter_f1, scatter_f2)

    # For pixel mode, best_pixel is the last V model
    print("\n── Pixel Mode (V channel) ───────────────────────")
    from equation_printer import print_pixel_equations  
    # Need to wrap best_pixel back into a list for the function
    print_pixel_equations([best_pixel])

    return fig



# ── Run ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    render_evolution_grid_dual(
        generations_to_capture=[1, 5, 20, 50, 100],
        resolution_dev=128,
        resolution_render=256,
        pop_size=60,
        hue=0.55,          # teal — change to 0.17 for olive
        saturation=0.7,
        save_path="fig_evolution_dual.png"
    )
