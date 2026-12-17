"""Draw the recall curves, with or without matplotlib.

Toy illustration on synthetic data. Both drawing paths show the same numbers.
"""

import simulate as sim
from tiny_png import Canvas

TITLE = "Recall at a fixed byte budget (synthetic data)"
X_LABEL = "Bytes per document"
Y_LABEL = "Recall at %d" % sim.TOP_K
FULL_LABEL = "Unquantized (%d dims)" % sim.N_DIMS

# bits: (gray level from 0 to 255, dash pattern or None, marker name)
STYLES = {
    1: (0, None, "circle"),
    2: (110, (4, 3), "square"),
    4: (70, (8, 4), "triangle"),
    8: (0, (2, 3), "diamond"),
}
FULL_SHADE = 150
MPL_MARKERS = {"circle": "o", "square": "s", "triangle": "^", "diamond": "D"}


def bits_label(bits):
    """Legend text for one bit width."""
    return "1 bit" if bits == 1 else "%d bits" % bits


def panel_title(decay):
    """Name the flattest and the steepest profile."""
    if decay == min(sim.DECAYS):
        return "Decay %.1f (flat)" % decay
    if decay == max(sim.DECAYS):
        return "Decay %.1f (steep)" % decay
    return "Decay %.1f" % decay


def draw(results, path):
    """Write the figure and return the name of the drawing method."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:  # missing or broken install, so use the built-in writer
        draw_builtin(results, path)
        return "the built-in PNG writer"
    draw_matplotlib(plt, results, path)
    return "matplotlib"


def draw_matplotlib(plt, results, path):
    """Three panels, one per signal profile, at 900 by 600 pixels."""
    count = len(sim.DECAYS)
    fig, axes = plt.subplots(1, count, figsize=(7.5, 5.0), sharey=True)
    places = list(range(len(sim.BUDGETS)))
    for ax, decay in zip(axes, sim.DECAYS):
        block = results[decay]
        ax.axhline(
            block["full"], color=str(FULL_SHADE / 255.0), lw=1.5, label=FULL_LABEL
        )
        for bits in sim.BITS:
            shade, dash, marker = STYLES[bits]
            ax.plot(
                places,
                block["bits"][bits],
                color=str(shade / 255.0),
                linestyle="-" if dash is None else (0, dash),
                marker=MPL_MARKERS[marker],
                markersize=5,
                label=bits_label(bits),
            )
        ax.set_xticks(places)
        ax.set_xticklabels([str(b) for b in sim.BUDGETS])
        ax.set_ylim(0, 1.04)
        ax.set_title(panel_title(decay), fontsize=10)
        ax.set_xlabel(X_LABEL, fontsize=9)
        ax.grid(True, color="0.9")
    axes[0].set_ylabel(Y_LABEL, fontsize=9)
    fig.suptitle(TITLE, fontsize=12)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=8)
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    fig.savefig(path, dpi=120)
    plt.close(fig)


def draw_builtin(results, path):
    """The same three panels, drawn pixel by pixel."""
    canvas = Canvas(900, 600)
    canvas.text_centered(450, 20, TITLE)
    top, bottom, width = 90, 460, 250

    def to_y(value):
        """Map a recall between 0 and 1.04 to a pixel row."""
        return int(round(bottom - (bottom - top) * value / 1.04))

    for p, decay in enumerate(sim.DECAYS):
        left = 80 + p * 270
        right = left + width
        block = results[decay]
        canvas.text_centered((left + right) // 2, 66, panel_title(decay))
        for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
            row = to_y(tick)
            canvas.line(left, row, right, row, shade=225, thick=1)
            if p == 0:
                canvas.text(26, row - 7, "%.2f" % tick)

        gap = (width - 50) / float(len(sim.BUDGETS) - 1)
        columns = [int(left + 25 + gap * i) for i in range(len(sim.BUDGETS))]
        for column, budget in zip(columns, sim.BUDGETS):
            canvas.line(column, bottom, column, bottom + 5, thick=1)
            canvas.text_centered(column, bottom + 10, str(budget))
        canvas.text_centered((left + right) // 2, bottom + 35, X_LABEL)

        row = to_y(block["full"])
        canvas.line(left, row, right, row, shade=FULL_SHADE)
        for bits in sim.BITS:
            shade, dash, marker = STYLES[bits]
            points = list(zip(columns, [to_y(v) for v in block["bits"][bits]]))
            for a, b in zip(points, points[1:]):
                canvas.line(a[0], a[1], b[0], b[1], shade=shade, dash=dash)
            for x, y in points:
                canvas.marker(x, y, marker, shade)

        # Frame of the panel.
        canvas.line(left, top, right, top, thick=1)
        canvas.line(left, bottom, right, bottom, thick=1)
        canvas.line(left, top, left, bottom, thick=1)
        canvas.line(right, top, right, bottom, thick=1)

    canvas.text(4, 350, Y_LABEL, vertical=True)
    draw_builtin_legend(canvas, 25, 552)
    canvas.save(path)


def draw_builtin_legend(canvas, x, y):
    """One row of line samples with their names."""
    entries = [(bits_label(b),) + STYLES[b] for b in sim.BITS]
    entries.append((FULL_LABEL, FULL_SHADE, None, None))
    for label, shade, dash, marker in entries:
        canvas.line(x, y + 7, x + 40, y + 7, shade=shade, dash=dash)
        if marker is not None:
            canvas.marker(x + 20, y + 7, marker, shade)
        canvas.text(x + 46, y, label)
        x += 46 + canvas.text_width(label) + 20
