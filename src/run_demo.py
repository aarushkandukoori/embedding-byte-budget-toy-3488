"""Entry point. Run from the repo root with: python3 src/run_demo.py

Toy illustration on synthetic data. It asks how to spend a fixed number of
bytes per document: on more dimensions, or on more bits per dimension.

Inspired by Atmakuri et al., SPECTER3: Embeddings for Scientific Search and
Patent Retrieval (arXiv:2612.23488). It uses no model, data or number from
that paper. Every design choice here belongs to the toy.

The simulation needs only the standard library. The figure uses matplotlib
when it is installed, and a small built-in PNG writer when it is not.
"""

import json
import time
from pathlib import Path

import figure
import simulate as sim

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


def print_summary(results):
    """Print one recall table per signal profile."""
    print("Toy illustration on synthetic data")
    print(
        "%d documents, %d queries, %d dimensions, seed %d"
        % (sim.N_DOCS, sim.N_QUERIES, sim.N_DIMS, sim.SEED)
    )
    print("Score: recall at %d for one known target per query" % sim.TOP_K)
    for decay in sim.DECAYS:
        block = results[decay]
        print()
        print("Signal decay %.1f" % decay)
        header = "".join("%8d B" % budget for budget in sim.BUDGETS)
        print("  bits per dim" + header)
        for bits in sim.BITS:
            row = "".join("%10.3f" % value for value in block["bits"][bits])
            print("  %12d%s" % (bits, row))
        best = []
        for i in range(len(sim.BUDGETS)):
            best.append(max(sim.BITS, key=lambda b: block["bits"][b][i]))
        print("  %12s%s" % ("best bits", "".join("%10d" % b for b in best)))
        print("  unquantized, all dimensions: %.3f" % block["full"])


def flat_results(results):
    """Pick a few numbers for results.json (flat, at most 12 keys)."""
    small = sim.BUDGETS.index(8)
    large = sim.BUDGETS.index(32)
    out = {
        "n_docs": sim.N_DOCS,
        "n_queries": sim.N_QUERIES,
        "seed": sim.SEED,
    }
    for decay in sim.DECAYS:
        bits = results[decay]["bits"]
        name = "decay%.1f" % decay
        out[name + "_1bit_8B"] = round(bits[1][small], 4)
        out[name + "_1bit_32B"] = round(bits[1][large], 4)
        out[name + "_8bit_8B"] = round(bits[8][small], 4)
    return out


def main():
    """Run the sweep, print it, and write the two result files."""
    start = time.time()
    results = sim.run_all()
    print_summary(results)

    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(str(RESULTS / "results.json"), "w") as handle:
        json.dump(flat_results(results), handle, indent=2)
        handle.write("\n")
    backend = figure.draw(results, str(RESULTS / "figure.png"))

    print()
    print("Wrote results/results.json")
    print("Wrote results/figure.png (drawn with %s)" % backend)
    print("Run time: %.1f seconds" % (time.time() - start))


if __name__ == "__main__":
    main()
