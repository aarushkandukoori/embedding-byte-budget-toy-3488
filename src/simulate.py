"""Synthetic embeddings, scalar quantization and recall.

Toy illustration on synthetic data. Standard library only.

Setup
  Document value in dimension j: Gaussian with spread proportional to
  j ** (-decay), scaled so the total variance is the same for every decay.
  Query: its target document plus Gaussian noise of equal size in every
  dimension. With a large decay the late dimensions are mostly noise.

Storage
  A budget of B bytes at b bits per dimension keeps the first 8 * B / b
  dimensions. All codes at one budget therefore have exactly the same size.
"""

import math
import random
from operator import mul

SEED = 7
N_DOCS = 1000
N_QUERIES = 300
N_DIMS = 256
NOISE = 2.0  # total noise spread divided by total signal spread
TOP_K = 10
DECAYS = (0.0, 0.4, 0.8)
BITS = (1, 2, 4, 8)
BUDGETS = (4, 8, 16, 32)  # bytes per document

# Step sizes (in units of the spread) that give a low squared error when a
# uniform quantizer with 2 ** bits levels is applied to Gaussian values.
STEP = {2: 0.9957, 4: 0.3352, 8: 0.0308}


def draw_base():
    """Draw the shared random numbers once, so all settings are paired."""
    rng = random.Random(SEED)
    docs = [[rng.gauss(0, 1) for _ in range(N_DIMS)] for _ in range(N_DOCS)]
    noise = [[rng.gauss(0, 1) for _ in range(N_DIMS)] for _ in range(N_QUERIES)]
    return docs, noise


def signal_profile(decay):
    """Spread of each dimension, scaled to a total variance of one."""
    raw = [(j + 1) ** (-decay) for j in range(N_DIMS)]
    total = math.sqrt(sum(r * r for r in raw))
    return [r / total for r in raw]


def make_vectors(base_docs, base_noise, decay):
    """Build documents and queries. Query i has document i as its target."""
    profile = signal_profile(decay)
    noise_sd = NOISE / math.sqrt(N_DIMS)
    docs = [[z * s for z, s in zip(row, profile)] for row in base_docs]
    queries = [
        [d + noise_sd * e for d, e in zip(doc, row)]
        for doc, row in zip(docs, base_noise)
    ]
    return docs, queries


def measured_spread(docs):
    """Root mean square of each dimension, measured on the documents."""
    return [math.sqrt(sum(x * x for x in col) / len(docs)) for col in zip(*docs)]


def quantize(vector, spread, bits, dims):
    """Round the first dims values to 2 ** bits levels and decode them."""
    half = 2 ** (bits - 1)
    out = []
    for x, s in zip(vector[:dims], spread):
        step = STEP[bits] * s
        level = max(-half, min(half - 1, math.floor(x / step)))
        out.append((level + 0.5) * step)
    return out


def sign_code(vector):
    """Pack the signs into one integer. Dimension 0 is the lowest bit."""
    code = 0
    for j, x in enumerate(vector):
        if x > 0:
            code |= 1 << j
    return code


def is_hit(scores, target):
    """Return 1 if the target is in the top K. A tie counts as half a place."""
    goal = scores[target]
    above = sum(1 for s in scores if s > goal)
    ties = scores.count(goal) - 1
    return 1 if above + ties / 2.0 < TOP_K else 0


def recall_by_cosine(docs, queries, cuts):
    """Recall with cosine similarity on the first c dimensions, c in cuts.

    The cuts are nested, so each one only adds the new block of dimensions.
    """
    blocks = []
    squared = [0.0] * len(docs)
    start = 0
    for stop in cuts:
        part = [d[start:stop] for d in docs]
        squared = [r + sum(map(mul, v, v)) for r, v in zip(squared, part)]
        inverse_norm = [1.0 / math.sqrt(r) for r in squared]
        blocks.append((start, stop, part, inverse_norm))
        start = stop

    hits = [0] * len(cuts)
    for target, query in enumerate(queries):
        dots = [0.0] * len(docs)
        for c, (low, high, part, inverse_norm) in enumerate(blocks):
            piece = query[low:high]
            dots = [d + sum(map(mul, piece, v)) for d, v in zip(dots, part)]
            # The query norm is the same for every document, so it is left out.
            scores = [d * w for d, w in zip(dots, inverse_norm)]
            hits[c] += is_hit(scores, target)
    return [h / float(len(queries)) for h in hits]


def recall_by_hamming(docs, queries, cuts):
    """Recall for 1 bit codes. Every kept dimension gets the same weight."""
    doc_codes = [sign_code(d) for d in docs]
    query_codes = [sign_code(q) for q in queries]
    recalls = []
    for dims in cuts:
        mask = (1 << dims) - 1
        kept = [code & mask for code in doc_codes]
        hits = 0
        for target, code in enumerate(query_codes):
            short = code & mask
            scores = [-bin(short ^ d).count("1") for d in kept]
            hits += is_hit(scores, target)
        recalls.append(hits / float(len(queries)))
    return recalls


def run_decay(base_docs, base_noise, decay):
    """Measure every bit width and budget for one signal profile."""
    docs, queries = make_vectors(base_docs, base_noise, decay)
    spread = measured_spread(docs)
    by_bits = {}
    for bits in BITS:
        cuts = [8 * budget // bits for budget in BUDGETS]
        if bits == 1:
            by_bits[bits] = recall_by_hamming(docs, queries, cuts)
            continue
        doc_values = [quantize(d, spread, bits, cuts[-1]) for d in docs]
        query_values = [quantize(q, spread, bits, cuts[-1]) for q in queries]
        by_bits[bits] = recall_by_cosine(doc_values, query_values, cuts)
    full = recall_by_cosine(docs, queries, [N_DIMS])[0]
    return {"bits": by_bits, "full": full}


def run_all():
    """Run the whole sweep. The result is keyed by decay."""
    base_docs, base_noise = draw_base()
    return {d: run_decay(base_docs, base_noise, d) for d in DECAYS}
