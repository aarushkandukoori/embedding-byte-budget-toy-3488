# Spending a Fixed Byte Budget on Embedding Dimensions or Bits

A toy sweep on synthetic data that measures how recall changes when a fixed number of bytes per document is split between more dimensions and more bits per dimension.

Inspired by Atmakuri et al., SPECTER3: Embeddings for Scientific Search and Patent Retrieval (arXiv:2612.23488). This is a small toy illustration on synthetic data. It is not a reproduction of the paper,
it does not use the paper's data, and it says nothing about the paper's own results.

Project page: https://aarushkandukoori.github.io/embedding-byte-budget-toy-3488/

## Run it

    pip install numpy matplotlib
    python3 src/run_demo.py

It generates its own synthetic data with fixed seeds, runs in under a minute, prints a summary and writes
`results/results.json` and `results/figure.png`. Two runs give identical numbers.

## What it showed (synthetic data, one toy setup)

| result | value |
|---|---|
| Number of synthetic documents | 1000 |
| Number of synthetic queries | 300 |
| Random seed | 7 |
| Recall at 10, flat signal (0.0), 1 bit, 8 bytes | 0.4767 |
| Recall at 10, flat signal (0.0), 1 bit, 32 bytes | 0.99 |
| Recall at 10, flat signal (0.0), 8 bits, 8 bytes | 0.1067 |
| Recall at 10, middle signal (0.4), 1 bit, 8 bytes | 0.7533 |
| Recall at 10, middle signal (0.4), 1 bit, 32 bytes | 0.9733 |
| Recall at 10, middle signal (0.4), 8 bits, 8 bytes | 0.7367 |
| Recall at 10, steep signal (0.8), 1 bit, 8 bytes | 0.4033 |
| Recall at 10, steep signal (0.8), 1 bit, 32 bytes | 0.2833 |
| Recall at 10, steep signal (0.8), 8 bits, 8 bytes | 0.8633 |

- In this toy run, when every dimension carried the same signal, 1 bit per dimension scored best at all four byte budgets. At 8 bytes, recall at 10 was 0.477 with 1 bit and 0.107 with 8 bits.
- With the middle signal profile (decay 0.4), 2 or 4 bits scored best. At 8 bytes, 4 bits reached 0.910 and 2 bits reached 0.903, so the gap between them was small.
- With the steep profile (decay 0.8), the best choice was 4 bits at 4 and 8 bytes, and 8 bits at 16 and 32 bytes.
- In the steep profile, 1-bit codes got worse as bytes were added, going from 0.460 at 4 bytes to 0.283 at 32 bytes. In this setup, the added late dimensions are mostly noise.

## Limits

- All vectors and queries are synthetic. The signal profiles and the equal noise in every dimension were chosen by hand, and real embeddings may behave differently.
- The run uses one seed, 1000 documents and 300 queries, so small gaps between settings may not mean much.
- This does not use the paper's data, models or code. It is not a test of the paper's method or results.

## Proposal

A one-page proposal for a small follow-up project is in `docs/proposal.pdf`.

## License

MIT. Made by Aarush Kandukoori, Carnegie Mellon University. Contact: akanduko@andrew.cmu.edu
