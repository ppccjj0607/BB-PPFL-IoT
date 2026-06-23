#  Blockchain-Backed Federated Learning with CKKS Homomorphic Encryption

A research sandbox for **Byzantine-robust federated learning (FL)** that combines
**clustering / Krum / LSFL defenses**, **CKKS homomorphic encryption** (via
[TenSEAL](https://github.com/OpenMined/TenSEAL)), and an **on-chain audit trail**
(gradient/similarity hashes + a reputation system) on a local Ethereum chain.

---

## Repository layout

```
.
├── attack.py            # shared attack module (the only file imported by others)
├── main.py              # headline scheme: CKKS + on-chain hashes + clustering
├── new*.py              # variants of the full encrypted on-chain pipeline
├── *_krum*.py           # Krum / Multi-Krum defenses
├── *_my*.py             # cosine-similarity clustering defense
├── *_mom*.py            # clustering + median-of-means (MoM) aggregation
├── *LSFL*.py            # LSFL local-density defense
├── *baseline*.py        # plain FedAvg, no defense (control)
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Architecture (the `main.py` / `new*.py` family)

The encrypted on-chain pipeline splits one training round across three
collaborating roles that model distinct trust domains:

- **`ModelRepository`** — one per client account. Trains a local `CNNModel` on its
  data shard, encrypts the flattened gradient with the **public** CKKS context,
  hashes it, posts the hash on-chain (`uploadGradientHash`), then ships the
  ciphertext to the elected committee member over a small Flask server
  (port `5000 + (int(account, 16) % 55000)`).
- **`OffchainAggregator`** — runs on the committee node and holds **only the
  public** CKKS context. Verifies each ciphertext against its on-chain hash,
  homomorphically normalizes the gradients, computes the encrypted pairwise
  cosine-similarity matrix, publishes the matrix hash on-chain, and forwards the
  encrypted similarities to the `SimilarityProcessor`.
- **`SimilarityProcessor`** — holds the **secret** CKKS context (modelling a
  TEE / threshold-decryption authority). Decrypts the similarity matrix,
  re-verifies its hash, clusters clients (Spectral for non-IID, Agglomerative for
  IID), labels the largest cluster as honest, decrypts the aggregated gradient,
  and applies it to the global model.

The CKKS context is created once and serialized into two byte-strings
(`public_context`, `secret_context`); the public/secret split is enforced by
which string each role receives. **Do not pass the secret context to the
aggregator.**

The non-encrypted scripts (`*krum*`, `*my*`, `*mom*`, `*LSFL*`, `*baseline*`) run
the same FL loop in plaintext, differing only in the aggregation/defense rule.

---

## Installation

```bash
# (recommended) create an isolated environment
python -m venv .venv
# Windows:  .venv\Scripts\activate
# Linux:    source .venv/bin/activate

pip install -r requirements.txt
```

`torch`/`torchvision` are pinned to CPU/GPU-agnostic versions; if you need a
specific CUDA build, install it from https://pytorch.org first, then run
`pip install -r requirements.txt` for the rest.

---

## Running an experiment

Each script is launched directly:

```bash
python main.py
# or
python krum_100.py
```

A run writes per-round test accuracy to an `*.xlsx` workbook via `openpyxl` +
`FileLock`. The target file, sheet and column are hard-coded inside each
script's `write_to_column_*` helper — different scripts deliberately write to
**different columns of the same workbook** so results can be compared
side-by-side. When adding a new variant, copy this pattern and pick an unused
column rather than overwriting an existing one.

The global model is persisted to `global_model*.pth`. Most scripts have their
`cleanup_previous_models()` call **commented out**, so a re-run continues
training from the on-disk model — delete the `.pth` file (or uncomment the call)
to start fresh.

---

## Notes & limitations

- This is a collection of **standalone research scripts**, not a packaged
  library: no `__init__.py`, no test suite, no CI. Treat each file as its own
  program.
- Several identifiers, comments and original file names are in Chinese; they are
  preserved intentionally.
- The CNN architecture is **duplicated** in every script — if you change it,
  change every copy.

---

## License

Released under the [MIT License](LICENSE). Update the copyright holder line in
`LICENSE` to your name/organization before publishing.
