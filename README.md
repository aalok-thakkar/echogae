# echogae

Reproduction of Alatawi, Sheth, and Liu (2023), [*Quantifying the Echo Chamber Effect: An Embedding Distance-based Approach*](https://arxiv.org/abs/2307.04668), submitted to [ReScience C](https://rescience.github.io/).

The reproduction classification is **Rp** (same code, same raw inputs, with only a minimal fitting-seed patch applied to the released source). Under the released code's averaging rule, ten fits reproduce the paper's SXSW (0.467 vs 0.465) and abortion (0.619 vs 0.626) values within one standard deviation; gun control and Super Bowl do not, but all four topics lie within 0.03 of the values stored in the released notebook. The reproduction also documents four deviations from the original paper:

1. The released notebook's stored scores differ from the paper's Table II on three of four topics.
2. The paper's Equation 4 averages communities, while the notebook averages users, and both are called ECS.
3. Under Equation 4, the paper's polarising-minus-non-polarising contrast falls from +0.131 to +0.036 and reverses sign in 22 of 90 seed configurations.
4. The community sizes in the paper's Table I do not match the release's partition on three topics; for SXSW the paper lists six communities and the release gives five.

The paper draft is at [rescience-draft/article.pdf](rescience-draft/article.pdf). The ReScience C call, the submission checklist and the open items are in [rescience-draft/SUBMISSION.md](rescience-draft/SUBMISSION.md). The corresponding author is Vedant Gautam.

## Repository layout

```
rescience-draft/            ReScience C manuscript (LaTeX + metadata)
experiments/validation/     reproduction protocol, pinned source, lock, and results
scripts/                    setup, run, verification, and figure scripts
```

Two directories are gitignored and populated on first run:
- `experiments/vendor/` holds the pinned clone of the EchoGAE release (`scripts/setup.sh`).
- `experiments/build/venv_clean/` holds the isolated Python environment used for validation.

## Reproducing the study

The reproduction runs end to end on a single machine with Python 3.13, `make`, `xelatex`, `biber`, `git`, and `curl`.

1. **Clone this repository and the pinned EchoGAE release.**
   ```bash
   git clone https://github.com/aalok-thakkar/echogae
   cd echogae
   bash scripts/setup.sh
   ```
   The setup script clones [`faalatawi/echo-chamber-score`](https://github.com/faalatawi/echo-chamber-score) into `experiments/vendor/echo-chamber-score` and checks it out at commit `0626330`. All twelve raw graph, tweet, and label files are verified against the release's Git blob hashes.

2. **Create the pinned Python environment.**
   ```bash
   python3 -m venv experiments/build/venv_clean
   experiments/build/venv_clean/bin/python -m pip install -r experiments/validation/requirements.lock
   experiments/build/venv_clean/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('sentence-transformers/all-MiniLM-L6-v2', revision='1110a243fdf4706b3f48f1d95db1a4f5529b4d41')"
   experiments/build/venv_clean/bin/python -m nltk.downloader stopwords
   ```

3. **Regenerate text features and run the crossed-seed validation.**
   ```bash
   experiments/build/venv_clean/bin/python scripts/run_echo_validation.py
   ```
   Outputs land in `experiments/validation/results/` as one JSON per topic, plus the design-level summary and the independent-environment checks.

4. **Build the paper.**
   ```bash
   cd rescience-draft
   make article
   ```
   Produces `article.pdf`.

## Study design

The validation protocol is specified in [experiments/validation/protocol.md](experiments/validation/protocol.md). The seed-parameterisation patch applied to the release is at [experiments/validation/seed_parameterization.patch](experiments/validation/seed_parameterization.patch). Source and raw-input hashes are at [experiments/validation/upstream/manifest.json](experiments/validation/upstream/manifest.json).

Each primary run is a crossing of ten Louvain seeds (42–51, resolution 0.05) and ten fitting seeds (42–51). Both graph-level averages ($S_{\mathrm{user}}$, $S_{\mathrm{community}}$) are computed on every seed pair. The notebook's own configuration corresponds to the cell at Louvain seed 42, fitting seed 42. One-community partitions are recorded as undefined rather than assigned a value.

The structural experiment applies two rewiring operations to the seed-42 partition: a closure-targeted swap that preserves every user's number of neighbours in every original community and reduces triangle count, and a degree-only swap that permits community connections to change. Each condition uses five graph realisations and three fits per realisation. The encoder is retrained on every graph.

## Classification

Rp (reproduction): same code, same raw inputs, minimal seed patch. Under the released code's averaging rule, SXSW and abortion match the paper within one standard deviation across ten fitting seeds; gun control and Super Bowl do not, but all four topics lie within 0.03 of the released notebook's stored values.

## Communication with the original authors

The draft is sent to the original paper's corresponding author before submission. Any reply will be reported in the revised version of the article.

## Licence

The paper (everything under `rescience-draft/` except the template files, which keep their own licences) is released under the Creative Commons Attribution 4.0 International licence (CC BY 4.0), matching ReScience C policy.

The reproduction code and scripts in `experiments/` and `scripts/` are released under the MIT licence. See `LICENSE-CODE`.

The upstream EchoGAE source retained under `experiments/vendor/echo-chamber-score/` is the authors' own code under its original licence; see that directory's `LICENSE` for terms.

## Citing

```bibtex
@article{GautamThakkar2027ReScienceECS,
  author  = {Vedant Gautam and Aalok Thakkar},
  title   = {Reproducing the {EchoGAE} Echo Chamber Score},
  journal = {ReScience C},
  year    = {2027},
  note    = {Submitted}
}
```
