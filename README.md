# The Limits of PCA for Interpreting Binary Human Preferences

[Dataset (Hugging Face)](https://huggingface.co/datasets/chenneking/limits-of-pca) · [Paper (arXiv)](https://arxiv.org/abs/2612.38089)

Can PCA tell us why people prefer one answer over another? This repository contains the experiments from the paper. You can rebuild all nine figures from the saved results without a GPU or model API keys.

## Reproduce the figures

From a clone of this repository, use Python 3.12 or later and [uv](https://docs.astral.sh/uv/).

```sh
uv sync --locked
uv run hf download chenneking/limits-of-pca --repo-type dataset --local-dir ../limits-of-pca-data \
  --revision d4cc51b64e1b95a61e3a79e94ef5e817104db71d
uv run reproduce.py --bundle ../limits-of-pca-data --output output
```

The paper figures are written to `output/corrected/`. Add `--version submitted` to the last command to rebuild the original submission figures.

## Citation

```bibtex
@misc{limits_of_pca,
  title         = {The Limits of {PCA} for Interpreting Binary Human Preferences},
  author        = {Henneking, Carl-Leander},
  year          = {2026},
  eprint        = {2612.38089},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2612.38089}
}
```
