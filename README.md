# ZeroEDplus

Research source snapshot for the ZeroED* / ZeroEDplus error-detection
pipeline. The main experiment entry point in this snapshot is
`main_20260702.py`.

This repository contains source code only. Datasets, FastText model weights,
the third-party Raha checkout, generated results, and API credentials are not
committed.

## Included source

| File | Purpose |
| --- | --- |
| `main_20260702.py` | Main experiment and detection pipeline |
| `utility.py` | LLM client helpers, logging, timing, and shared utilities |
| `memory.py` | Rule-memory persistence |
| `feature.py` | Statistical, semantic, and clustering feature helpers |
| `measure_Sep9.py` | Detection evaluation metrics |
| `distri_analys.py` | Data-distribution analysis |
| `get_rel_attrs.py` | Related-attribute selection |
| `prompt_gen.py` | Prompt templates |

## Setup

Python 3.10 is recommended. Install the dependencies required by the modules
you run, including `openai`, `numpy`, `pandas`, `scikit-learn`, `PyYAML`,
`torch`, `tqdm`, `fasttext`, and `kneed`.

Set the API key in the environment instead of editing source files:

```powershell
$env:SILICONFLOW_API_KEY = "your-key"
python main_20260702.py --config run_config.yaml
```

For key rotation, `ZEROED_API_KEYS` accepts a comma-separated list and takes
precedence over `SILICONFLOW_API_KEY` in the legacy LLM helper.

Local-model mode additionally recognizes `ZEROED_LOCAL_API_KEY` and
`ZEROED_LOCAL_MODEL`.

## Data and weights

The upstream preprocessing code expects:

- datasets under `data/`
- FastText weights at `./cc.en.300.bin`
- experiment output under `result/`
- a compatible `run_config.yaml` in the working directory

These assets are intentionally excluded from this source-only repository.
