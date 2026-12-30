# Phase 3: adversarial attack evaluation (Toqa)

We attack the defect detectors of the team under a written threat model and measure what breaks.

| Task | What | File |
|---|---|---|
| 04-A | Threat model | `THREAT_MODEL.md` |
| 04-B | Own target (ResNet-18) and surrogate (small CNN) | `own_models.py`, `train_own.py`, `models/` |
| 04-C | FGSM | `fgsm.py` |
| 04-D | PGD, L-infinity and L2 | `pgd.py` |
| 04-E | Transfer attack | `transfer.py` |
| 04-F | One command for any model | `attack_suite.py` |
| 04-G | Robustness curves | `figures.py`, `figures/robustness_curves.png` |
| 04-H | Gallery, failures, report | `figures/`, `failures.py`, `VULNERABILITY_REPORT.md` |
| 04-I | Held-out attacks | `heldout.py`, `square.py` |
| 04-J | Independent test of v2.0 | `EVALUATION_V2.md`, `results/toqa_results.csv` |
| 08-D | Section for the final report | `REPORT_SECTION.md` |

## Start

Run everything from the repository folder, with Python 3.10 or newer.

```bash
pip install -r phase3_attacks/requirements.txt
python -m phase3_attacks.get_team_files      # shared code, v1.0 and v2.0, from fixed commits
python -m pytest phase3_attacks -q
```

Put the VisA `pcb1` folder in `data/`, so that `data/pcb1/Data/Images/Normal/0000.JPG` exists.
Source: https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar (CC BY 4.0).

## Attack a model

```bash
python -m phase3_attacks.attack_suite --checkpoint team/models/v1.0 --split test
```

`--checkpoint` is the folder of the model. To tune a defense, use `--split val`. The suite takes about one minute on an Apple M5 GPU.

A new model, such as `gan_v1.0`, works without changes if its folder has one of these:

- `config.json` with `"arm"` and `"model_sha256"`, and `model.pt`, in the format of v1.0
- `visionguard_model.py` with `load_model(folder, device)`, in the format of v2.0

## Make all results again

```bash
python -m phase3_attacks.train_own target
python -m phase3_attacks.train_own surrogate
for m in team/models/v1.0 team/models/v2.0 phase3_attacks/models/target phase3_attacks/models/surrogate; do
  python -m phase3_attacks.attack_suite --checkpoint $m --split test
done
python -m phase3_attacks.transfer
python -m phase3_attacks.heldout --checkpoint team/models/v1.0    # slow
python -m phase3_attacks.heldout --checkpoint team/models/v2.0    # slow
python -m phase3_attacks.figures
python -m phase3_attacks.failures
```

## Columns of the result files

| Column | Meaning |
|---|---|
| `recall` | Share of defects found, at the released threshold |
| `false_accept_rate` | Share of defects passed as good, 1 - recall |
| `false_reject_rate` | Share of good boards rejected |
| `recall_low`, `recall_high` | 95% Wilson interval of the recall |
| `band_...` | Counts when the REFER band of the model is used (v2.0 only) |

Numbers can differ slightly on other hardware, because PGD starts at a random point and because of rounding.

On validation, v1.0 finds 17 of 20 defects on our Mac and 18 of 20 in the report of Phase 1. Its threshold is exactly the score of one validation board, so a rounding difference moves that board to the other side. The clean test results are the same as in Phase 1.
