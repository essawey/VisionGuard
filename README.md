# VisionGuard AI

Finds defects on photos of circuit boards, and tests what happens when someone tries to fool the model.
MSc capstone project. The brief is [VisionGuard_AI_MSc_Capstone_Project.pdf](VisionGuard_AI_MSc_Capstone_Project.pdf).

**Start with the [final report](FINAL_REPORT.md).** To see the product, go to [product/](product/README.md).

## Result in short

Test set: 21 defective and 201 good boards of VisA `pcb1`. The table shows defects found / good boards rejected.

| Photos | v1.0 baseline | gan_v1.0 | **v2.0 defended (in the product)** |
|---|---|---|---|
| Clean | 20 / 2 | 21 / 3 | 19 / 7 |
| PGD attack, 1/255 | 0 / 201 | 0 / 201 | **17 / 8** |
| PGD attack, 4/255 | 0 / 201 | 0 / 201 | **15 / 30** |

- Transfer learning gives the best clean results.
- GAN images add no measurable value beyond ordinary transforms.
- Without a defense, a change that nobody can see breaks the model completely.
- The defended model is much harder to fool, but it is not safe against every attack.
- Reinforcement learning was tested and dropped, because it is slower and misses more defects.

## Where to find things

| Phase | Owner | Folder | Main page |
|---|---|---|---|
| Shared rules, data and metrics | Team | `CONTRACT.md`, `data.py`, `evaluate.py`, `splits/` | [CONTRACT.md](CONTRACT.md) |
| 1: CNN, transfer learning, classical baseline | Menna | `phase1_baseline/` | [threshold_note.md](phase1_baseline/threshold_note.md), [gallery](phase1_baseline/gallery/README.md) |
| 2: GAN augmentation | Wadoud | `GAN/` | [PHASE2_REPORT.md](GAN/PHASE2_REPORT.md) |
| 3: Adversarial attacks | Toqa | `phase3_attacks/` | [VULNERABILITY_REPORT.md](phase3_attacks/VULNERABILITY_REPORT.md) |
| 4: Defense | Aya | `phase4_defense/` | [README.md](phase4_defense/README.md), [model card of v2.0](models/v2.0/MODEL_CARD.md) |
| 5: Reinforcement learning (optional) | Menna | `phase5_rl/` | [RL_REPORT.md](phase5_rl/RL_REPORT.md) |
| Product | Mohamed | `product/` | [README.md](product/README.md) |

Released models: `models/v1.0`, `models/gan_v1.0`, `models/v2.0`.

## Run the product

```bash
cd product
python get_models.py
docker-compose up --build
```

Dashboard: http://localhost:8501. API: http://localhost:8000/docs.

## Run the research code

Run everything from this folder, with Python 3.10 or newer.

```bash
pip install -r phase3_attacks/requirements.txt opencv-python
python -m pytest phase3_attacks -q
python -m phase3_attacks.attack_suite --checkpoint models/v2.0 --split test
```

Put the VisA `pcb1` folder in `data/`, so that `data/pcb1/Data/Images/Normal/0000.JPG` exists. See [DATA.md](DATA.md).

## Licences

- Photos: [VisA](https://registry.opendata.aws/visa/), Amazon, CC BY 4.0. Photos in this repository were resized or changed.
- Code: Apache 2.0, see [LICENSE](LICENSE).
