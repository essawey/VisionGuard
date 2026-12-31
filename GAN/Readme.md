# VisionGuard AI: DCGAN data augmentation (PCB1)

This folder is A DCGAN is trained on defective PCB1 boards from the VisA dataset to create synthetic training candidates. The goal is to test whether they help the defect detector.

**Status:** done. The synthetic images do **not** improve detection beyond ordinary transforms. Method, quality audit and results: [PHASE2_REPORT.md](PHASE2_REPORT.md).

**Generated images and details:** [Google Drive folder](https://drive.google.com/drive/folders/1z3RaDZaDbcimo3BYRr1nqSL1Fszx22rX?usp=sharing)

## Data

All team members use the same split, `splits/pcb1.csv`.

| Split | Normal | Defective | Total |
|---|---|---|---|
| Train | 602 | 59 | 661 |
| Validation | 201 | 20 | 221 |
| Test | 201 | 21 | 222 |

Preprocessing resizes images to 224×224 (bilinear, not preserving aspect ratio) and scales pixels to [-1, 1]. **The GAN is trained only on the 59 defective training images.**

## Model

| Part | Description |
|---|---|
| Generator | 100 random values to a 224×224 RGB image (7 → 14 → 28 → 56 → 112 → 224), BatchNorm, Tanh |
| Discriminator | Convolutional, with spectral normalization |
| Training | BCE loss, Adam (lr 0.0002, beta1 0.5), batch size 8, random shift and brightness on Discriminator inputs |

## How to run

1. Install the packages: `pip install -r requirements.txt`
2. Download VisA and keep PCB1 under `datasets/visa/extracted/`.
3. Check the folder paths at the top of each notebook and change them for your computer.
4. Run `notebooks/preprocessing.ipynb`.
5. Run `notebooks/DCGAN_Training.ipynb`.

VisA data is not stored in Git. The only GAN checkpoint in `main` is the final generator, `checkpoints/baseline_dcgan/generator_1000.pt`.

## Using the trained Generator

Use the final generator, `checkpoints/baseline_dcgan/generator_1000.pt`. Run steps 1, 2 and 9 of the training notebook (imports, paths, Generator class), then:

```python
checkpoint = "checkpoints/baseline_dcgan/generator_1000.pt"   # from the GAN folder

netG = Generator().to(device)
netG.load_state_dict(torch.load(checkpoint, map_location=device))
netG.eval()

z = torch.randn(16, LATENT_DIM, 1, 1, device=device)
with torch.no_grad():
    images = netG(z)                       # values in [-1, 1]

images = ((images + 1) / 2).clamp(0, 1)    # values in [0, 1] for viewing or saving
```

## Generated images and CSV files

Each run has a folder such as `synthetic/epoch_1000_seed42/`.

| Item | Contents |
|---|---|
| `candidates/` | All generated images, **not yet checked** |
| `accepted/` | Images approved by manual review |
| `final/` | Accepted images as `.npy`, ready for training |
| `review/` | Each candidate beside its closest real image |
| `review_matches.csv` | One row per candidate |
| `synthetic_metadata.csv` | One row per **accepted** image (empty until images are accepted and Step 17 is run) |

`review_matches.csv` columns: `candidate`, `closest_real`, `closest_real_defect`, `distance`.

`synthetic_metadata.csv` columns: `processed_image`, `label`, `defect_type`, `processed_mask`, `generator_checkpoint`, `seed`, `nearest_real`, `nearest_distance`.

> `closest_real_defect` is the defect of the most similar **real** image. It is not a label for the generated image.

### Connecting accepted images to the CSVs

The two files are linked by file name: `syn_0007.npy` (accepted) matches `syn_0007.png` (candidate). Run this from the `GAN` folder:

```python
from pathlib import Path
import pandas as pd

run = Path("generated_samples/synthetic/epoch_1000_seed42")

matches = pd.read_csv(run / "review_matches.csv")
accepted = sorted(p.stem for p in (run / "accepted").glob("*.png"))

result = matches[matches["candidate"].map(lambda name: Path(name).stem).isin(accepted)]
print(result)
```

### Training the detector with accepted images

```python
import numpy as np

meta = pd.read_csv(run / "synthetic_metadata.csv")   # requires at least one accepted image
images = [np.load(run / "final" / name) for name in meta["processed_image"]]
```

Each array is 224×224×3 in [-1, 1]. If your detector uses different normalization (for example ImageNet), convert first: `(image + 1) / 2` gives [0, 1].

- Add synthetic images to **training only**, never to validation or test.
- They have **no masks**. Use them for classification, not segmentation.

## Comparison experiments (done, see PHASE2_REPORT.md)

| Experiment | Training data |
|---|---|
| G0 | Real images only |
| G1 | Real images with ordinary augmentation |
| G2 | G1 plus accepted synthetic images |

## Limitations

- 59 defective images is very little data for a GAN at this size. Images may be blurry, repetitive, close copies of real boards or show no visible defect.
- The nearest-neighbour check compares pixels across the whole board, so it is only a rough screen.

## Attribution

This project uses the [VisA dataset](https://registry.opendata.aws/visa/) (Amazon), licensed under CC BY 4.0. Images were resized and normalized, and the synthetic images were generated from a model trained on them.