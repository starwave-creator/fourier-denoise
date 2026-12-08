# Data

## What the study uses

48 crops from the Sony α7S II subset of the See-in-the-Dark (SID) dataset:

- 12 scenes from the official SID test list, 4 per exposure ratio (×100, ×250, ×300), chosen with seed 20261208;
- 4 crops of 512 × 512 sensor pixels per scene (256 × 256 per Bayer plane);
- each crop stores the short exposure (noisy input) and the long exposure (reference) as raw 16-bit values, planes R, G1, B, G2, without black-level subtraction;
- scenes 10034, 10045 and 10172 are left out, as the dataset authors flag them as misaligned.

The crops are not included in this repository; only `data/sid-crops/manifest.json` is (metadata, no pixel data). It lists every crop with its source files, ISO, f-number, exposure times, position, black and white levels and the SHA-256 of the source raw files.

## Expected layout

```
data/sid-crops/
  manifest.json
  crops/<scene>_x<ratio>_<n>.bin   (little-endian uint16, shape 2 x 4 x 256 x 256)
```

Another location can be given with `--data DIR` or the `FOURIER_DENOISE_DATA` environment variable. `python tools/verify_data.py` checks the files before any computation.

## How to obtain them

1. Download the Sony subset of SID from the project page (https://cchen156.github.io/SID.html).
2. Build the crops with the preparation script described in the README (it reads the ARW files listed in `manifest.json`, cuts the Bayer planes at the recorded positions and writes the `.bin` files). The raw ARW files are never needed by the study itself.

## Citation and license of the data

Chen Chen, Qifeng Chen, Jia Xu and Vladlen Koltun, "Learning to See in the Dark," in *Proc. IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 2018.

According to the project page, the SID dataset is released under the MIT License. Its copyright and permission notice apply to the crops, to the images in `results/figures/visual_*.png` and to the real-data figures of the report, which are derived from them. Anyone who redistributes the crops must keep that notice. This repository does not redistribute the dataset.
