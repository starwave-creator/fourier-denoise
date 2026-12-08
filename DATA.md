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

## Second camera: real-noise crops

`data/extra-camera/` holds six crops of real sensor noise from a second camera. They are used only in an exploratory analysis (`PROTOCOL.md`, deviation D3) and play no part in the pre-registered study.

- **Origin:** three night photos taken with a Sony ILCE-7RM5 (α7R V) at ISO 10000, 1/1000 s and f/2.8. Six windows of 512 × 512 sensor pixels (256 × 256 per Bayer plane) were cut from the raw data with `tools/extra_camera_crops.py`: traffic cones, asphalt, a building wall, wet pavement and brick pavement.
- **Content:** the crops show no people, plates, phone numbers, readable text or logos. The full photos are not published and are not part of this repository. The source frames are identified in the script only by the SHA-256 of their raw files.
- **Format:** `extra_01.bin` to `extra_06.bin`, little-endian uint16 of shape 4 × 256 × 256 (planes R, G1, B, G2), raw values without black-level subtraction, like the SID crops. `manifest.json` gives, for each crop, the camera, ISO, exposure time, f-number, black and white levels, CFA pattern, shape, data type and SHA-256. It holds no other metadata.
- **No reference:** there is no long exposure of the same scenes, so PSNR and SSIM cannot be computed. The analysis reports only no-reference measures (`results/extra_camera/`).
- **License and credit:** CC BY 4.0. Credit: anonymous photographer, used with permission.
