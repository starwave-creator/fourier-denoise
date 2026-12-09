# Data

## What the study uses

48 crops from the Sony α7S II subset of the See-in-the-Dark (SID) dataset, of which 37 were kept for the analysis (the exclusions follow `PROTOCOL.md` and are listed in `results/data_preparation.json`):

- 12 scenes from the official SID test list, 4 per exposure ratio (×100, ×250, ×300), chosen with seed 20261208;
- 4 crops of 512 × 512 sensor pixels per scene (256 × 256 per Bayer plane);
- each crop stores the short exposure (noisy input) and the long exposure (reference) as raw 16-bit values, planes R, G1, B, G2, without black-level subtraction;
- the images (scenes) 10034, 10045 and 10172 are left out, as the dataset authors flag them as misaligned.

The crops are not included in this repository; only `data/sid-crops/manifest.json` is (metadata, no pixel data). It lists every crop with its source files, ISO, f-number, exposure times, position, black and white levels and the SHA-256 of the source raw files.

## How the crops were chosen

The selection was made once, on 2026-12-08 and before the protocol was written, by `tools/sid_prepare.py --select-from`, which read the authors' `Sony.zip` through HTTP range requests (package `remotezip`) without downloading the whole archive. The procedure, as coded in that script:

1. Take the scenes of the official test list (`Sony_test_list.txt` in the authors' repository) and drop 10034, 10045 and 10172.
2. Group the short exposures of the test list by exposure ratio (long time divided by short time, rounded to ×100, ×250 or ×300). For each ratio, shuffle the scenes with a random generator seeded with 20261208, skip the three misaligned scenes and keep the first 4; for each kept scene, draw one of its short exposures with the same generator and pair it with the long exposure.
3. Decode both ARW files with `rawpy` (LibRaw) and split the Bayer mosaic into its four planes R, G1, B, G2 without subtracting the black level.
4. In each scene, draw 80 random windows of 256 × 256 plane pixels (512 × 512 sensor pixels; generator seeded with "20261208-<scene>") and drop those where more than 0.1 % of the long-exposure values reach 98 % of the white level. Sort the rest by the standard deviation of the long exposure (mean of the four planes, black level subtracted) and keep, from the top, the first 4 windows that do not overlap.
5. Write each crop as a `.bin` file and record its position, levels and hash in the manifest.

So the crops over-represent textured regions and edges: this is a design choice of the selection, not a property of the scenes, and the report lists it among the limitations.

## Rebuilding the crops

1. Download the Sony subset of SID by hand from the links on the authors' pages (https://cchen156.github.io/SID.html and https://github.com/cchen156/Learning-to-See-in-the-Dark) and keep a local copy. The authors ask: "Please download the data manually and save a copy locally. Avoid re-downloading the data per experiment run." (README of their repository, update of September 2025).
2. Run `python tools/sid_prepare.py --sid PATH/TO/SID`. It reads the manifest, finds each ARW file, checks its SHA-256 against the manifest, checks the black and white levels, cuts the planes at the recorded positions, writes `data/sid-crops/crops/*.bin` and compares each crop with the SHA-256 published in `results/data_check.json`. It exits with an error at the first mismatch and never rewrites the manifest. It needs `rawpy`; the author's machine had `rawpy` 0.28.0, but the version used in the selection was not logged.
3. Run `python tools/verify_data.py` before any computation.

The `--sid` mode has not been run end to end with the published package, because that needs the full dataset. The selection mode (`--select-from`) is kept as documentation of how the positions were chosen; running it again is not needed and it refuses to write into `data/sid-crops/`.

## Expected layout

```
data/sid-crops/
  manifest.json
  crops/<scene>_x<ratio>_<n>.bin   (little-endian uint16, shape 2 x 4 x 256 x 256)
```

Another location can be given with `--data DIR` or the `FOURIER_DENOISE_DATA` environment variable.

## Citation and terms of the data

Chen Chen, Qifeng Chen, Jia Xu and Vladlen Koltun, "Learning to See in the Dark," in *Proc. IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 2018.

The SID project page (https://cchen156.github.io/SID.html) states no license for the dataset. The README of the authors' repository asks: "If you use our code and dataset for research, please cite our paper." The MIT License in that repository is a license for its code.

No image derived from SID data is redistributed here: the crops are not in the repository, the report shows a synthetic scene instead of SID images, and the published figures from SID data are plots of numbers (noise calibration, spectra, PSNR). The manifest holds only metadata. None of this is covered by the licenses of this repository, and anyone who uses the SID data should cite the paper above and follow the terms of its authors.

## Second camera: real-noise crops

`data/extra-camera/` holds six crops of real sensor noise from a second camera. They are used only in an exploratory analysis (`PROTOCOL.md`, deviation D3) and play no part in the confirmatory study.

- **Origin:** three night photos taken with a Sony ILCE-7RM5 (α7R V) at ISO 10000, 1/1000 s and f/2.8. Six windows of 512 × 512 sensor pixels (256 × 256 per Bayer plane) were cut from the raw data with `tools/extra_camera_crops.py`: traffic cones, asphalt, a building wall, wet pavement and brick pavement.
- **Content:** the crops show no people, plates, phone numbers, readable text or logos. The full photos are not published, are not part of this repository and are not identified in it; the script takes the three raw files as arguments.
- **Format:** `extra_01.bin` to `extra_06.bin`, little-endian uint16 of shape 4 × 256 × 256 (planes R, G1, B, G2), raw values without black-level subtraction, like the SID crops. `manifest.json` gives, for each crop, the camera, ISO, exposure time, f-number, black and white levels, CFA pattern, shape, data type and SHA-256. It holds no other metadata.
- **No reference:** there is no long exposure of the same scenes, so PSNR and SSIM cannot be computed. The analysis reports only no-reference measures (`results/extra_camera/`).
- **License and credit:** CC BY 4.0. Credit: anonymous photographer, used with permission; attribution: anonymous, via D. Ramos Lama.
