# COM4573 – Post-Disaster Building Damage Classification (xBD)

Muhammet Selman Şimşek, Ankara University, Fall 2026-2027

Classifies each building in xBD satellite tiles as no damage, minor, major or destroyed, and compares
a post-only CNN (CNN-A), a Siamese pre+post CNN (CNN-B) and a Random Forest.

## Final results (macro-F1, mean ± std over 3 seeds)

See `results/final/eval_*.json` for all metrics.

| Model | Validation | Internal test | Official test |
|---|---|---|---|
| Majority class | 0.206 | 0.216 | 0.217 |
| Random Forest | 0.617 ± 0.002 | 0.596 ± 0.001 | 0.627 ± 0.001 |
| CNN-A (post) | 0.743 ± 0.002 | 0.781 ± 0.002 | 0.779 ± 0.002 |
| CNN-B (Siamese) | 0.749 ± 0.002 | 0.777 ± 0.002 | 0.783 ± 0.003 |

The official test archive was evaluated once, after all settings were frozen on validation data.

## Setup

`pip install -r requirements.txt` (see the note in that file for the CUDA build). Place the two xBD archives
(https://xview2.org/dataset) in the project root and extract them:

```
tar -xf train_images_labels_targets.tar -C data/raw      --wildcards "train/images/*" "train/labels/*"
tar -xf test_images_labels_targets.tar  -C data/raw_test --wildcards "test/images/*" "test/labels/*"
```

## Reproduce the final results (from the project root, in this order)

```
python src/prepare_data.py                                                  # split + 25% margin crops
python src/prepare_data.py --out crops_ctx --margin 0.75 --min-side 48      # same split, 75% margin
python src/prepare_data.py --official-test data/raw_test/test --out crops_ctx --margin 0.75 --min-side 48
python src/rf_features.py crops_ctx train val test official_test            # RF features
python src/check_leakage.py data/raw_test/test/labels                       # no shared buildings
python src/train_final.py cnn                                               # 3 seeds x 2 CNNs, ~40 min (RTX 4060)
python src/train_final.py rf                                                # 3 seeds
python src/final_eval.py val
python src/final_eval.py test
python src/final_eval.py official_test       # refuses to run twice; delete eval_official_test.json to reproduce
python src/make_figures.py                   # data figures; needs the preliminary runs below
python src/error_analysis.py official_test
python src/report_extras.py
python src/report_figures.py                 # pipeline, architectures, samples, Grad-CAM, RF importance
python src/build_final_report.py
powershell -File src/export_report.ps1       # needs Word: fills the table of contents and writes the PDF
python src/build_poster.py
powershell -File src/export_poster.ps1       # needs PowerPoint: writes the poster PDF
```

## Preliminary runs and tuning

The final report also reads these results, so run them before `build_final_report.py`. All tuning uses validation data only.

```
python src/train_rf.py                                   # progress-report RF + majority baseline
python src/train_cnn.py --model post                     # progress-report CNN-A
python src/train_cnn.py --model siamese                  # progress-report CNN-B
python src/evaluate_all.py
python src/tune_cnn.py base sqrt lr1e-4 ctx ctx_sqrt ctx_sqrt_ep10
python src/tune_rf.py
python src/tune_rf_ctx.py
python src/tune_tta.py ctx_sqrt
```

The progress-report CNNs were trained with float16 mixed precision; the current code uses bfloat16, which is
faster on this GPU and gave validation scores within 0.003 of the earlier ones (6 instead of 8 epochs).

## Key settings

- **Split:** by tile, 70/15/15, stratified by disaster, seed 42.
- **Filter:** "un-classified" buildings and polygons under 50 px² are dropped.
- **Crops:** one square box for pre and post, 128×128, zero padding at tile borders.
- **CNNs:** ResNet-18 (ImageNet), Dense(256)–Dropout(0.3)–4, weighted cross-entropy with square-root class weights,
  AdamW (lr 3e-4, wd 1e-4), cosine schedule, batch 64, 6 epochs, best validation epoch kept, 8-view flip/rotation
  averaging at prediction time.
- **Random Forest:** 300 trees, balanced class weights, min. 30 samples per leaf, 10% of the features per split.
- Selected settings: `results/final/config.json`. Training seeds: 42, 43, 44.

## What is not in this repository

The xBD images, the prepared crops, the trained weights and the logs are left out because of their size. The commands
above recreate them. The report and poster scripts write a placeholder student number unless a local `student_no.txt` exists.

The example images in `results/` come from xBD (R. Gupta et al., arXiv:1911.09296), see https://xview2.org for its terms of use.

## Folders

- `results/final/` – final models, metrics, probabilities, figures, error analysis
- `results/tuning/` – validation-only experiments
- `results/cnn_a_post`, `results/cnn_b_siamese`, `results/rf`, `results/majority` – progress-report results
