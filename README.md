# Does Mini-Batch Size Change What a Segmentation Model Learns at an Equal Image Budget?

**Student:** Muhammad Usama Asif (24065007)
**Module:** 7PAM2015 Research Methods in Data Science, University of Hertfordshire

## Research question and experimental arms

This project investigates five-class semantic segmentation (`0` background, `1` person, `2` car, `3` chair, `4` clock) on the supplied 700-image ADE20K and COCO mixture. Every experimental arm uses the same `regnet_y_800mf` encoder (ImageNet weights, BatchNorm layers held in evaluation mode with frozen running statistics) and the same Feature Pyramid Network (FPN) decoder using GroupNorm, trained with Nesterov SGD (momentum `0.9`, weight decay `1e-4` excluded from normalisation parameters and biases, 1-epoch linear warm-up followed by polynomial decay with power `0.9` stepped per update, no gradient clipping) and a weighted cross-entropy loss with rarest-class crop anchoring and clock-image repeats.

Training recipe shared by all arms: the pretrained encoder is updated at `encoder_lr_mult = 0.1` times the arm's learning rate, because its BatchNorm layers are frozen and cannot absorb large changes in the convolution weights, while the new decoder uses the full rate. Class weights are the square root of the median-frequency ratio fitted on training pixels, bounded to `[0.5, 4.0]` (`weight_power = 0.5`, `weight_floor = 0.5`, `weight_cap = 4.0`), since clock already gets sampling help from crop anchoring and image repeats. Mixed precision is used on CUDA, with the loss always computed on float32 logits.

| Arm | Mini-batch size | Learning rate (decoder) | Learning rate (encoder) | Updates per epoch (relative) | Role |
|---|---:|---:|---:|---:|---|
| `small` | 4 | 0.01 | 0.001 | 4x | Small-batch reference arm |
| `large_same_lr` | 16 | 0.01 | 0.001 | 1x | Large batch at equal learning rate |
| `large_scaled_lr` | 16 | 0.04 | 0.004 | 1x | Large batch with 4x linear learning-rate scaling |

All three arms see the exact same training crop sequence per seed across seeds `3701`, `3702`, and `3703`, on a fixed 70/15/15 stratified split (`split_seed = 3790`).

## Data placement

Place `RMDS_segmentation_dataset_semA_2026.zip` (or the extracted dataset directory containing `annotations.json` and `images/`) in the working directory or `/content`. Place the ten Gemini test images either inside a `gemini/` directory (`01.png` to `10.png` plus `prompts.txt`) or packed flat inside `Gemini-images.zip` in the working directory or `/content`.

## Running in Google Colab

1. Open `Usama-batch-size.ipynb` in Google Colab and select a **T4 GPU** runtime (`Runtime -> Change runtime type -> T4 GPU`).
2. Upload `RMDS_segmentation_dataset_semA_2026.zip` and `Gemini-images.zip` to `/content` (or upload them when prompted at stage `02 locate_inputs`).
3. Keep `"reset_artifacts": true` in the JSON configuration cell for a clean run, then choose `Runtime -> Run all`.
4. Check the timing projection printed by stage `09 timing_pilot`. If the projected duration exceeds 115 minutes, lower `"epochs"` in the configuration JSON as advised by the printed note and run again.
5. If Colab disconnects during training, set `"reset_artifacts": false` and choose `Runtime -> Run all` in the same session; finished runs whose resume hash matches the configuration and split are reloaded automatically.
6. When the final stage finishes, keep the downloaded `usama_batch.zip` archive and save the executed notebook (`File -> Download -> Download .ipynb`).

## Stage run order

| Stage | Purpose |
|---|---|
| `01 setup` | Parse JSON configuration with `UA_` overrides, configure device, warnings, and output directories |
| `02 locate_inputs` | Locate dataset archive/folder and optional Gemini test images |
| `03 build_masks` | Decode polygons and RLEs into five-class uint8 masks, map crowds to ignore index `255`, verify encoding examples |
| `04 screen_duplicates` | Screen 64-bit dHash candidates and confirm near-duplicates by pixel mean absolute difference |
| `05 stratify_split` | Build a deterministic 70/15/15 split stratified by class presence and balanced on clock pixel mass |
| `06 training_eda` | Measure training pixel shares, square-root median-frequency weights, instance sizes, co-occurrence, and batch clock-hit probability |
| `07 data_pipeline` | Construct deterministic per-seed crop streams, aspect-preserving padded evaluation, and alignment checks |
| `08 model_and_metrics` | Define `RegNetFPN`, Nesterov SGD parameter groups (decoder and encoder learning rates), confusion metrics, and hand-worked metric verification |
| `09 timing_pilot` | Warm up and benchmark one small epoch, one large epoch, and validation to project T4 wall time |
| `10 train_arms` | Train all 9 runs (3 arms by 3 seeds), log gradient-noise proxy and clock batch share, plot dual learning curves |
| `11 select_and_test` | Select winning arm on validation only, score all 9 best checkpoints once on test at original resolution |
| `12 bootstrap_and_disagreement` | Run paired image-level bootstrap for all three contrasts, evaluate hypothesis, plot small vs large disagreements |
| `13 pretrained_comparator` | Evaluate `openmmlab/upernet-convnext-tiny` (fallback `nvidia/segformer-b0-finetuned-ade-512-512`) on test |
| `14 reload_and_infer` | Verify full-precision checkpoint reload by pixel-level label-map comparison and demonstrate arbitrary-image inference |
| `15 gemini_eval` | Segment the ten Gemini images with the selected model, save class-ID PNG masks and overlays, print pixel counts |
| `16 package_evidence` | Write run manifest and pack `usama_batch/` into `usama_batch.zip` |

## Runtime summary

The executed notebook was run once from top to bottom on Google Colab with a Tesla T4 GPU and mixed precision on (PyTorch 2.14.1, torchvision 0.29.1).

- Projected total from stage `09 timing_pilot`: 87.6 minutes against a budget of 115 minutes (small epoch 14.74 s, large epoch 11.36 s, validation pass 3.39 s).
- Summed training time for the 9 runs (stage `10 train_arms`): 85.29 minutes. No run was aborted.
- Mean training time per run: `small` 662.4 s (40.2 images per second), `large_same_lr` 517.4 s (53.6), `large_scaled_lr` 526.0 s (52.6).
- Total wall time from stage `16 package_evidence`: 88.98 minutes, peak memory 2815.1 MB.

## Results of the full run

All values are means over three seeds with the sample SD. Validation selects the model; the test split is scored once afterwards.

| Arm | Updates | Val fg4 | Val fg3 | Test fg4 | Test fg3 | Test clock IoU |
|---|---:|---:|---:|---:|---:|---:|
| `small` | 5920 | 0.4385 +/- 0.0099 | 0.5500 +/- 0.0140 | 0.5416 +/- 0.0097 | 0.5275 +/- 0.0138 | 0.5842 +/- 0.0431 |
| `large_same_lr` | 1480 | 0.4487 +/- 0.0157 | 0.5571 +/- 0.0110 | 0.5286 +/- 0.0048 | 0.5188 +/- 0.0095 | 0.5581 +/- 0.0268 |
| `large_scaled_lr` | 1480 | 0.4357 +/- 0.0082 | 0.5431 +/- 0.0225 | 0.5240 +/- 0.0088 | 0.5133 +/- 0.0177 | 0.5563 +/- 0.0305 |

Selection: `small` and `large_same_lr` were within one pooled SD (0.0117) on validation fg4, so the rule took the arm with fewer updates. The selected arm is `large_same_lr` and the deployed run is `large_same_lr_s3703` (validation fg4 0.4661, test fg4 0.5245).

Paired bootstrap on test fg4 (2000 resamples of the 105 test images, difference in percentage points with 95% interval):

| Contrast | Difference | 95% interval | Printed decision |
|---|---:|---:|---|
| `small` minus `large_same_lr` | +1.30 | -0.80 to +5.98 | INCONCLUSIVE |
| `small` minus `large_scaled_lr` | +1.76 | +0.19 to +5.03 | |
| `large_scaled_lr` minus `large_same_lr` | -0.46 | -1.77 to +1.54 | NO_RECOVERY |

How to read these results:

- The small batch had the highest test fg4 in every seed, but the interval against the large batch at the same learning rate includes zero, so the main hypothesis is neither confirmed nor contradicted. Validation and test also disagree on which arm is ahead. The arms cannot be clearly separated on this data.
- The 4 times learning rate did not help the large batch. The two large arms cannot be told apart.
- The clock clause printed CLOCK_MOST_SENSITIVE from the mean gaps, but the clock interval for `small` minus `large_same_lr` runs from -4.04 to +20.69 points, so this is also inconclusive.
- Validation clock IoU is low in every run (0.0727 to 0.1594) while test clock IoU is 0.5252 to 0.6236. The saved per-image counts show the cause. One validation image (0194.jpg, the inside of a clock tower) holds 76.5% of the validation clock pixels and no model predicts any clock on it. One test image (0575.jpg, an ordinary street clock) holds 69.8% of the test clock pixels and every model finds it. Each clock score therefore mostly describes one photograph, and validation fg4 is pulled down by it.
- After the first epoch `large_same_lr` was at 0.0004 validation fg4 (37 updates inside the warm-up). It recovered to 0.2834 by epoch 2.
- Reference model `openmmlab/upernet-convnext-tiny` (60,242,636 parameters, pretrained on ADE20K, which overlaps this dataset): test fg4 0.6119 and fg3 0.6114, against 0.5245 and 0.5087 for the deployed model.
- Reload check: 0 differing pixels on 5 validation images and the same validation fg4 (0.4661).
- Gemini images: the deployed model finds large single objects and crowds of people, and misses small clocks in busy scenes, the car seen from above (image 06) and the upside-down chair (image 05). The cartoon image (07) is the weakest.

## Generated outputs

All run artefacts are written under `usama_batch/` and zipped into `usama_batch.zip`:
- `usama_batch/manifests/split_manifest.json`: image IDs per split and split hash.
- `usama_batch/runs/<arm>_s<seed>/`: training history (`history.json`), summary (`summary.json`), per-image 5x5 confusion counts (`val_cm.npz`, `test_cm.npz`), and best-epoch validation label maps (`inmem_val5.npz`); `usama_batch.zip` retains only the deployed run's full-precision checkpoint (`best.pt`).
- `usama_batch/figs/`: saved PNG figures (mask verification, duplicate pairs, EDA charts, crop preview, dual learning curves, per-class test IoU, confusion matrices, disagreement gallery, Gemini overlay grid).
- `usama_batch/gemini_preds/`: raw class-ID label maps (`XX_mask.png`) and colour overlays (`XX_overlay.png`).
- `usama_batch/run_manifest.json`: configuration, split hash, stage timings, and peak memory usage.

## Segmenting a new image

After running through stage `14 reload_and_infer`, call `segment_unlabelled_image("path/to/photo.jpg", STATE["deployed_model"], CFG, STATE["device"], STATE["amp_on"])` to obtain the original-resolution uint8 label map (`0` background, `1` person, `2` car, `3` chair, `4` clock), the colour overlay, exact pixel counts per class, and percentage shares.

## Reproducibility

Random seeds for Python, NumPy, PyTorch, the dataset split (`3790`), training runs (`3701`, `3702`, `3703`), and bootstrap resampling (`3777`) are fixed in the JSON configuration. Every configuration key can be overridden via environment variables prefixed with `UA_` (for example `UA_EPOCHS=2 UA_NUM_WORKERS=0`) without editing the notebook source. Tested package versions are listed in `requirements.txt`.
