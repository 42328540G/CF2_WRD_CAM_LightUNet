# Data dictionary

## `data/splits/*_split.csv`
- `split`: train, validation, or test.
- `class_code`: recovered dataset code (for example `1a`, `8b`, `11b`).
- `class_id`: integer 0–86 used by CF2-WRD.
- `filename`: RGB image filename from the recovered split list.
- `relative_path`: portable path reconstructed as `<split>/<class_code>/<filename>`; it is not the original AI Studio absolute path.

## `data/derived/CF2_WRD_87class_split_counts.csv`
Counts for each dataset code across train, validation, and test.

## `results/segmentation/cam_threshold_sample_counts.csv`
- `CAM_threshold`: CAM binarization threshold.
- `initial_samples`: initial training pool (27,834).
- `retained_samples`: samples retained after the `<50 positive pixels` sample filter.
- `excluded_masks_lt50`: number excluded by the sample-level threshold.
- `empty_masks`: masks containing zero positive pixels.
