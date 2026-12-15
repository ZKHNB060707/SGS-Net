# SGS-Net dataset files

This directory provides the configuration and exact split lists for the released 9,623-image dataset. The complete image/label archive is distributed separately through the download link in the repository README.

- `data.yaml`: update `path` to the absolute location of the extracted `maize-leaf-yolo-merged` folder.
- `splits/train.txt`: 6,737 image stems.
- `splits/val.txt`: 1,926 image stems.
- `splits/test.txt`: 960 image stems.
- `original_dataset_construction.md`: the construction note retained from the original dataset archive.

Split entries are image stems, not full image paths. Some contain spaces or periods: preserve each complete line when reading them.

Images and labels are not duplicated into GitHub. The archive contains the actual `images/train`, `images/val`, `images/test` and matching `labels` directories. The GitHub folder name can differ from the extracted dataset folder; only the absolute `path` field determines the image location.

The release includes augmented images and full-image annotations for some samples. Counts and splitting details should be read as describing this processed version, not a newly collected set of original photographs. Source links and attribution are given in the repository README; no original image ownership is claimed by the repository organizer.
