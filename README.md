# Recyclable Garbage Classification

Codebase for a multimodal municipal solid waste (MSW) classification workflow based on synchronized RGB images, depth data, video, and impact audio.

## Important Note

This is a **temporary complementary code repository** to the main dataset repository and associated publication material. It will be updated and further cleaned as soon as I become available to continue the work.

## Dataset Context

This project is built around a multimodal recyclable-waste dataset collected with a custom reverse-vending-machine station equipped with an RGB-D sensor and a microphone.

- **Samples:** 3,300 multimodal captures
- **Distinct items:** 722
- **Modalities:** RGB image, depth image, RGB video, depth video, impact audio
- **Annotations:** attribute-level labels + COCO object detection/segmentation annotations

The dataset includes recycling-relevant attributes such as material type, color, cap presence, label presence, contamination, and deformation.

## Repository Scope

This repository has two main parts:

1. **Dataset pipeline** (creation, refinement, annotation, validation)
2. **Classification pipeline** (feature extraction, training experiments, inference)

### Main Directories

- `DatasetPipeline/`: dataset curation, annotation tools, validators, visualization notebooks, and annotation files.
- `Capture/`: capture scripts and helper utilities.
- `DataExploration/`: exploratory notebooks for image/audio analysis.
- `NeuralNetwork/`: model-training code and environment files.
- `OtherClassifiers/`: additional classifier experiments.
- `Prediction/`: inference and prediction scripts.
- `dataset/`: local dataset files (ignored in git).
- `predict_data/`: local prediction inputs (ignored in git).

## Dataset Technical Summary

### File Naming Convention

Filename format:

`<ID><data_type>_MxxHxxTxLxCxDx`

Where:

- `ID`: incremental item identifier
- `data_type`: modality code (`ic`, `id`, `a`, `vc`, `vd`)
- `Mxx`: material code
- `Hxx`: hue/color code
- `T`: cap presence (0/1)
- `L`: label presence (0/1)
- `C`: contamination (0/1)
- `D`: deformation (0/1)

Modality codes:

- `ic`: color image
- `id`: depth image
- `a`: audio
- `vc`: color video
- `vd`: depth video

### Data Formats

- Images: PNG, 848 × 480
- Videos: AVI, 848 × 480, 30 fps, ~2 seconds average duration
- Audio: WAV, mono, 48 kHz, 16-bit
- Metadata: CSV + JSON/JSONL

### Annotation Files

- `dataset.csv`: classification attributes (material, color, cap, label, contamination, deformation)
- COCO JSON: instance masks, bounding boxes, categories, and item names
- `item_counts.jsonl`: number of captures per item and item names

## Material and Attribute Coverage (Summary)

The data include plastics, paper/cardboard, metals, glass, and composite packaging, with class imbalance typical of real household recycling streams (e.g., PET/HDPE/PP dominant). Color and binary attributes are included to support both multimodal classification and attribute-aware modeling.

## Limitations

- Multiple captures from the same object under different conditions; object-level splits are required for strict independence.
- Data collected in a controlled setup (fixed lighting/background), which may reduce direct generalization to unconstrained environments.
- Some attribute combinations are intentionally underrepresented due to acquisition constraints.
- Minor geometric distortion exists in part of the depth data and may require post-processing.
- Visually similar objects can belong to different material classes.
- Household waste profile reflects Greece/Europe and may not fully transfer to other regions.

## Reproducibility and Setup

Use the provided environment files in `NeuralNetwork/` (`nnenv.yml`, `gpu_nnenv.yml`) as the primary setup reference.

In this repo, large artifacts are intentionally excluded:

- model weights/checkpoints (`*.keras`, `*.h5`, `*.pt`, `*.pth`, `*.ckpt`)
- large datasets and archives (`dataset/`, `predict_data/`, compressed files)

## Citation and Links

Please cite both the paper and the dataset/repository resources.

- **Paper DOI:** `[DOI_PLACEHOLDER_TO_BE_ADDED_AFTER_PUBLICATION]`
- **Zenodo dataset link:** `[ZENODO_DATASET_LINK_PLACEHOLDER]`

## Notes

The final code retouching, restructuring, and repository migration were completed with assistance from **GitHub Copilot (GPT-5.3-Codex)**. Retouching will be done at a later date.