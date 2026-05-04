# Project Overview: Improving DETR for Dense Small Object Detection

This project is a blood cell detection pipeline built on the BCCD dataset. The main idea is:

1. Train a strong CNN teacher model first.
2. Use the teacher to create pseudo labels for the training images.
3. Clean those pseudo labels so only the real classes remain.
4. Train several DETR student variants.
5. Compare them on the validation split.

The r-eport PDF explains the research goal and the code files implement the full workflow. The PDF is [here](IIT2023039_IIT2023141_Improving_DETR_for_Dense_Small_Object_Detection_using_Prior_Guided_Adaptive_Distillation.pdf).

## Big Picture

The dataset is the Hugging Face dataset `Francesco/bccd-ouzjz`. It contains microscope images with three useful classes:

- Platelets
- Red blood cells
- White blood cells

There is also an extra dataset label in the raw annotations, so several scripts explicitly filter labels and keep only the real three classes.

The project compares these stages:

- A Faster R-CNN teacher
- A plain DETR baseline
- DETR with fixed distillation
- DETR with a learnable gate
- DETR with prior-guided gate variants

## What Each File Does

### `1.py`

This trains the teacher model.

- Loads the BCCD dataset.
- Uses Faster R-CNN with a ResNet-50-FPN backbone.
- Applies image augmentations during training.
- Trains on the train split and checks loss on the validation split.
- Saves `teacher_last.pth` every epoch.
- Saves `teacher_best.pth` when validation loss improves.

Why it matters: this teacher model is the source of the pseudo labels used later.

### `2_generate_pseudo.py`

This runs the trained teacher on every training image and writes teacher predictions to JSON.

- Loads `teacher_best.pth`.
- Runs inference on the training split.
- Filters low-confidence boxes.
- Keeps only the top predictions per image.
- Converts the Faster R-CNN labels from `1..K` to `0..K-1`.
- Saves the result as `bccd_teacher_pseudo_train.json`.

This file is the bridge between the teacher and the student training.

### `3_clean_pseudo.py`

This cleans the pseudo-label JSON.

- Keeps only the real classes: Platelets, RBC, and WBC.
- Removes the extra dataset class.
- Remaps labels to `0, 1, 2`.
- Saves the cleaned file as `bccd_teacher_pseudo_train_clean.json`.

This is important because all DETR scripts expect exactly three classes.

### `4_train_detr_baseline.py`

This trains a plain DETR student with no distillation.

- Uses `facebook/detr-resnet-50`.
- Converts the dataset to DETR format.
- Keeps only the three real classes.
- Freezes the backbone at the start.
- Trains with Hugging Face `Trainer`.
- Saves the final baseline model in `detr_baseline_bccd/final_model`.

This is the reference model for the whole project.

### `5_train_detr_fixed_distill.py`

This adds fixed distillation from the teacher.

- Loads the baseline DETR weights.
- Loads the cleaned pseudo-label JSON.
- For each image, keeps teacher boxes above a confidence threshold.
- Uses Hungarian matching to pair student boxes with teacher boxes.
- Computes a distillation loss using L1 loss and GIoU loss.
- Uses fixed weights based on teacher confidence and box size.
- Trains the student and saves `last.pth` and `best.pth`.

This version says: teacher boxes are helpful, but some boxes matter more than others.

### `6_train_detr_learnable_gate.py`

This adds a learnable gate network on top of distillation.

- Loads the baseline DETR weights.
- Loads the cleaned pseudo labels.
- Builds a small gate network that reads box score, width, height, area, aspect ratio, and class embedding.
- The gate predicts a weight between 0 and 1 for each teacher box.
- The gate starts from a prior based on confidence and object size.
- The gate is trained with a target built from IoU and the prior.
- The final loss combines DETR loss, distillation loss, and gate loss.

This is the main “adaptive distillation” idea in the report.

### `6_train_detr_prior_gate_class_specific.py`

This is a class-specific gate version.

- The shared gate trunk is still used.
- Each class gets its own output head.
- This lets the model treat Platelets, RBC, and WBC differently.

### `6_train_detr_prior_gate_generalized.py`

This is the generalized class-frequency version.

- Computes how often each class appears in the training set.
- Builds class boost factors from those counts.
- Applies those boosts to gate targets and distillation weights.
- Saves the model plus the class boost dictionary.

This version is meant to help rare or hard classes more strongly.

### `6_train_detr_prior_gate_platelet_boost.py`

This is the platelet-focused version.

- Uses the same gated distillation setup.
- Applies a fixed extra boost to class 0, which is Platelets.
- Platelets are the smallest objects, so this version intentionally gives them more emphasis.

### `7_eval_models.py`

This evaluates the baseline, fixed distillation, and learnable-gate models.

- Loads validation images.
- Runs inference with each saved checkpoint.
- Uses confidence thresholding and IoU matching.
- Reports class-wise precision, recall, and F1@50.

### `8_eval_all_models.py`

This is a larger comparison script.

- Evaluates baseline, fixed distillation, learnable gate, prior-guided gate, and platelet boost.

### `8_eval_all_models_generalized.py`

This extends the comparison again.

- Adds the generalized class-boost model.
- Compares all the major variants in one run.

## How the Data Flows

The data flow is the most important thing to understand for viva or project evaluation.

### 1. Start with the raw BCCD dataset

The project always begins with `Francesco/bccd-ouzjz`.

- Train split is used for learning.
- Validation split is used for checking performance.

### 2. Train the teacher

`1.py` trains Faster R-CNN on the dataset.

- Input: raw training images and ground-truth boxes.
- Output: a teacher checkpoint.

### 3. Generate pseudo labels from the teacher

`2_generate_pseudo.py` uses the teacher to predict boxes on the training split.

- Input: teacher checkpoint + train images.
- Output: `bccd_teacher_pseudo_train.json`.

Each record contains:

- original boxes
- original labels
- teacher boxes
- teacher scores
- teacher labels

### 4. Clean the pseudo labels

`3_clean_pseudo.py` removes the extra class and remaps labels.

- Input: raw pseudo-label JSON.
- Output: `bccd_teacher_pseudo_train_clean.json`.

### 5. Train baseline DETR

`4_train_detr_baseline.py` trains DETR using only the ground truth labels.

- Input: clean ground-truth annotations.
- Output: baseline DETR checkpoint.

### 6. Train distillation variants

The distillation scripts all reuse the same clean pseudo labels.

- `5_train_detr_fixed_distill.py` uses fixed weights.
- `6_train_detr_learnable_gate.py` learns weights with a gate.
- `6_train_detr_prior_gate_class_specific.py` uses class-specific gate heads.
- `6_train_detr_prior_gate_generalized.py` uses class-frequency boosts.
- `6_train_detr_prior_gate_platelet_boost.py` boosts Platelets manually.

### 7. Evaluate on validation

The evaluation scripts load checkpoints and score only the validation split.

- Prediction threshold: 0.3 confidence
- Matching threshold: IoU 0.5
- Metric: class-wise F1@50 and macro F1@50

## Why the Method Helps

The core problem is that DETR struggles more on dense small objects, especially tiny platelets.

The teacher helps because Faster R-CNN is better at local spatial detail.

The gate helps because:

- not all teacher boxes are equally useful
- confident large boxes may be easier to trust
- small hard boxes may need special emphasis

So the project gradually moves from:

- plain distillation
- to weighted distillation
- to learnable, prior-guided weighting

## Important Things to Remember for Evaluation

- The project is not training on a custom local dataset. It uses the Hugging Face BCCD dataset.
- The raw dataset has an extra label, so the scripts filter and remap labels carefully.
- The teacher is only used during training and pseudo-label generation.
- At test time, only the DETR student is used.
- The evaluation is a custom F1@50 style metric, not official COCO mAP.

## One Important Check

There is a likely checkpoint-path mismatch to be aware of.

- `6_train_detr_learnable_gate.py` saves to `detr_prior_guided_gate_bccd_40ep/best.pth`
- `7_eval_models.py` and `8_eval_all_models.py` look for `detr_learnable_gate_bccd/best.pth`

If you run the evaluation scripts as-is, that mismatch may cause a missing-file error unless the folder name was changed elsewhere.

## Mermaid Flowchart

```mermaid
flowchart TD
    A[Raw BCCD dataset\nFrancesco/bccd-ouzjz] --> B[1.py\nTrain Faster R-CNN teacher]
    B --> C[teacher_best.pth]
    C --> D[2_generate_pseudo.py\nGenerate teacher pseudo labels]
    D --> E[bccd_teacher_pseudo_train.json]
    E --> F[3_clean_pseudo.py\nKeep only Platelets, RBC, WBC]
    F --> G[bccd_teacher_pseudo_train_clean.json]

    G --> H[4_train_detr_baseline.py\nTrain plain DETR]
    H --> I[detr_baseline_bccd/final_model]

    G --> J[5_train_detr_fixed_distill.py\nFixed distillation]
    I --> J
    J --> K[detr_fixed_distill_bccd/best.pth]

    G --> L[6_train_detr_learnable_gate.py\nLearnable gate distillation]
    I --> L
    L --> M[detr_prior_guided_gate_bccd_40ep/best.pth]

    G --> N[6_train_detr_prior_gate_class_specific.py\nClass-specific gate]
    I --> N
    N --> O[detr_prior_guided_gate_class_specific_40ep/best.pth]

    G --> P[6_train_detr_prior_gate_generalized.py\nGeneralized class boost]
    I --> P
    P --> Q[detr_prior_guided_gate_generalized_40ep/best.pth]

    G --> R[6_train_detr_prior_gate_platelet_boost.py\nPlatelet boost variant]
    I --> R
    R --> S[detr_prior_guided_gate_platelet_boost_40ep/best.pth]

    K --> T[7_eval_models.py\nValidation evaluation]
    M --> T
    O --> U[8_eval_all_models.py\nCompare multiple variants]
    Q --> U
    S --> U
    I --> T
    I --> U

    T --> V[Class-wise Precision, Recall, F1@50]
    U --> V
```

## Short Summary You Can Say in Class

This project trains a Faster R-CNN teacher on BCCD, uses it to create pseudo labels, cleans those labels, then trains several DETR models with increasing levels of distillation and adaptive weighting. The final goal is to improve DETR on dense small objects like platelets by making teacher supervision smarter instead of treating every teacher box the same.
