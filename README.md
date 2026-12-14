# Smart Photo Album

**Organizing photo collections with machine learning and natural language processing**

A camera roll might contain photos from a morning walk, a few unrelated screenshots and an evening celebration. This project uses capture times, location metadata and captions to group related photos into stories, label each story and select representative shots.

Developed for **Huawei Poland Tech Arena 2026**. This portfolio repository contains the research and inference code. The original albums, fitted models and competition materials are excluded. The [synthetic example](#try-feature-extraction) runs without them.

## How it works

The pipeline first estimates which photos belong to an event. It then groups the remaining photos in time order, predicts one category per group and ranks the photos within each story.

```mermaid
flowchart TD
    A[Album metadata and captions] --> B[Extract time, location and text features]
    B --> C[Detect unrelated photos]
    C -->|Retained photos| D[Group photos into stories]
    C -->|Excluded photos| H[Return one result per photo]
    D --> E[Combine photo, story and semantic predictions]
    E --> F[Rank photos within each story]
    F --> H
```

| Decision | Approach |
| --- | --- |
| Which photos belong to an event? | Logistic regression combines TF-IDF text features with structured metadata and context from neighboring photos. |
| Where does one story end? | After filtering, the pipeline recalculates time gaps between retained photos. A long pause starts a new group. Very small groups are excluded. |
| What happened? | A weighted ensemble combines individual photo predictions, a classifier trained on whole stories and a classifier using Model2Vec caption embeddings. |
| Which shots best represent the story? | A ranking model uses relative position, timing, caption similarity and predicted story type. Larger stories can receive more highlights. |

**Why the order matters.** An unrelated photo between two events can make a long pause look like two short gaps. Removing it before segmentation can reveal the boundary. The trade-off is that an incorrectly discarded photo cannot be selected as a highlight later.

## Project structure and workflow

The numbered scripts follow the development sequence. The shared preprocessing module keeps feature extraction consistent between training and inference.

| Step | File | Purpose |
| --- | --- | --- |
| 01 | [01_eda.py](01_eda.py) | Explore missing values, time gaps, geographic movement and label distributions. |
| 02 | [02_data_preparation.py](02_data_preparation.py) | Split complete albums into training, validation and test sets. Save feature tables and a split manifest. |
| 03 | [03_noise_detection.py](03_noise_detection.py) | Compare baselines, tune the decision threshold and analyze false positives and false negatives. |
| 04 | [04_story_segmentation.py](04_story_segmentation.py) | Evaluate how filtering and time thresholds affect story boundaries and overlap. |
| 05 | [05_story_classification.py](05_story_classification.py) | Compare feature sets, combine three classifiers and save the encoder and model configuration. |
| 06 | [06_key_photo_selection.py](06_key_photo_selection.py) | Generate out-of-fold story predictions, train the highlight model and compare ranking strategies. |
| 07 | [07_inference_pipeline.py](07_inference_pipeline.py) | Load fitted models, process complete albums and export predictions in input order. |
| Shared | [preprocessing.py](preprocessing.py) | Parse captions, compute distances with the Haversine formula and derive features from neighboring photos. |

## Validation design

- **Keep albums together.** Nearby photos often share nearly identical captions, locations and timestamps. Grouped splits keep photos from the same album on one side of each split.
- **Train the ranker on realistic predictions.** For each training fold, the story classifiers predict categories for albums they did not train on. The highlight model learns from these predictions, including classification mistakes.
- **Evaluate each decision separately.** F1 measures noise detection and highlight selection. Intersection over union measures story overlap. Accuracy and macro F1 measure category prediction, with macro F1 giving equal weight to each category.

These metrics describe the evaluation approach. Reproducing numerical results requires labeled albums and a compatible training environment.

## Try feature extraction

From the repository root, install NumPy and pandas in a Python environment. The example uses three fictional records and the same feature function as the full pipeline.

```bash
python -m pip install numpy pandas
```

```python
import json
import pandas as pd
from preprocessing import build_photo_features

album = pd.DataFrame({
    "event_id": ["a", "b", "c"],
    "timestamp": [
        "2026-01-01T09:00:00Z",
        "2026-01-01T09:02:00Z",
        "2026-01-01T12:00:00Z",
    ],
    "lat": [52.20, 52.20, 52.22],
    "lng": [21.00, 21.00, 21.02],
    "POI": ["Garden", "Garden", "Cafe"],
    "POI_cat": ["Park", "Park", "Restaurant"],
    "AOI": ["West", "West", "East"],
    "AOI_cat": ["Urban"] * 3,
    "Labels": ["flowers", "trees", "lunch"],
    "Caption": [json.dumps({"<TITLE>": title}) for title in
                ["Spring flowers", "Tall trees", "Lunch with friends"]],
})

features = build_photo_features(album)
print(features[["event_id", "gap_from_prev_seconds", "caption_title"]])
assert features["gap_from_prev_seconds"].iloc[1:].tolist() == [120, 10680]
```

The first photo has no previous neighbor. The next two gaps are **2 minutes** and **2 hours 58 minutes**. This example verifies feature extraction only.

## Running the full workflow

1. Install the research dependencies with `python -m pip install -r requirements.txt`. Some versions are unpinned, so the file does not fully reproduce the original environment.
2. Use compatible, authorized data. The research scripts expect one tab-separated file per album in `train/`. Adapt the album-specific examples in steps 01 and 04 to your filenames.
3. Run steps 01–06 from the project root using an IPython environment that supports `# %%` cells and `display()`. Step 05 downloads the pretrained encoder on first use. Adapting the labels or data schema may also require changes to the training scripts.
4. Once the fitted models, encoder and configuration are available in `pipeline_data/`, run inference on a complete album.

```bash
python 07_inference_pipeline.py album.csv predictions.csv --models pipeline_data
```

The output associates each photo with its story, predicted category and highlight flag. Keep each album intact during inference because splitting it into batches changes the neighboring photos available to the model.

**Limitation.** The pipeline reads metadata and captions. It cannot directly judge blur, lighting or facial expressions from image pixels.

## Tools and credits

Python · pandas · NumPy · scikit-learn · SciPy · Matplotlib · Seaborn · Joblib

The semantic classifier uses [Model2Vec](https://github.com/MinishLab/model2vec) and MinishLab’s [potion-base-8M](https://huggingface.co/minishlab/potion-base-8M) encoder, both published under the MIT license. The repository does not pin the Model2Vec package version or encoder revision. See [requirements.txt](requirements.txt) for the dependency list.
