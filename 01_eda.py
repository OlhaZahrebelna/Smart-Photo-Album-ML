# %%
import sys
import numpy as np
import pandas as pd
import sklearn
import torch
from pathlib import Path
import onnxruntime as ort
from IPython.display import display

print("Python:", sys.version)
print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)
print("Scikit-learn:", sklearn.__version__)
print("PyTorch:", torch.__version__)
print("ONNX Runtime:", ort.__version__)
# %%
df = pd.read_csv("train/athens.txt", sep="\t")

df.head()
# %%
df.shape
df.info()
# %%
files = sorted(Path("train").glob("*.txt"))

print("Number of albums:", len(files))
# %%
for file in files:
    print(file.name)
# %%
albums = []

for file in files:
    df = pd.read_csv(file, sep="\t")
    df["album_id"] = file.stem
    albums.append(df)

train_df = pd.concat(albums, ignore_index=True)
# %%
print("Number of albums:", train_df["album_id"].nunique())
print("Number of photos:", len(train_df))
print("Number of columns:", train_df.shape[1])
# %%
train_df.info()
# %%
train_df.head()
# %%
train_df.groupby("album_id").size().sort_values(ascending=False)
# %%
train_df["story_type"].value_counts()
# %%
train_df["story_type"].value_counts()
# %%
train_df["key_photo"].value_counts(normalize=True)
# %%
train_df.isna().mean().mul(100).sort_values(ascending=False)
# %%
for col in train_df.columns:
    missing = (
        train_df[col]
        .astype("string")
        .str.strip()
        .str.lower()
        .isin(["", "-", "unknown", "none", "null", "nan", "n/a"])
        .sum()
    )

    print(f"{col}: {missing}")
# %%
train_df[["lat", "lng"]].describe()
# %%
stories_df = train_df[
    train_df["story_id"] != "Noise"
].copy()
# %%
story_sizes = (
    stories_df
    .groupby(["album_id", "story_id"])
    .size()
)

story_sizes.describe()
# %%
train_df.groupby("album_id")[["lat", "lng"]].nunique()
# %%
import matplotlib.pyplot as plt

plt.figure(figsize=(12, 7))

plt.scatter(
    train_df["lng"],
    train_df["lat"],
    alpha=0.3,
    s=5
)

plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.title("Geographical Distribution of Photos")
plt.show()
# %%
story_sizes.skew()
# %%
plt.figure(figsize=(10, 5))
plt.hist(story_sizes, bins=40, edgecolor="black")
plt.axvline(story_sizes.mean(), label="Mean", linestyle="--")
plt.axvline(story_sizes.median(), label="Median")
plt.xlabel("Photos per story")
plt.ylabel("Number of stories")
plt.title("Distribution of Story Sizes")
plt.legend()
plt.show()
# %%
story_category_sizes = (
    train_df[
        (train_df["story_id"] != "Noise") &
        (train_df["story_type"] != "-")
    ]
    .groupby(["album_id", "story_id", "story_type"])
    .size()
    .reset_index(name="photo_count")
)

story_category_sizes.groupby("story_type")[
    "photo_count"
].agg(
    ["count", "mean", "median", "std", "min", "max"]
).sort_values("mean", ascending=False)
# %%
(
    train_df[train_df["story_type"] != "-"]
    .groupby(["album_id", "story_id"])["story_type"]
    .nunique()
    .value_counts()
)
# %%
train_df[
    ["album_id", "timestamp", "Gap_from_prev", "story_id"]
].head(20)
# %%
temporal_df = train_df.copy()

temporal_df["timestamp"] = pd.to_datetime(
    temporal_df["timestamp"],
    utc=True
)

temporal_df = temporal_df.sort_values(
    ["album_id", "timestamp"]
)

temporal_df["gap_seconds"] = (
    temporal_df.groupby("album_id")["timestamp"]
    .diff()
    .dt.total_seconds()
)

temporal_df["gap_minutes"] = (
    temporal_df["gap_seconds"] / 60
)
# %%
temporal_df["prev_story_id"] = (
    temporal_df.groupby("album_id")["story_id"]
    .shift(1)
)
# %%
current_noise = temporal_df["story_id"].eq("Noise")
previous_noise = temporal_df["prev_story_id"].eq("Noise")

same_story = (
    temporal_df["story_id"]
    == temporal_df["prev_story_id"]
)

conditions = [
    temporal_df["prev_story_id"].isna(),
    current_noise & previous_noise,
    ~current_noise & previous_noise,
    current_noise & ~previous_noise,
    same_story
]

choices = [
    "First photo",
    "Noise to Noise",
    "Noise to Story",
    "Story to Noise",
    "Within Story"
]

temporal_df["transition_type"] = np.select(
    conditions,
    choices,
    default="Between Stories"
)
# %%
temporal_df.groupby("transition_type")[
    "gap_minutes"
].describe()
# %%
import seaborn as sns

plot_df = temporal_df[
    temporal_df["gap_seconds"] > 0
]

plt.figure(figsize=(12, 6))

sns.boxplot(
    data=plot_df,
    x="transition_type",
    y="gap_seconds"
)

plt.yscale("log")
plt.xticks(rotation=30)
plt.title("Time Gaps by Transition Type")
plt.ylabel("Time Gap in Seconds (Log Scale)")
plt.show()
# %%
thresholds = [5, 10, 15, 30, 60, 120]

for threshold in thresholds:

    print(f"\nThreshold: {threshold} minutes")

    result = (
        temporal_df
        .groupby("transition_type")["gap_minutes"]
        .apply(lambda x: (x > threshold).mean() * 100)
        .round(2)
    )

    print(result)
# %%
story_runs = temporal_df.loc[
    temporal_df["story_id"].ne("Noise") &
    temporal_df["story_id"].ne(
        temporal_df["prev_story_id"]
    )
]

story_runs_count = (
    story_runs
    .groupby(["album_id", "story_id"])
    .size()
)

story_runs_count.value_counts().sort_index()
# %%
non_noise_df = temporal_df[
    temporal_df["story_id"] != "Noise"
].copy()

non_noise_df["prev_non_noise_story"] = (
    non_noise_df.groupby("album_id")["story_id"]
    .shift(1)
)

non_noise_runs = non_noise_df[
    non_noise_df["story_id"].ne(
        non_noise_df["prev_non_noise_story"]
    )
]

(
    non_noise_runs
    .groupby(["album_id", "story_id"])
    .size()
    .value_counts()
    .sort_index()
)
# %%
thresholds = [5, 10, 15, 30, 60, 120]

threshold_results = pd.DataFrame({
    threshold: (
        temporal_df
        .dropna(subset=["gap_minutes"])
        .groupby("transition_type")["gap_minutes"]
        .apply(lambda x: (x > threshold).mean() * 100)
    )
    for threshold in thresholds
}).T.round(2)

threshold_results.index.name = "Threshold (minutes)"

display(threshold_results)
# %%
pd.crosstab(
    train_df["story_id"].eq("Noise"),
    train_df["story_type"].eq("-"),
    rownames=["Is Noise ID"],
    colnames=["Is Noise Type"]
)
# %%
non_noise_df = temporal_df[
    temporal_df["story_id"] != "Noise"
].copy()

non_noise_df["clean_gap_minutes"] = (
    non_noise_df
    .groupby("album_id")["timestamp"]
    .diff()
    .dt.total_seconds() / 60
)

non_noise_df["prev_story"] = (
    non_noise_df
    .groupby("album_id")["story_id"]
    .shift()
)

non_noise_df["same_story"] = (
    non_noise_df["story_id"] ==
    non_noise_df["prev_story"]
)

non_noise_df = non_noise_df.dropna(
    subset=["clean_gap_minutes"]
)
# %%
non_noise_df.groupby("same_story")[
    "clean_gap_minutes"
].describe()
# %%
thresholds = [5, 10, 15, 30, 60, 120]

results = pd.DataFrame({
    threshold: (
        non_noise_df
        .groupby("same_story")["clean_gap_minutes"]
        .apply(lambda x: (x > threshold).mean() * 100)
    )
    for threshold in thresholds
}).T.round(2)

results.columns = [
    "Between Stories",
    "Within Story"
]

results
# %%
short_between = non_noise_df[
    (~non_noise_df["same_story"]) &
    (non_noise_df["clean_gap_minutes"] <= 30)
]

short_between[
    [
        "album_id",
        "story_id",
        "prev_story",
        "story_type",
        "clean_gap_minutes",
        "POI",
        "POI_cat",
        "Caption"
    ]
].head(20)
# %%
long_within = non_noise_df[
    (non_noise_df["same_story"]) &
    (non_noise_df["clean_gap_minutes"] > 30)
]

long_within[
    [
        "album_id",
        "story_id",
        "story_type",
        "clean_gap_minutes",
        "POI",
        "POI_cat",
        "Caption"
    ]
].head(20)
# %%
long_within["story_type"].value_counts()
# %%
error_rate = (
    non_noise_df[non_noise_df["same_story"]]
    .assign(
        is_error=lambda x: x["clean_gap_minutes"] > 30
    )
    .groupby("story_type")
    .agg(
        total_transitions=("is_error", "size"),
        errors=("is_error", "sum"),
        error_rate=("is_error", "mean")
    )
)

error_rate["error_rate"] *= 100

error_rate.sort_values(
    "error_rate",
    ascending=False
)
# %%
non_noise_df = non_noise_df.copy()

for col in ["lat", "lng", "POI", "POI_cat", "Caption"]:
    non_noise_df[f"prev_{col}"] = (
        non_noise_df.groupby("album_id")[col].shift(1)
    )
# %%
import numpy as np

def haversine(lat1, lng1, lat2, lng2):
    R = 6371000  # Earth radius in meters

    lat1 = np.radians(lat1)
    lng1 = np.radians(lng1)
    lat2 = np.radians(lat2)
    lng2 = np.radians(lng2)

    dlat = lat2 - lat1
    dlng = lng2 - lng1

    a = (
        np.sin(dlat / 2)**2 +
        np.cos(lat1) *
        np.cos(lat2) *
        np.sin(dlng / 2)**2
    )

    return 2 * R * np.arcsin(
        np.sqrt(np.clip(a, 0, 1))
    )
# %%
non_noise_df["geo_distance_m"] = haversine(
    non_noise_df["prev_lat"],
    non_noise_df["prev_lng"],
    non_noise_df["lat"],
    non_noise_df["lng"]
)
# %%
non_noise_df.groupby("same_story")[
    "geo_distance_m"
].describe()
# %%
non_noise_df["same_poi"] = (
    non_noise_df["POI"] ==
    non_noise_df["prev_POI"]
)

pd.crosstab(
    non_noise_df["same_story"],
    non_noise_df["same_poi"],
    normalize="index"
).mul(100)
# %%
print(train_df["Caption"].iloc[0])
# %%
non_noise_df[
    (non_noise_df["same_story"]) &
    (non_noise_df["geo_distance_m"] > 10000)
][[
    "album_id",
    "story_id",
    "story_type",
    "clean_gap_minutes",
    "geo_distance_m",
    "prev_POI",
    "POI",
    "Caption"
]].sort_values(
    "geo_distance_m",
    ascending=False
)
# %%
boundary_features = [
    "clean_gap_minutes",
    "geo_distance_m",
    "same_poi"
]
# %%
additional_features = [
    "same_poi_cat",
    "same_aoi",
    "same_aoi_cat",
    "caption_similarity",
    "labels_similarity"
]
# %%
missed_boundaries = non_noise_df[
    (~non_noise_df["same_story"]) &
    (non_noise_df["clean_gap_minutes"] <= 30)
]

missed_boundaries["same_poi"].value_counts(
    normalize=True
).mul(100)
# %%
false_splits = non_noise_df[
    (non_noise_df["same_story"]) &
    (non_noise_df["clean_gap_minutes"] > 30)
]

false_splits["same_poi"].value_counts()
# %%
non_noise_df["speed_kmh"] = (
    non_noise_df["geo_distance_m"] / 1000
) / (
    non_noise_df["clean_gap_minutes"]
    .replace(0, np.nan) / 60
)
# %%
non_noise_df["speed_kmh"].describe(
    percentiles=[0.5, 0.9, 0.95, 0.99]
)
# %%
non_noise_df["unrealistic_speed"] = (
    non_noise_df["speed_kmh"] > 300
).astype(int)
# %%
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

eval_df = non_noise_df.dropna(
    subset=["geo_distance_m", "clean_gap_minutes"]
).copy()

y_true = (~eval_df["same_story"]).astype(int)

time_boundary = eval_df["clean_gap_minutes"] > 30
poi_boundary = ~eval_df["same_poi"]

rules = {
    "Time only": time_boundary,
    "POI only": poi_boundary,
    "Time OR POI": time_boundary | poi_boundary,
    "Time AND POI": time_boundary & poi_boundary
}

results = []

for name, y_pred in rules.items():

    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    results.append({
        "Rule": name,
        "Precision": precision_score(y_true, y_pred),
        "Recall": recall_score(y_true, y_pred),
        "F1": f1_score(y_true, y_pred),
        "False splits": fp,
        "Missed boundaries": fn
    })

pd.DataFrame(results).round(4)
# %%
non_noise_df["log_speed"] = np.log1p(
    non_noise_df["speed_kmh"]
)

non_noise_df["log_distance"] = np.log1p(
    non_noise_df["geo_distance_m"]
)

non_noise_df["log_gap"] = np.log1p(
    non_noise_df["clean_gap_minutes"]
)
# %%
non_noise_df.groupby("same_story")[
    "speed_kmh"
].describe(
    percentiles=[0.5, 0.9, 0.95, 0.99]
)
# %%
pd.crosstab(
    train_df["story_id"].eq("Noise"),
    train_df["story_type"].eq("-"),
    rownames=["Is Noise ID"],
    colnames=["Is Noise Type"]
)
# %%
train_df["Labels"].head(20).tolist()
# %%
import json
from collections import Counter

key_counts = Counter()

invalid_json = 0

for value in train_df["Caption"]:
    try:
        parsed = json.loads(value)

        if isinstance(parsed, dict):
            key_counts.update(parsed.keys())
        else:
            invalid_json += 1

    except (ValueError, TypeError):
        invalid_json += 1

print("Invalid JSON:", invalid_json)

pd.Series(key_counts).sort_values(ascending=False)
# %%
train_df["is_noise"] = (
    train_df["story_id"] == "Noise"
).astype(int)
# %%
train_df["Labels"].value_counts()
# %%
label_noise_stats = (
    train_df
    .groupby("Labels")
    .agg(
        total_photos=("is_noise", "size"),
        noise_photos=("is_noise", "sum"),
        noise_rate=("is_noise", "mean")
    )
)

label_noise_stats["noise_rate"] *= 100

label_noise_stats.sort_values(
    "noise_rate",
    ascending=False
)
# %%
label_key_stats = (
    train_df[train_df["is_noise"] == 0]
    .assign(
        is_key=lambda x: x["key_photo"].eq("Y")
    )
    .groupby("Labels")
    .agg(
        total_photos=("is_key", "size"),
        key_photos=("is_key", "sum"),
        key_rate=("is_key", "mean")
    )
)

label_key_stats["key_rate"] *= 100

label_key_stats.sort_values(
    "key_rate",
    ascending=False
)
# %%
noise_df = temporal_df.copy()

noise_df["is_noise"] = (
    noise_df["story_id"] == "Noise"
).astype(int)

noise_df["gap_to_next"] = (
    noise_df
    .groupby("album_id")["gap_seconds"]
    .shift(-1)
)

noise_df.groupby("is_noise")[
    ["gap_seconds", "gap_to_next"]
].describe()
# %%
highlight_df = temporal_df[
    temporal_df["story_id"] != "Noise"
].copy()

groups = highlight_df.groupby(
    ["album_id", "story_id"]
)

highlight_df["story_position"] = (
    groups.cumcount()
)

highlight_df["story_size"] = (
    groups["event_id"].transform("size")
)

highlight_df["relative_position"] = (
    highlight_df["story_position"] /
    (highlight_df["story_size"] - 1).clip(lower=1)
)
# %%
highlight_df["is_key"] = (
    highlight_df["key_photo"] == "Y"
).astype(int)

highlight_df["position_bin"] = pd.cut(
    highlight_df["relative_position"],
    bins=np.linspace(0, 1, 11),
    include_lowest=True
)

position_stats = (
    highlight_df.groupby(
        "position_bin",
        observed=True
    )["is_key"]
    .mean()
    .mul(100)
)

position_stats.plot(
    kind="bar",
    figsize=(12, 5)
)

plt.ylabel("Key photo rate (%)")
plt.xlabel("Relative position in story")
plt.title("Highlight Moments by Story Position")
plt.xticks(rotation=45)
plt.show()
# %%
## Final EDA Conclusions

### Data Quality and Structure

#- The dataset contains 57,776 photographs, 1,426 stories, 19 story categories and 25 photo label categories.
#- No explicit missing values were detected. Potential structural missing values were identified in `Gap_from_prev`.
#- All captions contain five consistent top-level JSON fields.
#- Geographical coordinates are within valid ranges, although unrealistic movement patterns suggest potential metadata inconsistencies.

### Story Segmentation

#- After removing ground-truth noise photographs, 99.3% of stories are continuous.
#- A 30-minute temporal threshold achieved a diagnostic boundary detection F1 score of 97.43%.
#- Temporal gaps, geographical distances and POI changes demonstrate strong potential for story segmentation.
#- Simple combinations of temporal and POI rules did not outperform the time-only baseline.

### Noise Detection

#- Noise photographs represent 9.14% of the dataset.
#- Noise labels are consistent between `story_id` and `story_type`.
#- The daily_life and document photo labels account for 56.16% of all noise photographs.
#- Noise photographs generally have larger temporal gaps before and after the current photograph.

### Story Classification

#- Each identified story contains exactly one non-noise story category.
#- Story sizes vary considerably across categories.
#- Textual descriptions, photo labels, location categories and story-level contextual features should be evaluated for classification.

### Highlight Moments

#- The target is highly imbalanced, with only 8.39% of photographs labeled as key photos.
#- Gathering and portrait photographs demonstrate relatively high key photo rates.
#- Highlight Moments occur slightly more frequently during the early stages of a story.
#- Semantic and story-level contextual features should be investigated during model development.

### Next Steps

#- Split the dataset into training and validation sets at the album level.
#- Implement reusable preprocessing and feature engineering functions.
#- Train lightweight baseline models for noise detection, story classification and Highlight Moments selection.
#- Evaluate the complete pipeline using the official competition scoring script.
#- Ensure that all preprocessing steps avoid target leakage and comply with inference resource constraints.

#The observed relationships are based on exploratory training data analysis and require album-level validation.