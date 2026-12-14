# %% Imports

import numpy as np
import pandas as pd
try:
    from IPython.display import display
except ImportError:
    display = print
# %%
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from scipy.optimize import linear_sum_assignment
import matplotlib.pyplot as plt

# %% Load datasets

train_features = pd.read_pickle(
    "processed_data/train_features.pkl"
)

val_features = pd.read_pickle(
    "processed_data/val_features.pkl"
)
# %%
def prepare_story_rows(features):
    df = features.loc[features['story_id'].ne('Noise')].copy()
    df = df.sort_values(['album_id', 'timestamp_utc'], kind='stable').reset_index(drop=True)
    g = df.groupby('album_id', sort=False)
    df['first_photo'] = g.cumcount().eq(0)
    df['previous_story_id'] = g['story_id'].shift()
    df['gap_story_prev_seconds'] = g['timestamp_utc'].diff().dt.total_seconds()
    df['true_boundary'] = (df['first_photo'] | df['story_id'].ne(df['previous_story_id'])).astype(int)
    return df

train_story = prepare_story_rows(train_features)
val_story = prepare_story_rows(val_features)
# %%
# %% Inspect boundary distribution
for name, df in [('Train', train_story), ('Validation', val_story)]:
    transitions = df.loc[~df['first_photo']]
    print(name, 'photos:', len(df), 'transitions:', len(transitions),
          'boundaries:', transitions['true_boundary'].sum(),
          'boundary rate:', transitions['true_boundary'].mean())
    print(transitions.groupby('true_boundary')['gap_story_prev_seconds'].describe())

# %% Time-only prediction and story reconstruction

def predict_time_boundaries(df, threshold_minutes):
    return (df['first_photo'] | df['gap_story_prev_seconds'].gt(threshold_minutes * 60)).astype(int)


def reconstruct_stories(df, boundaries):
    return boundaries.groupby(df['album_id'], sort=False).cumsum()

# %% Local story IoU diagnostic (not verified against official scorer)
def story_iou(true_ids, pred_ids):
    counts = pd.crosstab(np.asarray(true_ids), np.asarray(pred_ids)).to_numpy(dtype=float)
    if counts.size == 0:
        return np.nan
    unions = counts.sum(axis=1, keepdims=True) + counts.sum(axis=0, keepdims=True) - counts
    iou = np.divide(counts, unions, out=np.zeros_like(counts), where=unions > 0)
    rows, cols = linear_sum_assignment(-iou)
    return iou[rows, cols].sum() / max(iou.shape)


def evaluate_threshold(df, threshold_minutes, dataset):
    pred = predict_time_boundaries(df, threshold_minutes)
    mask = ~df['first_photo']
    y, p = df.loc[mask, 'true_boundary'], pred.loc[mask]
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    stories = reconstruct_stories(df, pred)
    analysis = df.assign(pred_story_id=stories)
    album_scores = [story_iou(g['story_id'], g['pred_story_id']) for _, g in analysis.groupby('album_id')]
    return {'Dataset': dataset, 'Threshold minutes': threshold_minutes,
            'Accuracy': accuracy_score(y, p), 'Precision': precision_score(y, p, zero_division=0),
            'Recall': recall_score(y, p, zero_division=0), 'F1': f1_score(y, p, zero_division=0),
            'FP': fp, 'FN': fn, 'Mean album IoU': np.nanmean(album_scores)}

# %% Compare time thresholds on Train and Validation
thresholds = [5, 10, 15, 20, 30, 45, 60, 90, 120]
results_df = pd.DataFrame([evaluate_threshold(df, t, name)
                           for name, df in [('Train', train_story), ('Validation', val_story)]
                           for t in thresholds])
print(results_df.round(4).to_string(index=False))
val_results = results_df.loc[results_df['Dataset'].eq('Validation')]
best_result = val_results.sort_values(['Mean album IoU', 'F1'], ascending=False).iloc[0]
best_time_threshold = float(best_result['Threshold minutes'])
print('\nBest validation time threshold (oracle IoU):')
print(best_result.to_string())
# %% Compare curves
for metric in ['F1', 'Mean album IoU']:
    fig, ax = plt.subplots(figsize=(9, 5))
    for name, group in results_df.groupby('Dataset'):
        ax.plot(group['Threshold minutes'], group[metric], marker='o', label=name)
    ax.set(xlabel='Threshold (minutes)', ylabel=metric, title=f'Time-only baseline: {metric}')
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
plt.show()
# %%
# %% Per-album diagnostics for selected threshold
val_story['pred_boundary'] = predict_time_boundaries(val_story, best_time_threshold)
val_story['pred_story_id'] = reconstruct_stories(val_story, val_story['pred_boundary'])
album_results = []
for album_id, g in val_story.groupby('album_id'):
    transitions = g.loc[~g['first_photo']]
    album_results.append({'Album': album_id, 'Photos': len(g), 'True stories': g['story_id'].nunique(),
                          'Predicted stories': g['pred_story_id'].nunique(),
                          'Boundary F1': f1_score(transitions['true_boundary'], transitions['pred_boundary'], zero_division=0),
                          'Story IoU': story_iou(g['story_id'], g['pred_story_id'])})
album_results_df = pd.DataFrame(album_results)
print(album_results_df.round(4).to_string(index=False))
# %%
# %% Load trained Noise Detection model

import joblib

noise_artifact = joblib.load(
    "pipeline_data/noise_model.joblib"
)

noise_model = noise_artifact["model"]

noise_threshold = noise_artifact["threshold"]

print("Noise threshold:", noise_threshold)
# %%
# %% Predict Noise on Validation Set

val_pipeline = val_features.copy()

val_pipeline["noise_probability"] = (
    noise_model.predict_proba(
        val_pipeline
    )[:, 1]
)

val_pipeline["predicted_noise"] = (
    val_pipeline["noise_probability"]
    >= noise_threshold
).astype(int)

print(
    val_pipeline["predicted_noise"]
    .value_counts()
)
# %%
# %% Prepare predicted story rows

def prepare_predicted_story_rows(features):

    df = features.loc[
        features["predicted_noise"].eq(0)
    ].copy()

    df = df.sort_values(
        ["album_id", "timestamp_utc"],
        kind="stable"
    ).reset_index(drop=True)

    g = df.groupby("album_id", sort=False)

    df["first_photo"] = (
        g.cumcount().eq(0)
    )

    df["gap_story_prev_seconds"] = (
        g["timestamp_utc"]
        .diff()
        .dt.total_seconds()
    )

    return df


val_predicted_story = (
    prepare_predicted_story_rows(val_pipeline)
)
# %%
# %% Realistic Time-only segmentation

story_threshold = 30

val_predicted_story["predicted_boundary"] = (
    predict_time_boundaries(
        val_predicted_story,
        story_threshold
    )
)

val_predicted_story["predicted_story_id"] = (
    reconstruct_stories(
        val_predicted_story,
        val_predicted_story["predicted_boundary"]
    )
    .astype(str)
)
# %%
# %% Restore predictions for the complete album

prediction_cols = [
    "album_id",
    "event_id",
    "predicted_story_id"
]

val_pipeline = val_pipeline.merge(
    val_predicted_story[prediction_cols],
    on=["album_id", "event_id"],
    how="left",
    validate="one_to_one"
)

val_pipeline["predicted_story_id"] = (
    val_pipeline["predicted_story_id"]
    .fillna("Noise")
)

assert len(val_pipeline) == len(val_features)

print(
    val_pipeline[
        [
            "album_id",
            "event_id",
            "story_id",
            "predicted_story_id",
            "noise_probability"
        ]
    ].head(20)
)
# %%
# %% Evaluate realistic Story IoU

def calculate_story_iou(group):

    true_stories = [
        set(story["event_id"])
        for _, story in (
            group.loc[group["story_id"].ne("Noise")]
            .groupby("story_id")
        )
    ]

    predicted_stories = [
        set(story["event_id"])
        for _, story in (
            group.loc[
                group["predicted_story_id"].ne("Noise")
            ]
            .groupby("predicted_story_id")
        )
    ]

    denominator = max(
        len(true_stories),
        len(predicted_stories)
    )

    if denominator == 0:
        return 1.0

    if not true_stories or not predicted_stories:
        return 0.0

    iou_matrix = np.zeros(
        (
            len(true_stories),
            len(predicted_stories)
        )
    )

    for i, true_story in enumerate(true_stories):
        for j, predicted_story in enumerate(
            predicted_stories
        ):

            intersection = len(
                true_story & predicted_story
            )

            union = len(
                true_story | predicted_story
            )

            iou_matrix[i, j] = (
                intersection / union
            )

    rows, cols = linear_sum_assignment(
        -iou_matrix
    )

    return (
        iou_matrix[rows, cols].sum()
        / denominator
    )


pipeline_results = []

for album_id, group in val_pipeline.groupby(
    "album_id"
):

    pipeline_results.append({
        "Album": album_id,
        "Photos": len(group),
        "True stories": (
            group.loc[group["story_id"].ne("Noise"),
                      "story_id"].nunique()
        ),
        "Predicted stories": (
            group.loc[
                group["predicted_story_id"].ne("Noise"),
                "predicted_story_id"
            ].nunique()
        ),
        "Story IoU": calculate_story_iou(group)
    })

pipeline_results_df = pd.DataFrame(
    pipeline_results
)

display(pipeline_results_df.round(4))

print(
    "Realistic Mean Album IoU:",
    pipeline_results_df["Story IoU"].mean()
)
# %%
# %% True vs predicted story sizes

true_story_sizes = (
    val_pipeline.loc[
        val_pipeline["story_id"].ne("Noise")
    ]
    .groupby(["album_id", "story_id"])
    .size()
)

predicted_story_sizes = (
    val_pipeline.loc[
        val_pipeline["predicted_story_id"].ne("Noise")
    ]
    .groupby(["album_id", "predicted_story_id"])
    .size()
)

size_comparison = pd.DataFrame({
    "True stories": true_story_sizes.describe(),
    "Predicted stories": predicted_story_sizes.describe()
})

display(size_comparison.round(2))
# %%
# %% Small story distribution

small_story_results = []

for size in [1, 2, 3, 4, 5, 10]:

    small_story_results.append({
        "Max story size": size,
        "True stories": (
            true_story_sizes <= size
        ).sum(),
        "Predicted stories": (
            predicted_story_sizes <= size
        ).sum()
    })

small_story_df = pd.DataFrame(
    small_story_results
)

display(small_story_df)
# %% Predicted story diagnostics

story_diagnostics = (
    val_pipeline.loc[
        val_pipeline["predicted_story_id"].ne("Noise")
    ]
    .groupby(
        ["album_id", "predicted_story_id"]
    )
    .agg(
        photo_count=("event_id", "size"),

        true_noise_count=(
            "story_id",
            lambda x: x.eq("Noise").sum()
        ),

        true_story_count=(
            "story_id",
            lambda x: x[x.ne("Noise")].nunique()
        ),

        mean_noise_probability=(
            "noise_probability", "mean"
        ),

        min_noise_probability=(
            "noise_probability", "min"
        ),

        max_noise_probability=(
            "noise_probability", "max"
        ),

        duration_seconds=(
            "timestamp_utc",
            lambda x: (
                x.max() - x.min()
            ).total_seconds()
        )
    )
    .reset_index()
)

story_diagnostics["true_noise_ratio"] = (
    story_diagnostics["true_noise_count"] /
    story_diagnostics["photo_count"]
)

display(
    story_diagnostics
    .sort_values(
        ["true_noise_ratio", "photo_count"],
        ascending=[False, True]
    )
    .round(4)
    .head(30)
)
# %%
# %% Identify stories containing only noise

pure_noise_stories = story_diagnostics.loc[
    story_diagnostics["true_noise_ratio"].eq(1)
].copy()

print(
    "Total pure noise stories:",
    len(pure_noise_stories)
)

display(
    pure_noise_stories
    .sort_values(["album_id", "photo_count"])
    .round(4)
)

display(
    pure_noise_stories
    .groupby("album_id")
    .size()
    .rename("Pure noise stories")
)
# %%
# %% Reusable realistic segmentation pipeline

def run_segmentation(
    features,
    noise_probabilities,
    noise_threshold,
    story_threshold
):

    df = features.copy()

    df["noise_probability"] = (
        noise_probabilities
    )

    df["predicted_noise"] = (
        df["noise_probability"] >= noise_threshold
    ).astype(int)

    story_rows = prepare_predicted_story_rows(df)

    story_rows["predicted_boundary"] = (
        predict_time_boundaries(
            story_rows,
            story_threshold
        )
    )

    story_rows["predicted_story_id"] = (
        reconstruct_stories(
            story_rows,
            story_rows["predicted_boundary"]
        ).astype(str)
    )

    df = df.merge(
        story_rows[
            [
                "album_id",
                "event_id",
                "predicted_story_id"
            ]
        ],
        on=["album_id", "event_id"],
        how="left",
        validate="one_to_one"
    )

    df["predicted_story_id"] = (
        df["predicted_story_id"]
        .fillna("Noise")
    )

    return df
# %%
# %% Joint threshold optimization

noise_thresholds = [
    0.20, 0.25, 0.30, 0.35,
    0.40, 0.45, 0.50
]

story_thresholds = [
    20, 25, 30, 35, 45, 60
]

# Calculate probabilities only once
val_noise_proba = noise_model.predict_proba(
    val_features
)[:, 1]

joint_results = []

for n_threshold in noise_thresholds:

    for s_threshold in story_thresholds:

        predictions = run_segmentation(
            features=val_features,
            noise_probabilities=val_noise_proba,
            noise_threshold=n_threshold,
            story_threshold=s_threshold
        )

        album_ious = [
            calculate_story_iou(group)
            for _, group in predictions.groupby(
                "album_id"
            )
        ]

        actual_noise = (
            predictions["story_id"].eq("Noise")
        )

        predicted_noise = (
            predictions["predicted_story_id"].eq("Noise")
        )

        lost_key_photos = (
            ~actual_noise &
            predicted_noise &
            predictions["key_photo"].eq("Y")
        ).sum()

        predicted_story_count = (
            predictions.loc[~predicted_noise]
            .groupby("album_id")["predicted_story_id"]
            .nunique()
            .sum()
        )

        joint_results.append({
            "Noise threshold": n_threshold,
            "Story threshold": s_threshold,

            "Noise Precision": precision_score(
                actual_noise,
                predicted_noise,
                zero_division=0
            ),

            "Noise Recall": recall_score(
                actual_noise,
                predicted_noise,
                zero_division=0
            ),

            "Noise F1": f1_score(
                actual_noise,
                predicted_noise,
                zero_division=0
            ),

            "Mean Album IoU": np.mean(album_ious),

            "Minimum Album IoU": np.min(album_ious),

            "Predicted Stories": predicted_story_count,

            "Lost Key Photos": lost_key_photos
        })

joint_results_df = (
    pd.DataFrame(joint_results)
    .sort_values(
        "Mean Album IoU",
        ascending=False
    )
    .reset_index(drop=True)
)

display(
    joint_results_df.head(20).round(4)
)
# %%
# %% Joint threshold heatmap

import seaborn as sns

iou_pivot = joint_results_df.pivot(
    index="Noise threshold",
    columns="Story threshold",
    values="Mean Album IoU"
)

plt.figure(figsize=(10, 6))

sns.heatmap(
    iou_pivot,
    annot=True,
    fmt=".4f",
    cmap="YlGnBu"
)

plt.title(
    "Joint Threshold Optimization — Story IoU"
)

plt.xlabel("Story threshold (minutes)")
plt.ylabel("Noise threshold")

plt.tight_layout()
plt.show()
# %%
# %% Verify minimum true story size

for name, df in [
    ("Train", train_features),
    ("Validation", val_features)
]:

    sizes = (
        df[df["story_id"].ne("Noise")]
        .groupby(["album_id", "story_id"])
        .size()
    )

    print(f"\n{name}")
    print("Minimum story size:", sizes.min())
    print("Maximum story size:", sizes.max())
    print("Median story size:", sizes.median())
    print("Stories below 8 photos:", (sizes < 8).sum())
# %%
# %% Small story refinement

def refine_small_stories(predictions, min_story_size=8):

    df = predictions.copy()

    story_mask = df["predicted_story_id"].ne("Noise")

    story_sizes = (
        df.loc[story_mask]
        .groupby(["album_id", "predicted_story_id"])
        ["event_id"]
        .transform("size")
    )

    remove_idx = story_sizes[
        story_sizes < min_story_size
    ].index

    df.loc[remove_idx, "predicted_story_id"] = "Noise"

    df["predicted_noise"] = (
        df["predicted_story_id"].eq("Noise")
    ).astype(int)

    return df
# %%
# %% Evaluate contextual refinement

refinement_results = []

for noise_th in [0.25, 0.40]:

    predictions = run_segmentation(
        features=val_features,
        noise_probabilities=val_noise_proba,
        noise_threshold=noise_th,
        story_threshold=30
    )

    for min_size in [1, 2, 3, 4, 6, 8]:

        refined = refine_small_stories(
            predictions,
            min_story_size=min_size
        )

        actual_noise = refined["story_id"].eq("Noise")

        predicted_noise = (
            refined["predicted_story_id"].eq("Noise")
        )

        album_ious = [
            calculate_story_iou(group)
            for _, group in refined.groupby("album_id")
        ]

        refinement_results.append({
            "Noise threshold": noise_th,
            "Min Story Size": min_size,

            "Mean Album IoU": np.mean(album_ious),
            "Minimum Album IoU": np.min(album_ious),

            "Noise Precision": precision_score(
                actual_noise, predicted_noise,
                zero_division=0
            ),

            "Noise Recall": recall_score(
                actual_noise, predicted_noise,
                zero_division=0
            ),

            "Noise F1": f1_score(
                actual_noise, predicted_noise,
                zero_division=0
            ),

            "Predicted Stories": (
                refined.loc[~predicted_noise]
                .groupby("album_id")["predicted_story_id"]
                .nunique().sum()
            ),

            "Lost Key Photos": (
                ~actual_noise &
                predicted_noise &
                refined["key_photo"].eq("Y")
            ).sum()
        })

refinement_df = (
    pd.DataFrame(refinement_results)
    .sort_values("Mean Album IoU", ascending=False)
    .reset_index(drop=True)
)

display(refinement_df.round(4))
# %%
# %% Final Story Segmentation evaluation

NOISE_THRESHOLD = 0.40
STORY_THRESHOLD = 30
MIN_STORY_SIZE = 4

final_results = []
final_predictions = {}

for name, features in [
    ("Train", train_features),
    ("Validation", val_features)
]:

    probabilities = noise_model.predict_proba(
        features
    )[:, 1]

    predictions = run_segmentation(
        features=features,
        noise_probabilities=probabilities,
        noise_threshold=NOISE_THRESHOLD,
        story_threshold=STORY_THRESHOLD
    )

    refined = refine_small_stories(
        predictions,
        min_story_size=MIN_STORY_SIZE
    )

    final_predictions[name] = refined

    for album_id, group in refined.groupby("album_id"):

        actual_noise = group["story_id"].eq("Noise")

        predicted_noise = (
            group["predicted_story_id"].eq("Noise")
        )

        final_results.append({
            "Dataset": name,
            "Album": album_id,

            "Story IoU": calculate_story_iou(group),

            "True Stories": (
                group.loc[~actual_noise, "story_id"]
                .nunique()
            ),

            "Predicted Stories": (
                group.loc[
                    ~predicted_noise,
                    "predicted_story_id"
                ].nunique()
            ),

            "Noise F1": f1_score(
                actual_noise,
                predicted_noise,
                zero_division=0
            ),

            "Lost Key Photos": (
                ~actual_noise &
                predicted_noise &
                group["key_photo"].eq("Y")
            ).sum()
        })

final_results_df = pd.DataFrame(final_results)

display(
    final_results_df
    .groupby("Dataset")[["Story IoU", "Noise F1"]]
    .agg(["mean", "std", "min", "max"])
    .round(4)
)

display(
    final_results_df.loc[
        final_results_df["Dataset"].eq("Validation")
    ].round(4)
)
# %%
# %% Inspect worst train albums

display(
    final_results_df.loc[
        final_results_df["Dataset"].eq("Train")
    ]
    .sort_values("Story IoU")
    .head(5)
    .round(4)
)
# %%
# %% Analyze missed boundaries in Athens

athens = final_predictions["Train"].loc[
    lambda df: (
        df["album_id"].eq("athens") &
        df["story_id"].ne("Noise") &
        df["predicted_story_id"].ne("Noise")
    )
].copy()

athens = athens.sort_values(
    "timestamp_utc",
    kind="stable"
)

athens["previous_true_story"] = (
    athens["story_id"].shift()
)

athens["previous_predicted_story"] = (
    athens["predicted_story_id"].shift()
)

athens["previous_story_type"] = (
    athens["story_type"].shift()
)

athens["gap_minutes"] = (
    athens["timestamp_utc"]
    .diff()
    .dt.total_seconds() / 60
)

missed_boundaries = athens.loc[
    athens["previous_true_story"].notna() &
    athens["story_id"].ne(
        athens["previous_true_story"]
    ) &
    athens["predicted_story_id"].eq(
        athens["previous_predicted_story"]
    )
]

display(
    missed_boundaries[[
        "previous_true_story",
        "story_id",
        "previous_story_type",
        "story_type",
        "predicted_story_id",
        "gap_minutes",
        "caption_title"
    ]].round(2)
)
# %%
