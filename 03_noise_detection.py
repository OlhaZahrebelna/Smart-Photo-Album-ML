# %%
try:
    from IPython.display import display
except ImportError:
    display = print
import pandas as pd
import numpy as np

train_features = pd.read_pickle(
    "processed_data/train_features.pkl"
)

val_features = pd.read_pickle(
    "processed_data/val_features.pkl"
)
# %%
# %%
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder
)

from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)
# %%
# %%
y_train = train_features["story_id"].eq("Noise").astype(int)

y_val = val_features["story_id"].eq("Noise").astype(int)

print("Train distribution:")
print(y_train.value_counts(normalize=True))

print("\nValidation distribution:")
print(y_val.value_counts(normalize=True))
# %%
# %%
temporal_cols = [
    "log_gap_prev",
    "log_gap_next",
    "gap_prev_missing",
    "gap_next_missing"
]

geo_cols = [
    "log_geo_distance_prev",
    "log_geo_distance_next",
    "same_POI_prev",
    "same_POI_next",
    "same_POI_cat_prev",
    "same_POI_cat_next",
    "same_AOI_prev",
    "same_AOI_next",
    "same_AOI_cat_prev",
    "same_AOI_cat_next"
]

categorical_cols = [
    "Labels",
    "POI_cat",
    "AOI_cat",
    "scene_setting"
]

caption_numeric_cols = [
    "title_word_count",
    "gist_word_count",
    "main_entity_count",
    "rest_entity_count"
]

text_col = "caption_text"
# %%
# %%
def evaluate_model(model, X, y, model_name, dataset_name):

    y_pred = model.predict(X)
    y_proba = model.predict_proba(X)[:, 1]

    tn, fp, fn, tp = confusion_matrix(
        y, y_pred, labels=[0, 1]
    ).ravel()

    return {
        "Model": model_name,
        "Dataset": dataset_name,
        "Accuracy": accuracy_score(y, y_pred),
        "Precision": precision_score(
            y, y_pred, zero_division=0
        ),
        "Recall": recall_score(
            y, y_pred, zero_division=0
        ),
        "F1": f1_score(
            y, y_pred, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(y, y_proba) if y.nunique() == 2 else np.nan,
        "Average Precision": average_precision_score(
            y, y_proba
        ),
        "False Positives": fp,
        "False Negatives": fn
    }
# %%
results = []

def evaluate_train_val(model, X_train, X_val, model_name):
    # Replace previous results if a VS Code cell is rerun.
    new_results = [
        evaluate_model(model, X_train, y_train, model_name, "Train"),
        evaluate_model(model, X_val, y_val, model_name, "Validation")
    ]
    results[:] = [r for r in results if r["Model"] != model_name]
    results.extend(new_results)
# %%
dummy_model = DummyClassifier(
    strategy="most_frequent"
)

dummy_model.fit(
    train_features[temporal_cols],
    y_train
)

evaluate_train_val(
    dummy_model,
    train_features[temporal_cols],
    val_features[temporal_cols],
    "Dummy Classifier"
)

display(pd.DataFrame(results).round(4))

# %%
temporal_model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),

    ("scaler", StandardScaler()),

    ("classifier", LogisticRegression(
        max_iter=1000,
        random_state=42
    ))
])

temporal_model.fit(
    train_features[temporal_cols],
    y_train
)

evaluate_train_val(
    temporal_model,
    train_features[temporal_cols],
    val_features[temporal_cols],
    "Temporal LR"
)

display(pd.DataFrame(results).round(4))
# %%
temporal_geo_cols = temporal_cols + geo_cols

temporal_geo_model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),

    ("scaler", StandardScaler()),

    ("classifier", LogisticRegression(
        max_iter=1000,
        random_state=42
    ))
])

temporal_geo_model.fit(
    train_features[temporal_geo_cols],
    y_train
)

evaluate_train_val(
    temporal_geo_model,
    train_features[temporal_geo_cols],
    val_features[temporal_geo_cols],
    "Temporal + Geo LR"
)

display(pd.DataFrame(results).round(4))
# %%
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(
        strategy="constant",
        fill_value="Unknown"
    )),

    ("encoder", OneHotEncoder(
        handle_unknown="ignore"
    ))
])
# %%
preprocessor = ColumnTransformer([
    ("numeric", clone(numeric_pipeline), temporal_geo_cols),

    ("categorical", clone(categorical_pipeline),
     categorical_cols)
])
# %%
tabular_model = Pipeline([
    ("preprocessor", preprocessor),

    ("classifier", LogisticRegression(
        max_iter=1000,
        random_state=42
    ))
])

tabular_model.fit(train_features, y_train)

evaluate_train_val(
    tabular_model,
    train_features,
    val_features,
    "Temporal + Geo + Categorical LR"
)

display(pd.DataFrame(results).round(4))
# %%
# %%
all_numeric_cols = (
    temporal_geo_cols + caption_numeric_cols
)

nlp_preprocessor = ColumnTransformer([
    (
        "numeric",
        clone(numeric_pipeline),
        all_numeric_cols
    ),

    (
        "categorical",
        clone(categorical_pipeline),
        categorical_cols
    ),

    (
        "text",
        TfidfVectorizer(
            max_features=10000,
            ngram_range=(1, 2),
            min_df=3,
            sublinear_tf=True,
            dtype=np.float32
        ),
        text_col
    )
])
# %%
# %%
nlp_model = Pipeline([
    ("preprocessor", nlp_preprocessor),

    ("classifier", LogisticRegression(
        max_iter=1000,
        random_state=42
    ))
])

nlp_model.fit(train_features, y_train)

evaluate_train_val(
    nlp_model,
    train_features,
    val_features,
    "Temporal + Geo + Categorical + NLP LR"
)

# %%
results_df = pd.DataFrame(results)

# Rank models by validation F1, not training F1.
val_ranking = results_df.loc[results_df["Dataset"].eq("Validation")].sort_values(
    "F1", ascending=False
)
model_order = val_ranking["Model"].tolist()
results_df["Model"] = pd.Categorical(
    results_df["Model"], categories=model_order, ordered=True
)
results_df["Dataset"] = pd.Categorical(
    results_df["Dataset"], categories=["Train", "Validation"], ordered=True
)
results_df = results_df.sort_values(["Model", "Dataset"]).reset_index(drop=True)
display(results_df.round(4))

# %% Side-by-side metrics
metrics = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "Average Precision"]
comparison_df = results_df.pivot(index="Model", columns="Dataset", values=metrics)
display(comparison_df.round(4))

# %% Generalization gap (Train minus Validation)
train_results = results_df.loc[results_df["Dataset"].eq("Train")].set_index("Model")[metrics]
val_results = results_df.loc[results_df["Dataset"].eq("Validation")].set_index("Model")[metrics]
gap_df = (train_results - val_results).reindex(model_order)
display(gap_df.round(4))

# %% Train vs Validation: all six metrics
for metric in metrics:
    plt.figure(figsize=(12, 5))
    sns.barplot(data=results_df, x="Model", y=metric, hue="Dataset",
                order=model_order, hue_order=["Train", "Validation"])
    plt.xticks(rotation=25, ha="right")
    plt.ylim(0, 1.05)
    plt.title(f"Train vs Validation — {metric}")
    plt.tight_layout()
    plt.show()
# %% Threshold Optimization

y_val_proba = nlp_model.predict_proba(
    val_features
)[:, 1]

thresholds = np.arange(0.05, 1.0, 0.05)

threshold_results = []

for threshold in thresholds:

    y_pred = (y_val_proba >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_val, y_pred, labels=[0, 1]
    ).ravel()

    threshold_results.append({
        "Threshold": threshold,
        "Accuracy": accuracy_score(y_val, y_pred),
        "Precision": precision_score(
            y_val, y_pred, zero_division=0
        ),
        "Recall": recall_score(
            y_val, y_pred, zero_division=0
        ),
        "F1": f1_score(
            y_val, y_pred, zero_division=0
        ),
        "True Positives": tp,
        "True Negatives": tn,
        "False Positives": fp,
        "False Negatives": fn
    })

threshold_df = pd.DataFrame(threshold_results)

display(
    threshold_df
    .sort_values("F1", ascending=False)
    .round(4)
)

# %%
# %% Threshold metrics visualization

plt.figure(figsize=(12, 6))

for metric in ["Precision", "Recall", "F1"]:
    plt.plot(
        threshold_df["Threshold"],
        threshold_df[metric],
        marker="o",
        label=metric
    )

plt.axvline(
    x=0.5,
    color="gray",
    linestyle="--",
    label="Default threshold"
)

plt.xlabel("Threshold")
plt.ylabel("Score")
plt.title("Noise Detection — Threshold Optimization")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
# %%
# %% Threshold error analysis

plt.figure(figsize=(12, 6))

plt.plot(
    threshold_df["Threshold"],
    threshold_df["False Positives"],
    marker="o",
    label="False Positives"
)

plt.plot(
    threshold_df["Threshold"],
    threshold_df["False Negatives"],
    marker="o",
    label="False Negatives"
)

plt.axvline(
    x=0.5,
    color="gray",
    linestyle="--",
    label="Default threshold"
)

plt.xlabel("Threshold")
plt.ylabel("Number of errors")
plt.title("False Positives vs False Negatives")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
# %%
# %% Best threshold by F1

best_result = threshold_df.loc[
    threshold_df["F1"].idxmax()
]

best_threshold = float(best_result["Threshold"])

print(f"Best threshold: {best_threshold:.2f}")

display(best_result.round(4))
# %%
# %% Default vs optimized threshold

default_result = threshold_df.loc[
    np.isclose(threshold_df["Threshold"], 0.5)
].iloc[0]

comparison_df = pd.DataFrame({
    "Default threshold": default_result,
    "Optimized threshold": best_result
})

comparison_df["Difference"] = (
    comparison_df["Optimized threshold"] -
    comparison_df["Default threshold"]
)

display(comparison_df.round(4))
# %%
# %% Train vs Validation — optimized threshold

optimized_results = []

for name, X, y in [
    ("Train", train_features, y_train),
    ("Validation", val_features, y_val)
]:

    y_proba = nlp_model.predict_proba(X)[:, 1]

    y_pred = (
        y_proba >= best_threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y, y_pred, labels=[0, 1]
    ).ravel()

    optimized_results.append({
        "Dataset": name,
        "Threshold": best_threshold,
        "Accuracy": accuracy_score(y, y_pred),
        "Precision": precision_score(
            y, y_pred, zero_division=0
        ),
        "Recall": recall_score(
            y, y_pred, zero_division=0
        ),
        "F1": f1_score(
            y, y_pred, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(y, y_proba),
        "Average Precision": average_precision_score(
            y, y_proba
        ),
        "False Positives": fp,
        "False Negatives": fn
    })

optimized_df = pd.DataFrame(optimized_results)

display(optimized_df.round(4))
# %%
# %% Per-album evaluation

val_analysis = val_features.copy()

val_analysis["y_true"] = y_val.to_numpy()

val_analysis["noise_probability"] = (
    nlp_model.predict_proba(val_features)[:, 1]
)

val_analysis["y_pred"] = (
    val_analysis["noise_probability"] >= best_threshold
).astype(int)

album_results = []

for album_id, group in val_analysis.groupby("album_id"):

    y_true = group["y_true"]
    y_pred = group["y_pred"]

    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    album_results.append({
        "Album": album_id,
        "Photos": len(group),
        "Noise Photos": y_true.sum(),
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "Recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "F1": f1_score(
            y_true, y_pred, zero_division=0
        ),
        "False Positives": fp,
        "False Negatives": fn,
        "Lost Key Photos": (
            (y_true == 0) &
            (y_pred == 1) &
            group["key_photo"].eq("Y")
        ).sum()
    })

album_results_df = pd.DataFrame(album_results)

display(
    album_results_df
    .sort_values("F1", ascending=True)
    .round(4)
)
# %%
# %% Per-album metric summary

metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1"
]

display(
    album_results_df[metrics]
    .agg(["mean", "std", "min", "max"])
    .round(4)
)
# %%
# %% Error Analysis

false_positives = val_analysis.loc[
    (val_analysis["y_true"] == 0) &
    (val_analysis["y_pred"] == 1)
].copy()

false_negatives = val_analysis.loc[
    (val_analysis["y_true"] == 1) &
    (val_analysis["y_pred"] == 0)
].copy()

print("False Positives:", len(false_positives))
print("False Negatives:", len(false_negatives))
# %%
# %% False Positives by story type

fp_by_story = (
    false_positives["story_type"]
    .value_counts()
    .to_frame("False Positives")
)

story_counts = val_features[
    "story_type"
].value_counts()

fp_by_story["Total Photos"] = story_counts

fp_by_story["Error Rate %"] = (
    fp_by_story["False Positives"] /
    fp_by_story["Total Photos"] * 100
)

display(
    fp_by_story
    .sort_values("Error Rate %", ascending=False)
    .round(4)
)
# %%
# %% Error distribution by Labels

print("False Positive Labels:")

display(
    false_positives["Labels"]
    .value_counts()
    .head(15)
)

print("False Negative Labels:")

display(
    false_negatives["Labels"]
    .value_counts()
    .head(15)
)
# %%
# %% Feature comparison for classification errors

val_analysis["Prediction Type"] = np.select(
    [
        (val_analysis["y_true"] == 0) &
        (val_analysis["y_pred"] == 0),

        (val_analysis["y_true"] == 0) &
        (val_analysis["y_pred"] == 1),

        (val_analysis["y_true"] == 1) &
        (val_analysis["y_pred"] == 0),

        (val_analysis["y_true"] == 1) &
        (val_analysis["y_pred"] == 1)
    ],
    ["TN", "FP", "FN", "TP"],
    default="Unknown"
)

analysis_cols = [
    "gap_from_prev_seconds",
    "gap_to_next_seconds",
    "geo_distance_prev_m",
    "geo_distance_next_m",
    "title_word_count",
    "gist_word_count",
    "noise_probability"
]

display(
    val_analysis
    .groupby("Prediction Type")[analysis_cols]
    .median()
    .round(2)
    .T
)

# %% Inspect misclassified captions

error_cols = [
    "album_id",
    "event_id",
    "story_type",
    "key_photo",
    "Labels",
    "POI_cat",
    "AOI_cat",
    "caption_title",
    "caption_gist",
    "gap_from_prev_seconds",
    "gap_to_next_seconds",
    "geo_distance_prev_m",
    "geo_distance_next_m",
    "noise_probability"
]

with pd.option_context(
    "display.max_colwidth", None,
    "display.max_columns", None,
    "display.max_rows", None
):

    print("Most confident False Positives:")

    display(
        false_positives[error_cols]
        .sort_values(
            "noise_probability",
            ascending=False
        )
        .head(15)
        .round(4)
    )

    print("Most confident False Negatives:")

    display(
        false_negatives[error_cols]
        .sort_values(
            "noise_probability",
            ascending=True
        )
        .head(15)
        .round(4)
    )
# %%
# %% Export misclassified photos

from pathlib import Path

Path("analysis_results").mkdir(exist_ok=True)

false_positives[error_cols].to_csv(
    "analysis_results/false_positives.csv",
    index=False
)

false_negatives[error_cols].to_csv(
    "analysis_results/false_negatives.csv",
    index=False
)
# %%
# %% Logistic Regression Feature Importance

feature_names = (
    nlp_model.named_steps["preprocessor"]
    .get_feature_names_out()
)

coefficients = (
    nlp_model.named_steps["classifier"]
    .coef_[0]
)

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Coefficient": coefficients
})

importance_df["Abs Importance"] = (
    importance_df["Coefficient"].abs()
)

print("Top 25 features associated with Noise:")

display(
    importance_df.nlargest(25, "Coefficient")
    .round(4)
)

print("Top 25 features associated with Story:")

display(
    importance_df.nsmallest(25, "Coefficient")
    .round(4)
)
# %%
# %% Visualize top positive and negative coefficients

top_noise = importance_df.nlargest(
    15, "Coefficient"
)

top_story = importance_df.nsmallest(
    15, "Coefficient"
)

top_features = pd.concat([
    top_story,
    top_noise
]).sort_values("Coefficient")

plt.figure(figsize=(12, 10))

colors = np.where(
    top_features["Coefficient"] > 0,
    "indianred",
    "steelblue"
)

plt.barh(
    top_features["Feature"],
    top_features["Coefficient"],
    color=colors
)

plt.axvline(0, color="black", linewidth=1)

plt.xlabel("Logistic Regression Coefficient")
plt.title("Top Features: Story vs Noise")
plt.tight_layout()
plt.show()
# %%
# %% Standardized feature importance

preprocessor = nlp_model.named_steps["preprocessor"]

X_transformed = preprocessor.transform(
    train_features
)

# Calculate variance without converting
# the sparse matrix into a dense matrix

from scipy.sparse import issparse

if issparse(X_transformed):

    mean = np.asarray(
        X_transformed.mean(axis=0)
    ).ravel()

    mean_squared = np.asarray(
        X_transformed.power(2).mean(axis=0)
    ).ravel()

    feature_std = np.sqrt(
        np.maximum(mean_squared - mean**2, 0)
    )

else:

    feature_std = np.std(
        X_transformed, axis=0
    )

importance_df["Feature STD"] = feature_std

importance_df["Standardized Coefficient"] = (
    importance_df["Coefficient"] *
    importance_df["Feature STD"]
)

importance_df["Standardized Importance"] = (
    importance_df["Standardized Coefficient"].abs()
)

display(
    importance_df
    .nlargest(30, "Standardized Importance")
    .round(4)
)
# %%
# %% Standardized feature importance visualization

top_standardized = (
    importance_df
    .nlargest(30, "Standardized Importance")
    .sort_values("Standardized Coefficient")
)

plt.figure(figsize=(12, 10))

plt.barh(
    top_standardized["Feature"],
    top_standardized["Standardized Coefficient"],
    color=np.where(
        top_standardized["Standardized Coefficient"] > 0,
        "indianred",
        "steelblue"
    )
)

plt.axvline(0, color="black", linewidth=1)

plt.xlabel("Standardized Coefficient")
plt.title("Standardized Feature Importance")
plt.tight_layout()
plt.show()
# %%
# %% Group Permutation Importance

feature_groups = {
    "Temporal": temporal_cols,
    "Geographical": geo_cols,
    "Categorical": categorical_cols,
    "Caption numeric": caption_numeric_cols,
    "NLP": [text_col]
}

rng = np.random.default_rng(42)

baseline_proba = nlp_model.predict_proba(
    val_features
)[:, 1]

baseline_pred = (
    baseline_proba >= best_threshold
).astype(int)

baseline_f1 = f1_score(
    y_val, baseline_pred
)

group_results = []

for group_name, columns in feature_groups.items():

    scores = []

    for repeat in range(5):

        X_permuted = val_features.copy()

        shuffled_idx = rng.permutation(
            len(X_permuted)
        )

        for col in columns:
            X_permuted[col] = (
                val_features[col]
                .iloc[shuffled_idx]
                .array
            )

        y_proba = nlp_model.predict_proba(
            X_permuted
        )[:, 1]

        y_pred = (
            y_proba >= best_threshold
        ).astype(int)

        scores.append(
            f1_score(y_val, y_pred)
        )

    group_results.append({
        "Feature Group": group_name,
        "Baseline F1": baseline_f1,
        "Permuted F1": np.mean(scores),
        "F1 Drop": baseline_f1 - np.mean(scores),
        "STD": np.std(scores)
    })

group_importance_df = (
    pd.DataFrame(group_results)
    .sort_values("F1 Drop", ascending=False)
)

display(group_importance_df.round(4))
# %%
# %% Save Noise Detection Model

from pathlib import Path
import joblib

model_dir = Path("pipeline_data")
model_dir.mkdir(exist_ok=True)

noise_artifact = {
    "model": nlp_model,
    "threshold": float(best_threshold),
    "model_name": "Logistic Regression + TF-IDF",
    "validation_f1": float(baseline_f1)
}

model_path = model_dir / "noise_model.joblib"

joblib.dump(
    noise_artifact,
    model_path,
    compress=3
)

model_size_mb = (
    model_path.stat().st_size / 1024**2
)

print(f"Model saved: {model_path}")
print(f"Model size: {model_size_mb:.4f} MB")
# %%
