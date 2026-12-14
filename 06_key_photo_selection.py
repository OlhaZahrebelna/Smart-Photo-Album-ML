# %%
try:
    from IPython.display import display
except ImportError:
    display = print
# %% Imports and configuration
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, f1_score, average_precision_score

DATA = Path('processed_data')
MODELS = Path('pipeline_data')
with (MODELS / 'pipeline_config.json').open(encoding='utf-8') as f:
    config = json.load(f)
noise_model = joblib.load(MODELS / 'noise_model.joblib')['model']

# %% Load data and inspect target (Test is not loaded)
train_features = pd.read_pickle(DATA / 'train_features.pkl').reset_index(drop=True)
val_features = pd.read_pickle(DATA / 'val_features.pkl').reset_index(drop=True)
assert set(train_features.album_id).isdisjoint(val_features.album_id)
for name, df in [('Train', train_features), ('Validation', val_features)]:
    assert df[['album_id', 'event_id']].duplicated().sum() == 0
    assert df.key_photo.isin(['Y', '-']).all(), 'Unexpected key_photo label'
    print(name, 'photos:', len(df), 'key photos:', df.key_photo.eq('Y').sum(),
          'key photos in true Noise:', (df.key_photo.eq('Y') & df.story_id.eq('Noise')).sum())
    counts = df.loc[df.story_id.ne('Noise')].groupby(['album_id','story_id']).key_photo.agg(lambda x: x.eq('Y').sum())
    print('Key photos per true story:', counts.describe().round(2).to_dict())

# %% Reproduce fixed segmentation without importing training scripts
# No target columns are read in this function.
def segment(features):
    df = features.copy().reset_index(drop=True)
    df['noise_probability'] = noise_model.predict_proba(df)[:, list(noise_model.classes_).index(1)]
    df['predicted_story_id'] = 'Noise'
    s = df.loc[df.noise_probability.lt(config['noise_threshold'])].sort_values(['album_id','timestamp_utc'], kind='stable').copy()
    g = s.groupby('album_id', sort=False)
    boundary = g.cumcount().eq(0) | g.timestamp_utc.diff().dt.total_seconds().gt(config['story_threshold_minutes'] * 60)
    s['segment'] = boundary.groupby(s.album_id, sort=False).cumsum().astype(str)
    sizes = s.groupby(['album_id','segment']).segment.transform('size')
    keep = s.loc[sizes.ge(config['min_story_size'])]
    df.loc[keep.index,'predicted_story_id'] = keep.segment
    return df

# %% Story-context features (same transformation for oracle and predicted groups)
# True story IDs are used only to form oracle training groups, never as features.
def build_key_features(df, group_col):
    s = df.loc[df[group_col].ne('Noise')].copy()
    s = s.sort_values(['album_id','timestamp_utc'], kind='stable')
    g = s.groupby(['album_id',group_col], sort=False)
    size = g.event_id.transform('size')
    s['key_story_size_log'] = np.log1p(size)
    duration = (g.timestamp_utc.transform('max') - g.timestamp_utc.transform('min')).dt.total_seconds()
    s['key_story_duration_log'] = np.log1p(duration.clip(lower=0))
    s['key_relative_position'] = g.cumcount() / (size - 1).clip(lower=1)
    prev = g.timestamp_utc.diff().dt.total_seconds()
    nxt = -g.timestamp_utc.diff(-1).dt.total_seconds()
    s['key_gap_prev_log'] = np.log1p(prev.clip(lower=0))
    s['key_gap_next_log'] = np.log1p(nxt.clip(lower=0))
    s['key_first_photo'] = prev.isna().astype(int)
    s['key_last_photo'] = nxt.isna().astype(int)
    for col in ['Labels','POI_cat','AOI_cat']:
        # Fraction of story photos sharing this photo's category, missing included.
        counts = s.groupby(['album_id',group_col,col], dropna=False).event_id.transform('size')
        s[f'key_frequency_{col}'] = counts / size
    return s

train_segmented = segment(train_features)
val_segmented = segment(val_features)
train_key = build_key_features(train_features, 'story_id')
val_oracle = build_key_features(val_features, 'story_id')
train_real = build_key_features(train_segmented, 'predicted_story_id')
val_real = build_key_features(val_segmented, 'predicted_story_id')

# %% Feature groups and model factories
numeric_cols = ['title_word_count','gist_word_count','main_entity_count','rest_entity_count',
                'log_gap_prev','log_gap_next','log_geo_distance_prev','log_geo_distance_next']
category_cols = ['Labels','POI_cat','AOI_cat','scene_setting']
context_cols = ['key_story_size_log','key_story_duration_log','key_relative_position',
                'key_gap_prev_log','key_gap_next_log','key_first_photo','key_last_photo',
                'key_frequency_Labels','key_frequency_POI_cat','key_frequency_AOI_cat']
text_col = 'caption_text'
feature_cols = numeric_cols + category_cols + context_cols + [text_col]

def model_input(df):
    x = df[feature_cols].copy()
    for c in numeric_cols + context_cols:
        x[c] = pd.to_numeric(x[c], errors='coerce').astype(float).replace([np.inf,-np.inf], np.nan)
    for c in category_cols + [text_col]:
        x[c] = x[c].fillna('').astype(str)
    return x

def make_model(use_text, use_context, balanced=False):
    blocks = [('numeric', Pipeline([('impute', SimpleImputer(strategy='median')),('scale', StandardScaler())]),
               numeric_cols + (context_cols if use_context else [])),
              ('categorical', OneHotEncoder(handle_unknown='ignore'), category_cols)]
    if use_text:
        blocks.append(('text', TfidfVectorizer(max_features=10000, ngram_range=(1,2), min_df=3,
                                             sublinear_tf=True, dtype=np.float32), text_col))
    return Pipeline([('preprocessor', ColumnTransformer(blocks)),
                     ('classifier', LogisticRegression(C=0.1, max_iter=1000, random_state=42,
                                                        class_weight='balanced' if balanced else None))])

# %% Train initial models on true non-noise stories only
# No true story type, story ID, key count, or in-sample noise probability is an input.
experiments = {
    'Metadata': (False, False, False),
    'Metadata + NLP': (True, False, False),
    'Metadata + NLP + Context': (True, True, False),
    'Metadata + NLP + Context balanced': (True, True, True),
}
key_models = {}
for name, args in experiments.items():
    model = make_model(*args)
    model.fit(model_input(train_key), train_key.key_photo.eq('Y').astype(int))
    key_models[name] = model
    print('Trained:', name)

# %% Evaluation helpers: all album rows, including Noise
# Removed photos always predict non-key. Probabilities cached once per model/scope.
def score_photos(model, full, retained):
    scores = pd.Series(0.0, index=full.index)
    if len(retained):
        scores.loc[retained.index] = model.predict_proba(model_input(retained))[:, list(model.classes_).index(1)]
    return scores

def evaluate(full, scores, threshold):
    y = full.key_photo.eq('Y').to_numpy()
    pred = scores.to_numpy() >= threshold
    album_f1 = [f1_score(y[idx],pred[idx],zero_division=0) for idx in full.groupby('album_id').indices.values()]
    return {'Precision': precision_score(y,pred,zero_division=0), 'Recall': recall_score(y,pred,zero_division=0),
            'Global F1': f1_score(y,pred,zero_division=0), 'Mean Album F1': np.mean(album_f1),
            'Min Album F1': np.min(album_f1), 'Average Precision': average_precision_score(y,scores),
            'Predicted Key Photos': int(pred.sum())}

# %% Compare default threshold and tune on realistic Validation only
scopes = {'Train realistic': (train_segmented,train_real),
          'Validation oracle': (val_features,val_oracle),
          'Validation realistic': (val_segmented,val_real)}
probability_cache = {}
rows = []
for scope, (full, retained) in scopes.items():
    rows.append({'Scope':scope,'Model':'Dummy (all non-key)',**evaluate(full,pd.Series(0.,index=full.index),0.5)})
    for name, model in key_models.items():
        scores = score_photos(model,full,retained)
        probability_cache[scope,name] = scores
        rows.append({'Scope':scope,'Model':name,**evaluate(full,scores,0.5)})
results_df = pd.DataFrame(rows)
print('\nDefault threshold 0.5:')
print(results_df.round(4).to_string(index=False))

threshold_rows = []
for name in key_models:
    scores = probability_cache['Validation realistic',name]
    for threshold in np.arange(0.05, 0.96, 0.05):
        threshold_rows.append({'Model':name,'Threshold':round(float(threshold),2),**evaluate(val_segmented,scores,threshold)})
threshold_df = pd.DataFrame(threshold_rows).sort_values('Mean Album F1',ascending=False).reset_index(drop=True)
best_by_model = threshold_df.drop_duplicates('Model').reset_index(drop=True)
print('\nBest realistic validation threshold per model:')
print(best_by_model.round(4).to_string(index=False))

# %% Compare best candidate on Train, Oracle Validation, Realistic Validation
best = threshold_df.iloc[0]
best_model_name = best['Model']
best_threshold = float(best['Threshold'])
best_model = key_models[best_model_name]
final_rows = []
for scope,(full,retained) in scopes.items():
    scores = probability_cache[scope,best_model_name]
    final_rows.append({'Scope':scope,'Model':best_model_name,'Threshold':best_threshold,**evaluate(full,scores,best_threshold)})
final_results_df = pd.DataFrame(final_rows)
print('\nSelected development candidate:')
print(final_results_df.round(4).to_string(index=False))
val_key_predictions = val_segmented.copy()
val_key_predictions['key_probability'] = probability_cache['Validation realistic',best_model_name]
val_key_predictions['predicted_key_photo'] = np.where(val_key_predictions.key_probability.ge(best_threshold),'Y','-')
assert val_key_predictions.loc[val_key_predictions.predicted_story_id.eq('Noise'),'predicted_key_photo'].eq('-').all()
# No final serialization until the development results are reviewed.

# %%
# %% Story-level Key Photo Ranking

def rank_key_photos(
    full, scores, mode, value,
    story_col="predicted_story_id"
):

    df = full.copy()
    df["key_score"] = scores

    candidates = df.loc[
        df[story_col].ne("Noise")
    ].copy()

    group_cols = ["album_id", story_col]

    candidates["story_size"] = (
        candidates.groupby(group_cols)
        ["event_id"].transform("size")
    )

    candidates["key_rank"] = (
        candidates.groupby(group_cols)
        ["key_score"]
        .rank(method="first", ascending=False)
    )

    if mode == "fixed":

        candidates["top_k"] = int(value)

    elif mode == "adaptive":

        candidates["top_k"] = (
            np.ceil(
                candidates["story_size"] * value
            )
            .clip(lower=1)
            .astype(int)
        )

    else:
        raise ValueError("Unknown ranking mode")

    selected = candidates.loc[
        candidates["key_rank"]
        <= candidates["top_k"]
    ]

    predictions = pd.Series(
        0.0, index=full.index
    )

    predictions.loc[selected.index] = 1.0

    return predictions


ranking_results = []

strategies = (
    [("threshold", 0.55)] +
    [("fixed", k) for k in range(1, 7)] +
    [("adaptive", r) for r in [
        0.05, 0.075, 0.10, 0.125,
        0.15, 0.175, 0.20
    ]]
)

model_name = "Metadata + NLP + Context balanced"

for mode, value in strategies:

    result = {
        "Strategy": mode,
        "Parameter": value
    }

    for scope in [
        "Train realistic",
        "Validation realistic"
    ]:

        full, retained = scopes[scope]

        scores = probability_cache[
            scope, model_name
        ]

        if mode == "threshold":

            metrics = evaluate(
                full, scores, value
            )

        else:
            story_col = (
                "story_id"
                if "oracle" in scope.lower()
                else "predicted_story_id"
                )
            selected = rank_key_photos(
                full, scores, mode, value,
                story_col=story_col
            )

            metrics = evaluate(
                full, selected, 0.5
            )

        prefix = (
            "Train"
            if scope.startswith("Train")
            else "Validation"
        )

        for metric in [
            "Precision",
            "Recall",
            "Global F1",
            "Mean Album F1",
            "Min Album F1",
            "Predicted Key Photos"
        ]:

            result[f"{prefix} {metric}"] = (
                metrics[metric]
            )

    ranking_results.append(result)


ranking_df = (
    pd.DataFrame(ranking_results)
    .sort_values(
        "Validation Mean Album F1",
        ascending=False
    )
    .reset_index(drop=True)
)

print(ranking_df.round(4).to_string(index=False))
# %%
for scope, (full, retained) in scopes.items():

    print(f"\n{scope}")

    print(
        "Story columns:",
        [
            col for col in retained.columns
            if "story" in col.lower()
        ]
    )
# %% Semantic Key Photo Features

from model2vec import StaticModel

encoder = StaticModel.from_pretrained(
    "pipeline_data/semantic_encoder"
)

semantic_cols = [
    "semantic_representativeness",
    "semantic_similarity_prev",
    "semantic_similarity_next",
    "semantic_novelty"
]

embedding_cols = [
    f"embedding_{i}" for i in range(256)
]


def add_semantic_features(df, story_col):

    out = df.sort_values(
        ["album_id", "timestamp_utc"],
        kind="stable"
    ).copy()

    embeddings = encoder.encode(
        out["caption_text"]
        .fillna("")
        .astype(str)
        .tolist()
    )

    # L2 normalization
    norms = np.linalg.norm(
        embeddings, axis=1, keepdims=True
    )

    embeddings = embeddings / np.maximum(
        norms, 1e-8
    )

    emb = pd.DataFrame(
        embeddings,
        index=out.index,
        columns=embedding_cols
    )

    groups = [
        out["album_id"],
        out[story_col]
    ]

    # Story centroid
    centroids = (
        emb.groupby(groups)
        .transform("mean")
        .to_numpy()
    )

    centroid_norms = np.linalg.norm(
        centroids, axis=1, keepdims=True
    )

    centroids = centroids / np.maximum(
        centroid_norms, 1e-8
    )

    out["semantic_representativeness"] = (
        embeddings * centroids
    ).sum(axis=1)

    # Similarity to neighbouring photos
    previous = emb.groupby(groups).shift(1)
    following = emb.groupby(groups).shift(-1)

    out["semantic_similarity_prev"] = (
        embeddings * previous.to_numpy()
    ).sum(axis=1)

    out["semantic_similarity_next"] = (
        embeddings * following.to_numpy()
    ).sum(axis=1)

    out["semantic_novelty"] = (
        1 - out[[
            "semantic_similarity_prev",
            "semantic_similarity_next"
        ]].mean(axis=1)
    )

    return pd.concat([out, emb], axis=1)


train_semantic = add_semantic_features(
    train_key, "story_id"
)

semantic_scopes = {}

for scope, (full, retained) in scopes.items():

    group_col = (
        "story_id"
        if scope == "Validation oracle"
        else "predicted_story_id"
    )

    semantic_scopes[scope] = (
        full,
        add_semantic_features(
            retained, group_col
        )
    )

print("Semantic features created")

display(
    train_semantic
    .groupby("key_photo")[semantic_cols]
    .mean()
    .round(4)
)
# %%
# %% Semantic Key Photo Models

from sklearn.base import clone

base_name = "Metadata + NLP + Context balanced"
base_model = key_models[base_name]

semantic_models = {}
semantic_results = []

experiments = {
    "Baseline": [],
    "Semantic Context": semantic_cols,
    "Semantic Context + Embeddings": (
        semantic_cols + embedding_cols
    )
}


def semantic_input(df, extra_cols):

    return pd.concat(
        [
            model_input(df),
            df[extra_cols].astype(float)
        ],
        axis=1
    )


for name, extra_cols in experiments.items():

    if name == "Baseline":
        model = base_model

    else:
        model = clone(base_model)

        transformers = [
            (
                block,
                clone(transformer),
                cols
            )
            for block, transformer, cols
            in base_model.named_steps[
                "preprocessor"
            ].transformers
        ]

        transformers.append((
            "semantic",
            Pipeline([
                (
                    "imputer",
                    SimpleImputer(strategy="median")
                ),
                ("scaler", StandardScaler())
            ]),
            extra_cols
        ))

        model.set_params(
            preprocessor=ColumnTransformer(
                transformers
            )
        )

        model.fit(
            semantic_input(
                train_semantic, extra_cols
            ),
            train_semantic["key_photo"]
            .eq("Y").astype(int)
        )

    semantic_models[name] = model

    for scope, (full, retained) in (
        semantic_scopes.items()
    ):

        scores = pd.Series(
            0.0, index=full.index
        )

        scores.loc[retained.index] = (
            model.predict_proba(
                semantic_input(
                    retained, extra_cols
                )
            )[:, list(model.classes_).index(1)]
        )

        ap = average_precision_score(
            full["key_photo"].eq("Y"),
            scores
        )

        for ratio in [0.10, 0.15, 0.175, 0.20]:

            selected = rank_key_photos(
                full, scores, "adaptive", ratio,
                story_col=("story_id" if "oracle" in scope.lower()
                           else "predicted_story_id")
            )

            metrics = evaluate(
                full, selected, 0.5
            )

            # AP must use original continuous scores
            metrics["Average Precision"] = ap

            semantic_results.append({
                "Scope": scope,
                "Model": name,
                "Ratio": ratio,
                **metrics
            })


key_semantic_df = pd.DataFrame(
    semantic_results
)

display(
    key_semantic_df.loc[
        key_semantic_df["Scope"].eq(
            "Validation realistic"
        )
    ]
    .sort_values(
        "Mean Album F1",
        ascending=False
    )
    .round(4)
)
# %%
# %% Nonlinear Key Photo Selection (LightGBM or sklearn fallback)

# LightGBM can fail on macOS if its native OpenMP library is unavailable.
try:
    from lightgbm import LGBMClassifier
    backend = "LightGBM"
except (ImportError, OSError) as exc:
    from sklearn.ensemble import HistGradientBoostingClassifier
    backend = "HistGradientBoosting"
    print(f"LightGBM unavailable; using sklearn fallback: {exc}")

from threadpoolctl import threadpool_limits
print("Nonlinear backend:", backend)

# Additional semantic transition feature

def add_transition(df):
    out = df.copy()

    out["semantic_transition"] = (
        out["semantic_similarity_prev"]
        - out["semantic_similarity_next"]
    )

    return out


train_semantic = add_transition(train_semantic)

semantic_scopes = {
    scope: (full, add_transition(retained))
    for scope, (full, retained)
    in semantic_scopes.items()
}

lgbm_context_cols = (
    numeric_cols
    + context_cols
    + semantic_cols
    + ["semantic_transition"]
)

lgbm_experiments = {
    f"{backend} Context": lgbm_context_cols,

    f"{backend} Embeddings": (
        lgbm_context_cols + embedding_cols
    )
}


def lgbm_input(df, cols):

    x = df[cols + category_cols].copy()

    for col in cols:
        x[col] = (
            pd.to_numeric(x[col], errors="coerce")
            .astype(float)
            .replace([np.inf, -np.inf], np.nan)
        )

    for col in category_cols:
        x[col] = x[col].fillna("").astype(str)

    return x


lgbm_models = {}
lgbm_probability_cache = {}
lgbm_results = []

for name, cols in lgbm_experiments.items():

    preprocessor = ColumnTransformer([
        ("numeric", "passthrough", cols),
        ("categorical", OneHotEncoder(
            handle_unknown="ignore", sparse_output=False,
            dtype=np.float32
        ), category_cols)
    ], sparse_threshold=0.0)

    if backend == "LightGBM":
        classifier = LGBMClassifier(
            n_estimators=300, learning_rate=0.03,
            num_leaves=15, max_depth=5, min_child_samples=50,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_alpha=1.0, reg_lambda=5.0, class_weight="balanced",
            random_state=42, n_jobs=1, verbosity=-1
        )
    else:
        classifier = HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.03,
            max_leaf_nodes=15, max_depth=5, min_samples_leaf=50,
            l2_regularization=5.0, class_weight="balanced",
            early_stopping=False, random_state=42
        )

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    with threadpool_limits(limits=1):
        model.fit(
            lgbm_input(train_semantic, cols),
            train_semantic["key_photo"].eq("Y").astype(int)
        )

    lgbm_models[name] = model

    print("Trained:", name)

    for scope, (full, retained) in semantic_scopes.items():

        story_col = (
            "story_id"
            if "oracle" in scope.lower()
            else "predicted_story_id"
        )

        scores = pd.Series(0.0, index=full.index)

        if len(retained):
            with threadpool_limits(limits=1):
                scores.loc[retained.index] = model.predict_proba(
                    lgbm_input(retained, cols)
                )[:, list(model.classes_).index(1)]

        lgbm_probability_cache[scope, name] = scores

        ap = average_precision_score(
            full["key_photo"].eq("Y"),
            scores
        )

        for ratio in [0.075, 0.10, 0.15, 0.175, 0.20]:

            selected = rank_key_photos(
                full,
                scores,
                "adaptive",
                ratio,
                story_col=story_col
            )

            metrics = evaluate(full, selected, 0.5)

            metrics["Average Precision"] = ap

            lgbm_results.append({
                "Scope": scope,
                "Model": name,
                "Ratio": ratio,
                **metrics
            })


key_lgbm_df = pd.DataFrame(lgbm_results)
# Backend-neutral alias for later comparisons.
key_nonlinear_df = key_lgbm_df

display(
    key_lgbm_df.loc[
        key_lgbm_df["Scope"].eq("Validation realistic")
    ]
    .sort_values("Mean Album F1", ascending=False)
    .round(4)
)
# %%
# %% Key Photo Ensemble — Rank Averaging

from itertools import product

ensemble_cache = {}

for scope, (full, retained) in semantic_scopes.items():

    story_col = (
        "story_id"
        if "oracle" in scope.lower()
        else "predicted_story_id"
    )

    scores = pd.DataFrame(index=retained.index)

    # Logistic Regression + Semantic Context
    scores["lr_context"] = (
        semantic_models["Semantic Context"]
        .predict_proba(
            semantic_input(retained, semantic_cols)
        )[:, 1]
    )

    # Logistic Regression + Embeddings
    scores["lr_embeddings"] = (
        semantic_models["Semantic Context + Embeddings"]
        .predict_proba(
            semantic_input(
                retained,
                semantic_cols + embedding_cols
            )
        )[:, 1]
    )

    # Nonlinear model + Embeddings
    nonlinear_name = next(
        name for name in lgbm_models
        if name.endswith("Embeddings")
    )

    scores["boosting"] = (
        lgbm_probability_cache[
            scope, nonlinear_name
        ].reindex(retained.index)
    )

    assert not scores.isna().any().any()

    # Convert scores to percentile ranks
    # within each story

    ranks = scores.groupby([
        retained["album_id"],
        retained[story_col]
    ]).rank(pct=True, method="average")

    ensemble_cache[scope] = (
        full, ranks, story_col
    )


ensemble_results = []

for a, b, c in product(range(5), repeat=3):

    if a + b + c != 4:
        continue

    weights = np.array([a, b, c]) / 4

    for scope in [
        "Train realistic",
        "Validation realistic"
    ]:

        full, ranks, story_col = (
            ensemble_cache[scope]
        )

        combined = ranks.to_numpy() @ weights

        scores = pd.Series(0.0, index=full.index)
        scores.loc[ranks.index] = combined

        for ratio in [0.075, 0.10, 0.125,
                      0.15, 0.175, 0.20]:

            selected = rank_key_photos(
                full,
                scores,
                "adaptive",
                ratio,
                story_col=story_col
            )

            metrics = evaluate(full, selected, 0.5)

            # AP is not comparable for within-story ranks
            metrics.pop("Average Precision", None)

            ensemble_results.append({
                "Scope": scope,
                "LR Context": weights[0],
                "LR Embeddings": weights[1],
                "Boosting": weights[2],
                "Ratio": ratio,
                **metrics
            })


key_ensemble_df = pd.DataFrame(
    ensemble_results
)

display(
    key_ensemble_df.loc[
        key_ensemble_df["Scope"].eq(
            "Validation realistic"
        )
    ]
    .sort_values("Mean Album F1", ascending=False)
    .head(15)
    .round(4)
)
# %%
# %% Learning to Rank — Key Photo Selection

if backend == "LightGBM":
    from lightgbm import LGBMRanker

    ranker_cols = (
        numeric_cols
        + context_cols
        + semantic_cols
        + ["semantic_transition"]
        + embedding_cols
    )

    # Sort training rows by story
    # Each story must form a contiguous group

    rank_train = train_semantic.sort_values(
        ["album_id", "story_id", "timestamp_utc"],
        kind="stable"
    ).copy()

    train_groups = (
        rank_train
        .groupby(
            ["album_id", "story_id"],
            sort=False
        )
        .size()
        .to_numpy()
    )

    X_rank_train = lgbm_input(
        rank_train, ranker_cols
    )

    y_rank_train = (
        rank_train["key_photo"]
        .eq("Y")
        .astype(int)
    )

    assert train_groups.sum() == len(X_rank_train)

    # Preprocessing

    rank_preprocessor = ColumnTransformer([
        ("numeric", "passthrough", ranker_cols),
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            category_cols
        )
    ])

    X_rank_transformed = (
        rank_preprocessor.fit_transform(X_rank_train)
    )

    # Train LambdaRank

    ranker = LGBMRanker(
        objective="lambdarank",
        metric="ndcg",
        n_estimators=300,
        learning_rate=0.03,
        num_leaves=15,
        max_depth=5,
        min_child_samples=50,
        reg_alpha=1.0,
        reg_lambda=5.0,
        random_state=42,
        n_jobs=1,
        verbosity=-1
    )

    ranker.fit(
        X_rank_transformed,
        y_rank_train,
        group=train_groups
    )

    print("Training groups:", len(train_groups))
    print("Ranker trained")

    # Evaluation

    ranker_results = []
    ranker_probability_cache = {}

    for scope, (full, retained) in semantic_scopes.items():

        story_col = (
            "story_id"
            if "oracle" in scope.lower()
            else "predicted_story_id"
        )

        X = rank_preprocessor.transform(
            lgbm_input(retained, ranker_cols)
        )

        scores = pd.Series(0.0, index=full.index)

        scores.loc[retained.index] = ranker.predict(X)

        ranker_probability_cache[scope] = scores

        for ratio in [
            0.075, 0.10, 0.125,
            0.15, 0.175, 0.20
        ]:

            selected = rank_key_photos(
                full,
                scores,
                "adaptive",
                ratio,
                story_col=story_col
            )

            metrics = evaluate(full, selected, 0.5)

            metrics.pop("Average Precision", None)

            ranker_results.append({
                "Scope": scope,
                "Model": "LambdaRank",
                "Ratio": ratio,
                **metrics
            })

    key_ranker_df = pd.DataFrame(ranker_results)

    display(
        key_ranker_df.loc[
            key_ranker_df["Scope"].eq(
                "Validation realistic"
            )
        ]
        .sort_values("Mean Album F1", ascending=False)
        .round(4)
    )
else:
    print("LambdaRank skipped: LightGBM unavailable")
    key_ranker_df = pd.DataFrame()


# %% Story Type Context — load saved classifiers and create OOF features
from sklearn.model_selection import GroupKFold
from sklearn.base import clone

story_photo_template = joblib.load(MODELS / "photo_classifier.joblib")
story_group_template = joblib.load(MODELS / "story_classifier.joblib")
story_sem_template = joblib.load(MODELS / "semantic_classifier.joblib")
story_classes = list(config["classes"])
story_photo_cols = list(config["photo_features"])
story_group_cols = list(config["story_features"])
story_weights = config["ensemble_weights"]
story_meta_numeric = ["title_word_count", "gist_word_count", "main_entity_count", "rest_entity_count"]
story_prob_cols = [f"key_story_prob_{i}" for i in range(len(story_classes))]
story_extra_numeric = story_prob_cols + ["key_story_confidence", "key_story_entropy", "key_photo_story_agreement"]

# Reproduce exactly the story aggregation from 05_story_classification.py.
def aggregate_type_stories(df, group_col):
    rows = []
    for (album, story), g in df.groupby(["album_id", group_col], sort=False):
        g = g.sort_values("timestamp_utc", kind="stable")
        row = {"album_id": album, group_col: story, "photo_count": len(g),
               "duration_log": np.log1p(max(0, (g.timestamp_utc.max()-g.timestamp_utc.min()).total_seconds()))}
        for col in story_meta_numeric:
            row[col] = g[col].mean()
        parts = g["caption_text"].fillna("").astype(str).tolist()
        for col in category_cols:
            parts.extend(col.lower()+"_"+str(v).lower().replace(" ", "_") for v in g[col].dropna())
        row["story_text"] = " ".join(parts)
        rows.append(row)
    return pd.DataFrame(rows)


def raw_story_embeddings(df, group_col):
    # Story classifier was fitted on raw encoder outputs, not the normalized
    # embeddings used by Key Photo Selection.
    vectors = encoder.encode(df.caption_text.fillna("").astype(str).tolist())
    frame = pd.DataFrame(vectors, index=df.index)
    return frame.groupby([df.album_id, df[group_col]], sort=False).mean()


def fit_fold_story_models(df):
    true = df.loc[df.story_id.ne("Noise")].copy()
    photo = clone(story_photo_template).fit(true[story_photo_cols], true.story_type)
    agg = aggregate_type_stories(true, "story_id")
    target = true.groupby(["album_id", "story_id"]).story_type.first()
    idx = pd.MultiIndex.from_frame(agg[["album_id", "story_id"]])
    group = clone(story_group_template).fit(agg[story_group_cols], target.reindex(idx).to_numpy())
    vectors = raw_story_embeddings(true, "story_id")
    sem = clone(story_sem_template).fit(vectors, target.reindex(vectors.index).to_numpy())
    return photo, group, sem


def aligned_type_probs(model, x, index):
    return pd.DataFrame(model.predict_proba(x), columns=model.classes_, index=index).reindex(columns=story_classes, fill_value=0.0)


def add_story_type_context(df, models, group_col="predicted_story_id"):
    out = df.copy()
    photo, group, sem = models
    idx = pd.MultiIndex.from_frame(out[["album_id", group_col]])
    p_photo = aligned_type_probs(photo, out[story_photo_cols], out.index)
    p_grouped = p_photo.groupby([out.album_id, out[group_col]], sort=False).mean()
    agg = aggregate_type_stories(out, group_col)
    agg_idx = pd.MultiIndex.from_frame(agg[["album_id", group_col]])
    p_story = aligned_type_probs(group, agg[story_group_cols], agg_idx).reindex(p_grouped.index)
    vectors = raw_story_embeddings(out, group_col)
    p_sem = aligned_type_probs(sem, vectors, vectors.index).reindex(p_grouped.index)
    probs = (story_weights["photo"]*p_grouped + story_weights["story"]*p_story + story_weights["semantic"]*p_sem)
    assert not probs.isna().any().any()
    p = probs.reindex(idx).to_numpy()
    assert np.allclose(p.sum(axis=1), 1.0)
    out[story_prob_cols] = p
    out["key_predicted_story_type"] = np.asarray(story_classes)[p.argmax(axis=1)]
    out["key_story_confidence"] = p.max(axis=1)
    out["key_story_entropy"] = -(p*np.log(np.maximum(p, 1e-12))).sum(axis=1)
    out["key_photo_story_agreement"] = (p*p_photo.to_numpy()).sum(axis=1)
    # Prefix caption tokens with predicted story type for a separate TF-IDF block.
    out["key_story_caption"] = [" ".join(f"{str(t).lower().replace(' ', '_')}_{w}" for w in str(c).split())
                                for t,c in zip(out.key_predicted_story_type, out.caption_text.fillna(""))]
    return out

# OOF story classification: no held-out album is used to fit the three classifiers.
# Segmentation is the existing fixed pipeline; its noise model was trained on Train.
train_real_sem = semantic_scopes["Train realistic"][1]
val_real_sem = semantic_scopes["Validation realistic"][1]
fold_parts = []
for fold, (fit_idx, hold_idx) in enumerate(GroupKFold(n_splits=5).split(train_features, groups=train_features.album_id), 1):
    fit_data = train_features.iloc[fit_idx]
    hold_albums = set(train_features.iloc[hold_idx].album_id)
    assert set(fit_data.album_id).isdisjoint(hold_albums)
    hold = train_real_sem.loc[train_real_sem.album_id.isin(hold_albums)]
    with threadpool_limits(limits=1):
        fold_models = fit_fold_story_models(fit_data)
        if len(hold):
            fold_parts.append(add_story_type_context(hold, fold_models))
    print(f"Story OOF fold {fold}/5: {len(hold)} retained photos")
    del fold_models

train_type_context = pd.concat(fold_parts).reindex(train_real_sem.index)
assert train_type_context.index.is_unique
assert train_type_context[story_extra_numeric].notna().all().all()
with threadpool_limits(limits=1):
    val_type_context = add_story_type_context(val_real_sem, (story_photo_template, story_group_template, story_sem_template))
print("OOF and validation story context ready")
print("OOF retained story type accuracy:", train_type_context.key_predicted_story_type.eq(train_type_context.story_type).mean())
print("Validation retained story type accuracy:", val_type_context.key_predicted_story_type.eq(val_type_context.story_type).mean())

# %% Story Type Context — matched ablation and ensemble comparison
story_context_models = {}
story_context_scores = {}
story_context_results = []

# A matched control uses the same predicted training segments, including retained
# false noise positives, so the feature ablation is not confounded by training data.
def type_key_input(df, variant):
    x = semantic_input(df, semantic_cols)
    if variant != "Matched LR control":
        x = pd.concat([x, df[story_extra_numeric + ["key_predicted_story_type"]]], axis=1)
    if variant == "LR Story Type + Text Interaction":
        x["key_story_caption"] = df["key_story_caption"]
    return x

for variant in ["Matched LR control", "LR Story Type", "LR Story Type + Text Interaction"]:
    model = clone(semantic_models["Semantic Context"])
    blocks = [(name, clone(transformer), cols) for name, transformer, cols in model.named_steps["preprocessor"].transformers]
    if variant != "Matched LR control":
        blocks += [("type_numeric", StandardScaler(), story_extra_numeric),
                   ("type_category", OneHotEncoder(handle_unknown="ignore"), ["key_predicted_story_type"])]
    if variant == "LR Story Type + Text Interaction":
        blocks.append(("type_text", TfidfVectorizer(max_features=10000, min_df=3, ngram_range=(1, 1), sublinear_tf=True, dtype=np.float32), "key_story_caption"))
    model.set_params(preprocessor=ColumnTransformer(blocks))
    with threadpool_limits(limits=1):
        model.fit(type_key_input(train_type_context, variant), train_type_context.key_photo.eq("Y").astype(int))
    story_context_models[variant] = model
    for scope, full, retained in [("Train realistic", train_segmented, train_type_context), ("Validation realistic", val_segmented, val_type_context)]:
        scores = pd.Series(0.0, index=full.index)
        with threadpool_limits(limits=1):
            scores.loc[retained.index] = model.predict_proba(type_key_input(retained, variant))[:, list(model.classes_).index(1)]
        story_context_scores[scope, variant] = scores
        ap = average_precision_score(full.key_photo.eq("Y"), scores)
        for ratio in [0.10, 0.125, 0.15, 0.175, 0.20]:
            selected = rank_key_photos(full, scores, "adaptive", ratio)
            result = evaluate(full, selected, 0.5)
            result["Average Precision"] = ap
            story_context_results.append({"Scope": scope, "Model": variant, "Ratio": ratio, **result})
    print("Trained:", variant)

key_story_context_df = pd.DataFrame(story_context_results)
display(key_story_context_df.loc[key_story_context_df.Scope.eq("Validation realistic")].sort_values("Mean Album F1", ascending=False).round(4))

# Compare with frozen best existing rank ensemble, plus two predefined blends.
blend_rows = []
for scope in ["Train realistic", "Validation realistic"]:
    full, ranks, story_col = ensemble_cache[scope]
    old = ranks[["lr_context", "lr_embeddings", "boosting"]].to_numpy() @ np.array([0.25, 0.50, 0.25])
    retained = semantic_scopes[scope][1].reindex(ranks.index)
    groups = [retained.album_id, retained[story_col]]
    for variant in ["LR Story Type", "LR Story Type + Text Interaction"]:
        new = story_context_scores[scope, variant].reindex(ranks.index).groupby(groups).rank(pct=True, method="average").to_numpy()
        for weight in [0.0, 0.25, 0.50]:
            scores = pd.Series(0.0, index=full.index)
            scores.loc[ranks.index] = (1-weight)*old + weight*new
            for ratio in [0.125, 0.15]:
                selected = rank_key_photos(full, scores, "adaptive", ratio, story_col=story_col)
                result = evaluate(full, selected, 0.5)
                result.pop("Average Precision", None)
                blend_rows.append({"Scope": scope, "Model": variant, "New weight": weight, "Ratio": ratio, **result})
key_story_blend_df = pd.DataFrame(blend_rows)
display(key_story_blend_df.loc[key_story_blend_df.Scope.eq("Validation realistic")].sort_values("Mean Album F1", ascending=False).round(4))
# Test remains untouched. Do not serialize a final model before reviewing results.

# %%
# %% Save final Key Photo Model

final_variant = "LR Story Type + Text Interaction"

key_artifact = {
    "model": story_context_models[final_variant],
    "variant": final_variant,
    "selection_mode": "adaptive",
    "ratio": 0.15,
    "classes": list(story_classes),
    "ensemble_weights": dict(story_weights)
}

path = Path("pipeline_data/key_photo_model.joblib")

joblib.dump(key_artifact, path, compress=3)

print("Key Photo Model saved")
print("Size:", round(path.stat().st_size / 1e6, 3), "MB")
# %%
