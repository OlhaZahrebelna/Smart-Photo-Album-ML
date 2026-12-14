# %%
try:
    from IPython.display import display
except ImportError: display = print 
# %%Imports and configuration
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report

NOISE_THRESHOLD = 0.40
STORY_THRESHOLD = 30  # minutes
MIN_STORY_SIZE = 4

# %% Load development data (do not load local test)
train_features = pd.read_pickle('processed_data/train_features.pkl')
val_features = pd.read_pickle('processed_data/val_features.pkl')
assert set(train_features.album_id).isdisjoint(val_features.album_id)
train = train_features.loc[train_features.story_id.ne('Noise')].copy()
val = val_features.loc[val_features.story_id.ne('Noise')].copy()
classes = sorted(train.story_type.unique())
assert len(classes) == 19 and '-' not in classes
assert set(val.story_type).issubset(classes)
print('Classes:', classes)
print('Train photos:', len(train), 'Validation photos:', len(val))

# %% Explicit features and model factories
numeric_cols = ['title_word_count', 'gist_word_count', 'main_entity_count', 'rest_entity_count']
category_cols = ['Labels', 'POI_cat', 'AOI_cat', 'scene_setting']
text_col = 'caption_text'
photo_cols = numeric_cols + category_cols + [text_col]

def make_model(numeric, categorical, text, max_features=10000):
    blocks = [('numeric', Pipeline([('impute', SimpleImputer(strategy='median')),
                                  ('scale', StandardScaler())]), numeric)]
    if categorical:
        blocks.append(('categorical', Pipeline([('impute', SimpleImputer(strategy='constant', fill_value='Unknown')),
                                                ('encode', OneHotEncoder(handle_unknown='ignore'))]), categorical))
    blocks.append(('text', TfidfVectorizer(max_features=max_features, ngram_range=(1, 2),
                                         min_df=2, sublinear_tf=True, dtype=np.float32), text))
    return Pipeline([('preprocessor', ColumnTransformer(blocks)),
                     ('classifier', LogisticRegression(max_iter=1000, random_state=42))])
# %% Story aggregation (same function for true or predicted groups)
def aggregate_stories(df, group_col):
    rows = []
    for (album, story), g in df.groupby(['album_id', group_col], sort=False):
        g = g.sort_values('timestamp_utc', kind='stable')
        row = {'album_id': album, group_col: story, 'photo_count': len(g),
               'duration_log': np.log1p(max(0, (g.timestamp_utc.max()-g.timestamp_utc.min()).total_seconds()))}
        for c in numeric_cols:
            row[c] = g[c].mean()
        # Preserve metadata distribution as tokens rather than just the mode.
        parts = g[text_col].fillna('').astype(str).tolist()
        for c in category_cols:
            parts.extend(c.lower() + '_' + str(v).lower().replace(' ', '_') for v in g[c].dropna())
        row['story_text'] = ' '.join(parts)
        rows.append(row)
    return pd.DataFrame(rows, columns=['album_id', group_col, 'photo_count', 'duration_log'] + numeric_cols + ['story_text'])

story_cols = ['photo_count', 'duration_log'] + numeric_cols

def oracle_stories(df):
    groups = df.groupby(['album_id','story_id'], sort=False)
    assert groups.story_type.nunique().eq(1).all(), 'Inconsistent labels within a true story; inspect before training.'
    targets = groups.story_type.first().rename('target').reset_index()
    return aggregate_stories(df, 'story_id').merge(targets, on=['album_id','story_id'], validate='one_to_one')

train_stories = oracle_stories(train)
val_stories = oracle_stories(val)
print('Train stories:', len(train_stories), 'Validation stories:', len(val_stories))

# %% Train baseline and both models (fit only on Train)
dummy = DummyClassifier(strategy='most_frequent').fit(train[photo_cols], train.story_type)
photo_model = make_model(numeric_cols, category_cols, text_col)
photo_model.fit(train[photo_cols], train.story_type)
story_model = make_model(story_cols, [], 'story_text')
story_model.fit(train_stories[story_cols + ['story_text']], train_stories.target)

# %% Shared evaluation: photo-weighted and album-weighted metrics
# Huawei categorization metric is accuracy per album, then averaged.
def metrics(df, pred, dataset, model, scope):
    y = df.story_type.to_numpy()
    pred = np.asarray(pred)
    correct = pd.DataFrame({'album_id': df.album_id.to_numpy(), 'correct': y == pred})
    return {'Dataset': dataset, 'Model': model, 'Scope': scope,
            'Accuracy': accuracy_score(y, pred),
            'Macro F1 (19 classes)': f1_score(y, pred, labels=classes, average='macro', zero_division=0),
            'Mean Album Accuracy': correct.groupby('album_id').correct.mean().mean()}

def group_photo_predictions(df, group_col):
    probs = photo_model.predict_proba(df[photo_cols])
    p = pd.DataFrame(probs, columns=photo_model.classes_)
    p['album_id'] = df.album_id.to_numpy()
    p[group_col] = df[group_col].to_numpy()
    avg = p.groupby(['album_id',group_col], sort=False)[list(photo_model.classes_)].mean()
    return avg.idxmax(axis=1).rename('prediction').reset_index()

def story_predictions(df, group_col):
    agg = aggregate_stories(df, group_col)
    if len(agg):
        agg['prediction'] = story_model.predict(agg[story_cols + ['story_text']])
    else:
        agg['prediction'] = pd.Series(dtype='object')
    return agg[['album_id', group_col, 'prediction']]

def broadcast(df, mapping, group_col):
    return df[['album_id', group_col]].merge(mapping, on=['album_id',group_col], how='left',
                                            sort=False, validate='many_to_one').prediction.to_numpy()

results = []
for name, df in [('Train', train), ('Validation', val)]:
    results.append(metrics(df, dummy.predict(df[photo_cols]), name, 'Dummy', 'Oracle non-noise'))
    results.append(metrics(df, photo_model.predict(df[photo_cols]), name, 'Photo LR', 'Oracle non-noise'))
    results.append(metrics(df, broadcast(df, group_photo_predictions(df,'story_id'),'story_id'), name,
                           'Photo LR + mean probabilities', 'Oracle true stories'))
    results.append(metrics(df, broadcast(df, story_predictions(df,'story_id'),'story_id'), name,
                           'Story LR', 'Oracle true stories'))
results_df = pd.DataFrame(results)
print(results_df.round(4).to_string(index=False))

# %% Realistic segmentation (standalone; no import of experiment script 04)
artifact = joblib.load('pipeline_data/noise_model.joblib')
noise_model = artifact['model']

def segment(features):
    df = features.copy().reset_index(drop=True)
    df['noise_probability'] = noise_model.predict_proba(df)[:, list(noise_model.classes_).index(1)]
    df['predicted_story_id'] = 'Noise'
    s = df.loc[df.noise_probability.lt(NOISE_THRESHOLD)].sort_values(['album_id','timestamp_utc'], kind='stable').copy()
    g = s.groupby('album_id', sort=False)
    boundary = g.cumcount().eq(0) | g.timestamp_utc.diff().dt.total_seconds().gt(STORY_THRESHOLD * 60)
    s['segment'] = boundary.groupby(s.album_id, sort=False).cumsum().astype(str)
    sizes = s.groupby(['album_id','segment']).segment.transform('size')
    keep = s.loc[sizes.ge(MIN_STORY_SIZE)]
    df.loc[keep.index, 'predicted_story_id'] = keep.segment
    return df

# %% Realistic validation: all photos including Noise
realistic_results = []
realistic_predictions = {}
for name, features in [('Train', train_features), ('Validation', val_features)]:
    df = segment(features)
    retained = df.loc[df.predicted_story_id.ne('Noise')].copy()
    for method in ['Photo LR', 'Photo LR + mean probabilities', 'Story LR']:
        out = df.copy()
        out['predicted_story_type'] = '-'
        if len(retained):
            if method == 'Photo LR':
                pred = photo_model.predict(retained[photo_cols])
            else:
                mapping = (group_photo_predictions(retained,'predicted_story_id') if method.startswith('Photo')
                           else story_predictions(retained,'predicted_story_id'))
                pred = broadcast(retained, mapping, 'predicted_story_id')
            out.loc[retained.index,'predicted_story_type'] = pred
        y = out.story_type.to_numpy()
        p = out.predicted_story_type.to_numpy()
        album_acc = out.assign(correct=y == p).groupby('album_id').correct.mean()
        realistic_results.append({'Dataset': name, 'Model': method,
                                  'Accuracy': accuracy_score(y,p),
                                  'Macro F1 (20 classes)': f1_score(y,p,labels=classes+['-'],average='macro',zero_division=0),
                                  'Mean Album Accuracy': album_acc.mean(), 'Minimum Album Accuracy': album_acc.min()})
        realistic_predictions[(name,method)] = out
realistic_df = pd.DataFrame(realistic_results)
print(realistic_df.round(4).to_string(index=False))

# %% Validation report for best realistic candidate
best_method = realistic_df.loc[realistic_df.Dataset.eq('Validation')].sort_values('Mean Album Accuracy', ascending=False).iloc[0].Model
best_val = realistic_predictions[('Validation',best_method)]
print('Best validation method:', best_method)
print(classification_report(best_val.story_type,best_val.predicted_story_type,labels=classes+['-'],zero_division=0))
print(best_val.assign(correct=best_val.story_type.eq(best_val.predicted_story_type)).groupby('album_id').correct.mean().round(4))
# Do not serialize a final classifier yet: first review validation results.

# %%
# %% Top classification errors

errors = best_val.loc[
    best_val["story_type"].ne(
        best_val["predicted_story_type"]
    )
]

top_errors = (
    errors.groupby([
        "story_type",
        "predicted_story_type"
    ])
    .size()
    .reset_index(name="Count")
    .sort_values("Count", ascending=False)
)

display(top_errors.head(20))
# %%
# %% Logistic Regression regularization

preprocessor = photo_model.named_steps["preprocessor"]

X_train = preprocessor.transform(train[photo_cols])

train_segmented = segment(train_features)
val_segmented = segment(val_features)

C_values = [0.01, 0.05, 0.1, 0.3, 1.0, 3.0]

regularization_results = []
regularized_models = {}

for c in C_values:

    clf = LogisticRegression(
        C=c,
        max_iter=1000,
        random_state=42
    )

    clf.fit(X_train, train["story_type"])

    regularized_models[c] = clf

    result = {"C": c}

    for name, df in [
        ("Train", train_segmented),
        ("Validation", val_segmented)
    ]:

        out = df.copy()

        retained = out.loc[
            out["predicted_story_id"].ne("Noise")
        ].copy()

        X = preprocessor.transform(
            retained[photo_cols]
        )

        probabilities = clf.predict_proba(X)

        proba_df = pd.DataFrame(
            probabilities,
            columns=clf.classes_
        )

        proba_df["album_id"] = (
            retained["album_id"].to_numpy()
        )

        proba_df["predicted_story_id"] = (
            retained["predicted_story_id"].to_numpy()
        )

        story_predictions_c = (
            proba_df.groupby([
                "album_id",
                "predicted_story_id"
            ])[list(clf.classes_)]
            .mean()
            .idxmax(axis=1)
            .rename("prediction")
            .reset_index()
        )

        predictions = retained[[
            "album_id",
            "predicted_story_id"
        ]].merge(
            story_predictions_c,
            on=["album_id", "predicted_story_id"],
            how="left",
            validate="many_to_one"
        )

        out["prediction"] = "-"

        out.loc[retained.index, "prediction"] = (
            predictions["prediction"].to_numpy()
        )

        album_acc = (
            out.assign(
                correct=out["story_type"].eq(
                    out["prediction"]
                )
            )
            .groupby("album_id")["correct"]
            .mean()
        )

        result[f"{name} Accuracy"] = album_acc.mean()

        result[f"{name} Macro F1"] = f1_score(
            out["story_type"],
            out["prediction"],
            labels=classes + ["-"],
            average="macro",
            zero_division=0
        )

        if name == "Validation":
            result["Min Album Accuracy"] = (
                album_acc.min()
            )

    result["Generalization Gap"] = (
        result["Train Accuracy"] -
        result["Validation Accuracy"]
    )

    regularization_results.append(result)

    print(
        f"C={c}: "
        f"Validation Accuracy="
        f"{result['Validation Accuracy']:.4f}"
    )

regularization_df = (
    pd.DataFrame(regularization_results)
    .sort_values(
        "Validation Accuracy",
        ascending=False
    )
)

display(regularization_df.round(4))
# %%
# %% Feature Ablation Study

from sklearn.base import clone

experiments = {
    "NLP only": ["text"],
    "Categorical only": ["categorical"],
    "Numeric only": ["numeric"],
    "NLP + Categorical": ["text", "categorical"],
    "NLP + Numeric": ["text", "numeric"],
    "All Features": ["text", "categorical", "numeric"]
}

ablation_results = []
ablation_models = {}

# Reuse the original preprocessing configuration
base_preprocessor = photo_model.named_steps["preprocessor"]

train_segmented = segment(train_features)
val_segmented = segment(val_features)

for experiment, blocks in experiments.items():

    transformers = [
        (name, clone(transformer), columns)
        for name, transformer, columns
        in base_preprocessor.transformers
        if name in blocks
    ]

    model = Pipeline([
        (
            "preprocessor",
            ColumnTransformer(transformers)
        ),
        (
            "classifier",
            LogisticRegression(
                C=0.1,
                max_iter=1000,
                random_state=42
            )
        )
    ])

    model.fit(
        train[photo_cols],
        train["story_type"]
    )

    ablation_models[experiment] = model

    result = {"Model": experiment}

    for name, df in [
        ("Train", train_segmented),
        ("Validation", val_segmented)
    ]:

        out = df.copy()

        retained = out.loc[
            out["predicted_story_id"].ne("Noise")
        ].copy()

        probabilities = model.predict_proba(
            retained[photo_cols]
        )

        proba_df = pd.DataFrame(
            probabilities,
            columns=model.classes_
        )

        proba_df["album_id"] = (
            retained["album_id"].to_numpy()
        )

        proba_df["predicted_story_id"] = (
            retained["predicted_story_id"].to_numpy()
        )

        mapping = (
            proba_df.groupby([
                "album_id",
                "predicted_story_id"
            ])[list(model.classes_)]
            .mean()
            .idxmax(axis=1)
            .rename("prediction")
            .reset_index()
        )

        out["prediction"] = "-"

        out.loc[retained.index, "prediction"] = (
            broadcast(
                retained,
                mapping,
                "predicted_story_id"
            )
        )

        album_acc = (
            out.assign(
                correct=out["story_type"].eq(
                    out["prediction"]
                )
            )
            .groupby("album_id")["correct"]
            .mean()
        )

        result[f"{name} Accuracy"] = (
            album_acc.mean()
        )

        result[f"{name} Macro F1"] = f1_score(
            out["story_type"],
            out["prediction"],
            labels=classes + ["-"],
            average="macro",
            zero_division=0
        )

        if name == "Validation":

            result["Min Album Accuracy"] = (
                album_acc.min()
            )

    result["Generalization Gap"] = (
        result["Train Accuracy"] -
        result["Validation Accuracy"]
    )

    ablation_results.append(result)

    print(
        f"{experiment}: "
        f"Validation Accuracy="
        f"{result['Validation Accuracy']:.4f}"
    )

ablation_df = (
    pd.DataFrame(ablation_results)
    .sort_values(
        "Validation Accuracy",
        ascending=False
    )
    .reset_index(drop=True)
)

display(ablation_df.round(4))
# %%
# %% Feature Ablation visualization

import matplotlib.pyplot as plt

plot_df = ablation_df.set_index("Model")

plot_df[
    ["Train Accuracy", "Validation Accuracy"]
].plot(
    kind="barh",
    figsize=(10, 6),
    color=["lightgray", "steelblue"]
)

plt.xlabel("Mean Album Accuracy")
plt.title("Story Classification — Feature Ablation")
plt.xlim(0, 1.05)
plt.legend()
plt.tight_layout()
plt.show()
# %%
# %% TF-IDF Optimization

from sklearn.base import clone

tfidf_configs = {
    "Baseline": {},

    "Higher min_df": {
        "min_df": 10
    },

    "Frequent words": {
        "min_df": 20
    },

    "Unigrams only": {
        "ngram_range": (1, 1)
    },

    "Smaller vocabulary": {
        "max_features": 3000
    },

    "Character TF-IDF": {
        "analyzer": "char_wb",
        "ngram_range": (3, 5),
        "min_df": 5
    }
}

tfidf_results = []
tfidf_models = {}

base_model = ablation_models["All Features"]

for experiment, config in tfidf_configs.items():

    model = clone(base_model)

    model.set_params(**{
        f"preprocessor__text__{key}": value
        for key, value in config.items()
    })

    model.fit(
        train[photo_cols],
        train["story_type"]
    )

    tfidf_models[experiment] = model

    result = {"Model": experiment}

    for name, df in [
        ("Train", train_segmented),
        ("Validation", val_segmented)
    ]:

        out = df.copy()

        retained = out.loc[
            out["predicted_story_id"].ne("Noise")
        ].copy()

        probabilities = model.predict_proba(
            retained[photo_cols]
        )

        proba_df = pd.DataFrame(
            probabilities,
            columns=model.classes_
        )

        proba_df["album_id"] = (
            retained["album_id"].to_numpy()
        )

        proba_df["predicted_story_id"] = (
            retained["predicted_story_id"].to_numpy()
        )

        mapping = (
            proba_df.groupby([
                "album_id",
                "predicted_story_id"
            ])[list(model.classes_)]
            .mean()
            .idxmax(axis=1)
            .rename("prediction")
            .reset_index()
        )

        out["prediction"] = "-"

        out.loc[retained.index, "prediction"] = (
            broadcast(
                retained,
                mapping,
                "predicted_story_id"
            )
        )

        album_acc = (
            out.assign(
                correct=out["story_type"].eq(
                    out["prediction"]
                )
            )
            .groupby("album_id")["correct"]
            .mean()
        )

        result[f"{name} Accuracy"] = album_acc.mean()

        result[f"{name} Macro F1"] = f1_score(
            out["story_type"],
            out["prediction"],
            labels=classes + ["-"],
            average="macro",
            zero_division=0
        )

        if name == "Validation":
            result["Min Album Accuracy"] = album_acc.min()

    result["Generalization Gap"] = (
        result["Train Accuracy"] -
        result["Validation Accuracy"]
    )

    tfidf_results.append(result)

    print(
        f"{experiment}: "
        f"Validation Accuracy="
        f"{result['Validation Accuracy']:.4f}"
    )

tfidf_results_df = (
    pd.DataFrame(tfidf_results)
    .sort_values(
        "Validation Accuracy",
        ascending=False
    )
    .reset_index(drop=True)
)

display(tfidf_results_df.round(4))
# %%
# %% Soft Voting Ensemble

from itertools import product

photo_lr = ablation_models["All Features"]
categorical_lr = ablation_models["Categorical only"]

probability_cache = {}

for name, df in [
    ("Train", train_segmented),
    ("Validation", val_segmented)
]:

    retained = df.loc[
        df["predicted_story_id"].ne("Noise")
    ].copy()

    group_cols = [
        "album_id",
        "predicted_story_id"
    ]

    # Photo-level probability aggregation
    def aggregate_probabilities(model):

        probs = pd.DataFrame(
            model.predict_proba(retained[photo_cols]),
            columns=model.classes_
        )

        probs[group_cols] = (
            retained[group_cols].to_numpy()
        )

        return (
            probs.groupby(group_cols)[classes]
            .mean()
        )

    photo_probs = aggregate_probabilities(photo_lr)

    categorical_probs = aggregate_probabilities(
        categorical_lr
    )

    # Story-level probabilities
    aggregated = aggregate_stories(
        retained,
        "predicted_story_id"
    )

    story_probs = pd.DataFrame(
        story_model.predict_proba(
            aggregated[story_cols + ["story_text"]]
        ),
        columns=story_model.classes_
    )

    story_probs[group_cols] = (
        aggregated[group_cols].to_numpy()
    )

    story_probs = (
        story_probs
        .set_index(group_cols)
        .reindex(photo_probs.index)[classes]
    )

    categorical_probs = categorical_probs.reindex(
        photo_probs.index
    )[classes]

    probability_cache[name] = {
        "df": df,
        "retained": retained,
        "photo": photo_probs,
        "story": story_probs,
        "categorical": categorical_probs
    }


# Ensemble weight optimization

ensemble_results = []

for p, s, c in product(range(6), repeat=3):

    if p + s + c != 5:
        continue

    w_photo = p / 5
    w_story = s / 5
    w_cat = c / 5

    result = {
        "Photo weight": w_photo,
        "Story weight": w_story,
        "Categorical weight": w_cat
    }

    for name, cache in probability_cache.items():

        combined = (
            w_photo * cache["photo"] +
            w_story * cache["story"] +
            w_cat * cache["categorical"]
        )

        mapping = (
            combined.idxmax(axis=1)
            .rename("prediction")
            .reset_index()
        )

        out = cache["df"].copy()
        retained = cache["retained"]

        out["prediction"] = "-"

        out.loc[retained.index, "prediction"] = (
            broadcast(
                retained,
                mapping,
                "predicted_story_id"
            )
        )

        album_acc = (
            out.assign(
                correct=out["story_type"].eq(
                    out["prediction"]
                )
            )
            .groupby("album_id")["correct"]
            .mean()
        )

        result[f"{name} Accuracy"] = (
            album_acc.mean()
        )

        result[f"{name} Macro F1"] = f1_score(
            out["story_type"],
            out["prediction"],
            labels=classes + ["-"],
            average="macro",
            zero_division=0
        )

        if name == "Validation":

            result["Min Album Accuracy"] = (
                album_acc.min()
            )

    result["Generalization Gap"] = (
        result["Train Accuracy"] -
        result["Validation Accuracy"]
    )

    ensemble_results.append(result)


ensemble_df = (
    pd.DataFrame(ensemble_results)
    .sort_values(
        "Validation Accuracy",
        ascending=False
    )
    .reset_index(drop=True)
)

display(ensemble_df.round(4))
# %%
# %% Final ensemble error analysis

cache = probability_cache["Validation"]

ensemble_probs = (
    0.4 * cache["photo"] +
    0.6 * cache["story"]
)

mapping = (
    ensemble_probs.idxmax(axis=1)
    .rename("prediction")
    .reset_index()
)

ensemble_val = cache["df"].copy()
retained = cache["retained"]

ensemble_val["predicted_story_type"] = "-"

ensemble_val.loc[
    retained.index,
    "predicted_story_type"
] = broadcast(
    retained,
    mapping,
    "predicted_story_id"
)

# Per-album accuracy

album_accuracy = (
    ensemble_val.assign(
        correct=ensemble_val["story_type"].eq(
            ensemble_val["predicted_story_type"]
        )
    )
    .groupby("album_id")["correct"]
    .mean()
    .sort_values()
)

display(album_accuracy.round(4))

# Classification report

print(
    classification_report(
        ensemble_val["story_type"],
        ensemble_val["predicted_story_type"],
        labels=classes + ["-"],
        zero_division=0
    )
)

# Most frequent errors

ensemble_errors = (
    ensemble_val.loc[
        ensemble_val["story_type"].ne(
            ensemble_val["predicted_story_type"]
        )
    ]
    .groupby([
        "story_type",
        "predicted_story_type"
    ])
    .size()
    .reset_index(name="Count")
    .sort_values("Count", ascending=False)
)

display(ensemble_errors.head(15))
# %%
# %% Story-level error analysis

wrong_photos = ensemble_val.loc[
    ensemble_val["story_type"].ne(
        ensemble_val["predicted_story_type"]
    )
    & ensemble_val["story_id"].ne("Noise")
    & ensemble_val["predicted_story_id"].ne("Noise")
].copy()

wrong_stories = (
    wrong_photos
    .groupby([
        "album_id",
        "story_id",
        "predicted_story_id",
        "story_type",
        "predicted_story_type"
    ])
    .agg(
        Wrong_Photos=("event_id", "size"),

        Caption_Examples=(
            "caption_title",
            lambda x: " | ".join(
                x.dropna()
                .astype(str)
                .unique()[:6]
            )
        )
    )
    .reset_index()
    .sort_values(
        "Wrong_Photos",
        ascending=False
    )
)

with pd.option_context("display.max_colwidth", 200):
    display(wrong_stories.head(15))
# %%
# %% Semantic Embeddings

from model2vec import StaticModel
from time import perf_counter

encoder = StaticModel.from_pretrained(
    "minishlab/potion-base-8M"
)

embedding_start = perf_counter()

# Encode each photo caption
train_embeddings = encoder.encode(
    train["caption_text"]
    .fillna("")
    .astype(str)
    .tolist()
)

print("Embedding shape:", train_embeddings.shape)
print("Embedding dtype:", train_embeddings.dtype)

print(
    "Encoding time:",
    round(perf_counter() - embedding_start, 2),
    "seconds"
)


def aggregate_embeddings(df, embeddings, story_col):

    embedding_df = pd.DataFrame(
        embeddings,
        index=df.index
    )

    embedding_df["album_id"] = df["album_id"]
    embedding_df[story_col] = df[story_col]

    return (
        embedding_df
        .groupby(["album_id", story_col])
        .mean()
    )


# Aggregate ground truth training stories

X_semantic_train = aggregate_embeddings(
    train,
    train_embeddings,
    "story_id"
)

y_semantic_train = (
    train.groupby(["album_id", "story_id"])
    ["story_type"]
    .first()
    .reindex(X_semantic_train.index)
)

semantic_model = LogisticRegression(
    C=1.0,
    max_iter=1000,
    random_state=42
)

semantic_model.fit(
    X_semantic_train,
    y_semantic_train
)

print(
    "Training stories:",
    len(X_semantic_train)
)

print("Semantic model trained")
# %%
# %% Semantic Model Evaluation

semantic_results = []

semantic_probability_cache = {}

for name, cache in probability_cache.items():

    retained = cache["retained"].copy()

    embeddings = encoder.encode(
        retained["caption_text"]
        .fillna("")
        .astype(str)
        .tolist()
    )

    story_embeddings = aggregate_embeddings(
        retained,
        embeddings,
        "predicted_story_id"
    )

    semantic_probs = pd.DataFrame(
        semantic_model.predict_proba(
            story_embeddings
        ),
        columns=semantic_model.classes_,
        index=story_embeddings.index
    )

    semantic_probs = (
        semantic_probs
        .reindex(cache["photo"].index)[classes]
    )

    assert not semantic_probs.isna().any().any()

    semantic_probability_cache[name] = semantic_probs


for semantic_weight in [0, 0.2, 0.4, 0.6, 0.8, 1.0]:

    result = {
        "Semantic weight": semantic_weight,
        "Original ensemble weight": 1 - semantic_weight
    }

    for name, cache in probability_cache.items():

        original_probs = (
            0.4 * cache["photo"] +
            0.6 * cache["story"]
        )

        combined = (
            (1 - semantic_weight) * original_probs +
            semantic_weight *
            semantic_probability_cache[name]
        )

        mapping = (
            combined.idxmax(axis=1)
            .rename("prediction")
            .reset_index()
        )

        out = cache["df"].copy()
        retained = cache["retained"]

        out["prediction"] = "-"

        out.loc[retained.index, "prediction"] = (
            broadcast(
                retained,
                mapping,
                "predicted_story_id"
            )
        )

        album_acc = (
            out.assign(
                correct=out["story_type"].eq(
                    out["prediction"]
                )
            )
            .groupby("album_id")["correct"]
            .mean()
        )

        result[f"{name} Accuracy"] = album_acc.mean()

        result[f"{name} Macro F1"] = f1_score(
            out["story_type"],
            out["prediction"],
            labels=classes + ["-"],
            average="macro",
            zero_division=0
        )

        if name == "Validation":
            result["Min Album Accuracy"] = (
                album_acc.min()
            )

    result["Generalization Gap"] = (
        result["Train Accuracy"] -
        result["Validation Accuracy"]
    )

    semantic_results.append(result)


semantic_results_df = (
    pd.DataFrame(semantic_results)
    .sort_values(
        "Validation Accuracy",
        ascending=False
    )
    .reset_index(drop=True)
)

display(semantic_results_df.round(4))
# %%
# %% Save models and compare artifact sizes

from pathlib import Path
import joblib

model_dir = Path("pipeline_data")
model_dir.mkdir(exist_ok=True)

models_to_save = {
    "photo_classifier": ablation_models["All Features"],
    "story_classifier": story_model,
    "categorical_classifier": ablation_models["Categorical only"],
    "semantic_classifier": semantic_model
}

model_sizes = []

for name, model in models_to_save.items():

    path = model_dir / f"{name}.joblib"

    joblib.dump(model, path, compress=3)

    model_sizes.append({
        "Model": name,
        "Size MB": path.stat().st_size / 1e6
    })


# Save semantic encoder locally

encoder_path = model_dir / "semantic_encoder"

encoder.save_pretrained(str(encoder_path))

encoder_size = sum(
    f.stat().st_size
    for f in encoder_path.rglob("*")
    if f.is_file()
) / 1e6

model_sizes.append({
    "Model": "semantic_encoder",
    "Size MB": encoder_size
})

# Existing noise model

noise_path = model_dir / "noise_model.joblib"

if noise_path.exists():

    model_sizes.append({
        "Model": "noise_classifier",
        "Size MB": noise_path.stat().st_size / 1e6
    })

model_sizes_df = pd.DataFrame(model_sizes)

display(model_sizes_df.round(4))

print(
    "Total size of all candidate models:",
    round(model_sizes_df["Size MB"].sum(), 4),
    "MB"
)
# %%
# %% Save final Story Classification models

from pathlib import Path
import joblib
import json

model_dir = Path("pipeline_data")
model_dir.mkdir(parents=True, exist_ok=True)

# Save Photo-level classifier
joblib.dump(
    ablation_models["All Features"],
    model_dir / "photo_classifier.joblib",
    compress=3
)

# Save Story-level classifier
joblib.dump(
    story_model,
    model_dir / "story_classifier.joblib",
    compress=3
)

# Save Semantic classifier
joblib.dump(
    semantic_model,
    model_dir / "semantic_classifier.joblib",
    compress=3
)

# Save Semantic Encoder locally
encoder.save_pretrained(
    str(model_dir / "semantic_encoder")
)

# Save pipeline configuration
config = {
    "noise_threshold": 0.40,
    "story_threshold_minutes": 30,
    "min_story_size": 4,

    "ensemble_weights": {
        "photo": 0.24,
        "story": 0.36,
        "semantic": 0.40
    },

    "lightweight_ensemble_weights": {
        "photo": 0.40,
        "story": 0.60
    },

    "photo_features": list(photo_cols),
    "story_features": list(story_cols) + ["story_text"],
    "classes": list(classes),

    "validation_metrics": {
        "noise_f1": 0.9462,
        "story_iou": 0.9663,
        "story_classification_accuracy": 0.8366,
        "story_classification_macro_f1": 0.8656
    }
}

with open(
    model_dir / "pipeline_config.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        config,
        f,
        indent=4,
        ensure_ascii=False
    )

print("All models and configuration saved successfully.")
# %%
