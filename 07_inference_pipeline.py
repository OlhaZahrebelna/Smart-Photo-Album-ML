"""Inference only: run from project root or use --models. No training or targets required."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from model2vec import StaticModel
from threadpoolctl import threadpool_limits
from preprocessing import build_photo_features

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

def semantic_input(df, extra_cols):

    return pd.concat(
        [
            model_input(df),
            df[extra_cols].astype(float)
        ],
        axis=1
    )

story_meta_numeric = ["title_word_count", "gist_word_count", "main_entity_count", "rest_entity_count"]
story_prob_cols = [f"key_story_prob_{i}" for i in range(19)]
story_extra_numeric = story_prob_cols + ["key_story_confidence", "key_story_entropy", "key_photo_story_agreement"]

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

def type_key_input(df, variant):
    x = semantic_input(df, semantic_cols)
    if variant != "Matched LR control":
        x = pd.concat([x, df[story_extra_numeric + ["key_predicted_story_type"]]], axis=1)
    if variant == "LR Story Type + Text Interaction":
        x["key_story_caption"] = df["key_story_caption"]
    return x

VARIANT = "LR Story Type + Text Interaction"

def load_models(model_dir):
    global config, noise_model, encoder, story_classes, story_photo_cols, story_group_cols, story_weights, story_models, key_model, key_ratio
    model_dir = Path(model_dir)
    with (model_dir / "pipeline_config.json").open(encoding="utf-8") as f:
        config = json.load(f)
    noise_model = joblib.load(model_dir / "noise_model.joblib")["model"]
    encoder = StaticModel.from_pretrained(str(model_dir / "semantic_encoder"))
    story_classes = list(config["classes"])
    assert len(story_classes) == 19
    story_photo_cols = list(config["photo_features"])
    story_group_cols = list(config["story_features"])
    story_weights = config["ensemble_weights"]
    story_models = tuple(joblib.load(model_dir / name) for name in (
        "photo_classifier.joblib", "story_classifier.joblib", "semantic_classifier.joblib"))
    artifact = joblib.load(model_dir / "key_photo_model.joblib")
    key_model = artifact["model"]
    key_ratio = float(artifact["ratio"])
    if artifact["variant"] != VARIANT or artifact["classes"] != story_classes or artifact["ensemble_weights"] != story_weights:
        raise ValueError("Key photo artifact and story configuration do not match")

def predict_features(features):
    # Preserve input ordering; segment resets index internally.
    full = segment(features.reset_index(drop=True))
    full["predicted_story_type"] = "-"
    full["predicted_key_photo"] = "-"
    retained = build_key_features(full, "predicted_story_id")
    if len(retained):
        retained = add_semantic_features(retained, "predicted_story_id")
        retained = add_story_type_context(retained, story_models)
        full.loc[retained.index, "predicted_story_type"] = retained["key_predicted_story_type"]
        scores = pd.Series(0.0, index=full.index)
        scores.loc[retained.index] = key_model.predict_proba(type_key_input(retained, VARIANT))[:, list(key_model.classes_).index(1)]
        selected = rank_key_photos(full, scores, "adaptive", key_ratio)
        full["predicted_key_photo"] = np.where(selected.eq(1), "Y", "-")
    return full[["album_id", "event_id", "predicted_story_id", "predicted_story_type", "predicted_key_photo"]].rename(columns={"predicted_story_id":"story_id", "predicted_story_type":"story_type", "predicted_key_photo":"key_photo"})

def predict_album(data):
    raw = data.drop(columns=["story_id", "story_type", "key_photo"], errors="ignore").reset_index(drop=True)
    if "album_id" not in raw:
        raw["album_id"] = "__single_album__"
    if raw[["album_id", "event_id"]].duplicated().any():
        raise ValueError("Duplicate event IDs within album")
    features = build_photo_features(raw).sort_index()
    return predict_features(features)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Complete album TSV/TXT or CSV")
    parser.add_argument("output", type=Path)
    parser.add_argument("--models", type=Path, default=Path(__file__).resolve().parent / "pipeline_data")
    args = parser.parse_args()
    raw = pd.read_csv(args.input, sep="," if args.input.suffix.lower()==".csv" else "\t")
    with threadpool_limits(limits=1):
        load_models(args.models)
        result = predict_album(raw)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if "album_id" not in raw:
        result = result.drop(columns="album_id")
    result.to_csv(args.output, sep="," if args.output.suffix.lower()==".csv" else "\t", index=False)
    print(f"Saved {len(result)} predictions to {args.output}")

if __name__ == "__main__":
    main()

