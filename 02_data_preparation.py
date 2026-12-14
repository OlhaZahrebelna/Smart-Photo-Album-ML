# %% Imports
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from preprocessing import build_photo_features

RANDOM_STATE = 42
OUTPUT_DIR = Path('processed_data')

# %% Load complete albums
paths = sorted(Path('train').glob('*.txt'))
if not paths:
    raise FileNotFoundError('No .txt files found in train/. Run from the project root.')

# Preserve the literal '-' noise / non-key labels.
raw_df = pd.concat(
    [pd.read_csv(p, sep='\t').assign(album_id=p.stem) for p in paths],
    ignore_index=True,
)
if raw_df['story_type'].isna().any():
    raise ValueError('Missing story_type labels; inspect the source data before splitting.')

# %% Split whole albums: approximately 71.4 / 14.3 / 14.3
# First reserve the local test set; then split the development data.
outer_splitter = StratifiedGroupKFold(
    n_splits=7, shuffle=True, random_state=RANDOM_STATE
)
development_idx, test_idx = next(outer_splitter.split(
    raw_df, raw_df['story_type'], groups=raw_df['album_id']
))
development_raw = raw_df.iloc[development_idx].copy()
test_raw = raw_df.iloc[test_idx].copy()

inner_splitter = StratifiedGroupKFold(
    n_splits=6, shuffle=True, random_state=RANDOM_STATE
)
train_idx, val_idx = next(inner_splitter.split(
    development_raw, development_raw['story_type'],
    groups=development_raw['album_id']
))
train_raw = development_raw.iloc[train_idx].copy()
val_raw = development_raw.iloc[val_idx].copy()

raw_splits = {'Train': train_raw, 'Validation': val_raw, 'Test': test_raw}

# %% Verify split integrity
album_sets = {name: set(df['album_id']) for name, df in raw_splits.items()}
for (name_a, albums_a), (name_b, albums_b) in combinations(album_sets.items(), 2):
    assert albums_a.isdisjoint(albums_b), f'Album overlap: {name_a} / {name_b}'
assert set.union(*album_sets.values()) == set(raw_df['album_id'])
assert sum(len(df) for df in raw_splits.values()) == len(raw_df)
assert sum(df.index.nunique() for df in raw_splits.values()) == len(raw_df)

summary = pd.DataFrame({name: {
    'Photos': len(df),
    'Photos %': 100 * len(df) / len(raw_df),
    'Albums': df['album_id'].nunique(),
    'Albums %': 100 * df['album_id'].nunique() / raw_df['album_id'].nunique(),
    'Noise %': 100 * df['story_id'].eq('Noise').mean(),
    'Key photos %': 100 * df['key_photo'].eq('Y').mean(),
    'Story types': df['story_type'].nunique(),
} for name, df in raw_splits.items()}).T
print('\nSplit summary:\n', summary.round(2).to_string())

# %% Check class coverage (diagnostics only; do not tune models on test)
distribution = pd.concat({name: pd.DataFrame({
    'Count': df['story_type'].value_counts(),
    'Percent': df['story_type'].value_counts(normalize=True) * 100,
}) for name, df in raw_splits.items()}, axis=1).fillna(0)
print('\nStory type distribution:\n', distribution.round(2).to_string())
all_categories = set(raw_df['story_type'])
for name, df in raw_splits.items():
    print(f'Missing categories in {name}:', sorted(all_categories - set(df['story_type'])))
print('\nAlbums per story type:\n', raw_df.groupby('story_type')['album_id'].nunique().to_string())

# %% Stateless feature engineering (complete albums only)
train_features = build_photo_features(train_raw)
val_features = build_photo_features(val_raw)
test_features = build_photo_features(test_raw)
feature_splits = {'Train': train_features, 'Validation': val_features, 'Test': test_features}
for name, df in feature_splits.items():
    assert len(df) == len(raw_splits[name])
    assert set(df['album_id']) == album_sets[name]

# %% Targets for development (never model inputs)
y_noise_train = train_features['story_id'].eq('Noise').astype(int)
y_noise_val = val_features['story_id'].eq('Noise').astype(int)
y_key_train = train_features['key_photo'].eq('Y').astype(int)
y_key_val = val_features['key_photo'].eq('Y').astype(int)

# %% Explicit feature allowlist for the noise model
numeric_cols = [
    'log_gap_prev', 'log_gap_next', 'gap_prev_missing', 'gap_next_missing',
    'log_geo_distance_prev', 'log_geo_distance_next',
    'same_POI_prev', 'same_POI_next', 'same_POI_cat_prev', 'same_POI_cat_next',
    'same_AOI_prev', 'same_AOI_next', 'same_AOI_cat_prev', 'same_AOI_cat_next',
    'same_Labels_prev', 'same_Labels_next',
    'title_word_count', 'gist_word_count', 'main_entity_count', 'rest_entity_count',
]
categorical_cols = ['Labels', 'POI_cat', 'AOI_cat', 'scene_setting']
text_cols = ['caption_text']
feature_cols = numeric_cols + categorical_cols + text_cols
assert not set(feature_cols) & {'story_id', 'story_type', 'key_photo', 'album_id', 'event_id'}
X_train = train_features[feature_cols].copy()
X_val = val_features[feature_cols].copy()

# %% Feature quality checks
for name, df in feature_splits.items():
    numeric = df.select_dtypes(include='number').to_numpy(dtype=float, na_value=np.nan)
    print(f'\n{name}:')
    print('Failed caption parsing:', df['caption_parse_failed'].sum())
    print('Infinite numeric values:', np.isinf(numeric).sum())
    print('Duplicate album/event IDs:', df.duplicated(['album_id', 'event_id']).sum())

# %% Save prepared datasets and split manifest
OUTPUT_DIR.mkdir(exist_ok=True)
for name, df in [('train', train_features), ('val', val_features), ('test', test_features)]:
    path = OUTPUT_DIR / f'{name}_features.pkl'
    df.to_pickle(path)
    print('Saved:', path, df.shape)

manifest = pd.DataFrame([
    {'album_id': album_id, 'split': name}
    for name, albums in album_sets.items() for album_id in sorted(albums)
]).sort_values('album_id')
manifest.to_csv(OUTPUT_DIR / 'album_split.csv', index=False)
print('Saved:', OUTPUT_DIR / 'album_split.csv')