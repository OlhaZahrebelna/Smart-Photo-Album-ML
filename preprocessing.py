"""Stateless photo features. No target columns are read by this module."""
import json
import numpy as np
import pandas as pd


def haversine(lat1, lng1, lat2, lng2):
    lat1, lng1, lat2, lng2 = map(np.radians, (lat1, lng1, lat2, lng2))
    a = np.sin((lat2-lat1)/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin((lng2-lng1)/2)**2
    return 2*6371000*np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def parse_caption(value):
    try:
        obj = json.loads(value)
        return obj if isinstance(obj, dict) else {}
    except (TypeError, ValueError):
        return {}


def text_value(value):
    return value if isinstance(value, str) else ''


def dict_value(value):
    return value if isinstance(value, dict) else {}


def build_photo_features(data):
    """Return original rows plus stateless features, sorted within each album.

    Pass complete albums; if album_id is absent, input must be a single album.
    Missing neighbour values are retained for downstream preprocessing.
    """
    df = data.copy()
    single_album = 'album_id' not in df.columns
    if single_album:
        df['album_id'] = '__single_album__'
    df['timestamp_utc'] = pd.to_datetime(df['timestamp'], utc=True, format='mixed', errors='coerce')
    df = df.sort_values(['album_id', 'timestamp_utc'], kind='stable').copy()
    g = df.groupby('album_id', sort=False)
    df['gap_from_prev_seconds'] = g['timestamp_utc'].diff().dt.total_seconds()
    df['gap_to_next_seconds'] = (-g['timestamp_utc'].diff(-1)).dt.total_seconds()
    for direction, shift in [('prev', 1), ('next', -1)]:
        gap_col = 'gap_from_prev_seconds' if direction == 'prev' else 'gap_to_next_seconds'
        df[f'gap_{direction}_missing'] = df[gap_col].isna().astype('int8')
        df[f'log_gap_{direction}'] = np.log1p(df[gap_col].clip(lower=0))
        df[f'geo_distance_{direction}_m'] = haversine(df['lat'], df['lng'], g['lat'].shift(shift), g['lng'].shift(shift))
        df[f'log_geo_distance_{direction}'] = np.log1p(df[f'geo_distance_{direction}_m'])
        for col in ['POI', 'POI_cat', 'AOI', 'AOI_cat', 'Labels']:
            neighbor = g[col].shift(shift)
            valid = df[col].notna() & neighbor.notna()
            df[f'same_{col}_{direction}'] = df[col].eq(neighbor).where(valid).astype('Float64')
    parsed = df['Caption'].map(parse_caption)
    df['caption_title'] = parsed.map(lambda x: text_value(x.get('<TITLE>')))
    df['caption_gist'] = parsed.map(lambda x: text_value(x.get('<GIST>')))
    df['caption_text'] = df['caption_title'] + ' ' + df['caption_gist']
    df['title_word_count'] = df['caption_title'].str.split().str.len()
    df['gist_word_count'] = df['caption_gist'].str.split().str.len()
    df['main_entity_count'] = parsed.map(lambda x: len(dict_value(x.get('<MAIN_ENTITY>'))))
    df['rest_entity_count'] = parsed.map(lambda x: len(dict_value(x.get('<REST_ENTITY>'))))
    df['scene_setting'] = parsed.map(lambda x: text_value(dict_value(x.get('<SCENE>')).get('setting')))
    df['scene_location'] = parsed.map(lambda x: text_value(dict_value(x.get('<SCENE>')).get('location')))
    df['scene_time'] = parsed.map(lambda x: text_value(dict_value(x.get('<SCENE>')).get('time')))
    df['caption_parse_failed'] = parsed.map(lambda x: int(not x))
    if single_album:
        df = df.drop(columns='album_id')
    return df
