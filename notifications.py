import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score

FEATURES = ['hour', 'is_night', 'recent_same_app', 'recent_all']

# app: (notifications per day, base chance of responding, usual hour)
SPEC = {
    'WhatsApp': (35, 0.80, 20), 'Gmail': (18, 0.35, 10),
    'Instagram': (30, 0.30, 21), 'Bank': (2, 0.90, 12),
    'News': (12, 0.15, 8), 'Games': (10, 0.10, 17), 'Calendar': (4, 0.85, 9),
}


def find_col(df, keywords):
    for kw in keywords:
        for c in df.columns:
            if kw in c.lower():
                return c
    return None


def parse_time(s):
    if pd.api.types.is_numeric_dtype(s):
        unit = 'ms' if s.dropna().median() > 1e11 else 's'
        return pd.to_datetime(s, unit=unit, errors='coerce')
    return pd.to_datetime(s, errors='coerce')


def add_features(df):
    df = df.sort_values('timestamp').reset_index(drop=True)
    secs = df['timestamp'].values.astype('datetime64[s]').astype('int64')
    df['hour'] = df['timestamp'].dt.hour + df['timestamp'].dt.minute / 60
    df['is_night'] = ((df['hour'] >= 23) | (df['hour'] < 7)).astype(int)
    df['recent_all'] = np.arange(len(df)) - np.searchsorted(secs, secs - 3600, side='left')
    recent = np.zeros(len(df), dtype=int)
    for _, idx in df.groupby('app').indices.items():
        t = secs[idx]
        recent[idx] = np.arange(len(t)) - np.searchsorted(t, t - 3600, side='left')
    df['recent_same_app'] = recent
    return df


def generate_sample(seed=7):
    """Simulated notification log. The response rule is written by hand below."""
    rng = np.random.default_rng(seed)
    start = pd.Timestamp('2026-05-01')
    rows = []
    for app, (rate, base, peak) in SPEC.items():
        for day in range(30):
            for _ in range(rng.poisson(rate)):
                h = float(np.clip(rng.normal(peak, 3.5), 0, 23.9))
                rows.append({'app': app, 'base': base,
                             'timestamp': start + pd.Timedelta(days=day, hours=h)})
    df = add_features(pd.DataFrame(rows))
    p = (df['base'] * np.where(df['is_night'] == 1, 0.3, 1.0)
         * (0.93 ** df['recent_same_app']))
    df['responded'] = (rng.random(len(df)) < p).astype(int)
    return df[['app', 'timestamp', 'responded']]


def load_upload(raw):
    ac = find_col(raw, ['app', 'package'])
    tc = find_col(raw, ['timestamp', 'time', 'date'])
    rc = find_col(raw, ['respon', 'open', 'click', 'seen'])
    if not (ac and tc and rc):
        raise ValueError('CSV needs columns named app, timestamp and responded.')
    df = pd.DataFrame({'app': raw[ac].astype(str).str.strip(),
                       'timestamp': parse_time(raw[tc])})
    r = raw[rc]
    if pd.api.types.is_numeric_dtype(r):
        df['responded'] = (r.fillna(0) > 0).astype(int)
    else:
        df['responded'] = (r.astype(str).str.lower()
                           .isin(['1', 'yes', 'true', 'y', 'opened', 'responded']).astype(int))
    return df.dropna(subset=['timestamp'])


def tier(p):
    return 'HIGH' if p >= 0.6 else 'MEDIUM' if p >= 0.3 else 'LOW'


def analyse(df):
    df = add_features(df)
    if len(df) < 200:
        raise ValueError('Need at least 200 notifications.')
    if df['app'].nunique() < 3:
        raise ValueError('Need at least 3 different apps.')
    cut = int(len(df) * 0.7)
    y = df['responded']
    if y.iloc[:cut].nunique() < 2:
        raise ValueError('"responded" needs both 0 and 1 values in the earlier part of the log.')

    X = pd.concat([pd.get_dummies(df['app'], prefix='app').astype(int), df[FEATURES]], axis=1)
    model = RandomForestClassifier(n_estimators=150, min_samples_leaf=5, random_state=0)
    model.fit(X.iloc[:cut], y.iloc[:cut])

    test = df.iloc[cut:].copy()
    test['prob'] = model.predict_proba(X.iloc[cut:])[:, 1]
    y_test = test['responded']
    accuracy = accuracy_score(y_test, test['prob'] >= 0.5)
    majority = int(y.iloc[:cut].mean() >= 0.5)
    baseline = (y_test == majority).mean()
    try:
        auc = roc_auc_score(y_test, test['prob'])
    except ValueError:
        auc = None

    imp = pd.Series(model.feature_importances_, index=X.columns)
    app_cols = [c for c in X.columns if c.startswith('app_')]
    factors = sorted(
        [('Which app sent it', imp[app_cols].sum()),
         ('Time of day', imp['hour'] + imp['is_night']),
         ('Burst: same app in the last hour', imp['recent_same_app']),
         ('Load: all apps in the last hour', imp['recent_all'])],
        key=lambda f: -f[1])
    factors = [(n, round(v * 100, 1)) for n, v in factors]

    n_days = max((df['timestamp'].max() - df['timestamp'].min()).total_seconds() / 86400, 1)
    summary = df.groupby('app').agg(total=('responded', 'size'),
                                    rate=('responded', 'mean')).reset_index()
    summary['per_day'] = (summary['total'] / n_days).round(1)
    summary['predicted'] = summary['app'].map(test.groupby('app')['prob'].mean())
    summary['predicted'] = summary['predicted'].fillna(summary['rate'])
    summary['tier'] = summary['predicted'].apply(tier)
    summary = summary.sort_values('predicted', ascending=False)
    summary['predicted'] = (summary['predicted'] * 100).round().astype(int)
    summary['rate'] = (summary['rate'] * 100).round().astype(int)

    latest = test.tail(15).sort_values('prob', ascending=False)
    inbox = [{'time': t.strftime('%d %b %H:%M'), 'app': a, 'prob': int(round(p * 100)),
              'tier': tier(p), 'responded': 'Yes' if r else 'No'}
             for t, a, p, r in zip(latest['timestamp'], latest['app'],
                                   latest['prob'], latest['responded'])]

    return {'n': len(df), 'n_train': cut, 'n_test': len(test),
            'accuracy': round(accuracy * 100, 1), 'baseline': round(baseline * 100, 1),
            'auc': round(auc, 2) if auc is not None else None,
            'factors': factors, 'apps': summary.to_dict('records'), 'inbox': inbox}