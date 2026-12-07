from flask import Flask, render_template, request, Response
import pandas as pd
import numpy as np
from notifications import generate_sample, analyse, load_upload
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 5 * 1024 * 1024  # 5 MB upload limit

FEATURES = ['calls', 'avg_duration', 'avg_hour', 'answered_ratio']
ORDER = {'HIGH': 0, 'MEDIUM': 1, 'LOW': 2}


def generate_sample_df():
    """Fake call log used for the 'Try with sample data' button."""
    rng = np.random.default_rng(1)
    people = {'Mum': (40, 19, 8), 'Dad': (30, 18, 6), 'Best Friend': (45, 21, 12),
              'Boss': (20, 10, 5), 'Doctor': (3, 11, 3), 'Colleague': (12, 11, 4),
              'Cousin': (8, 20, 7), 'Delivery': (4, 13, 1), 'Spam A': (5, 14, 0.5),
              'Spam B': (6, 15, 0.4), 'Unknown': (3, 23, 0.3)}
    rows = []
    for name, (n, h, d) in people.items():
        for _ in range(n):
            day = pd.Timestamp('2026-05-01') + pd.Timedelta(days=int(rng.integers(0, 30)))
            ts = day + pd.Timedelta(hours=float(np.clip(rng.normal(h, 2), 0, 23.5)))
            rows.append({'name': name, 'number': 'xxx', 'date': ts,
                         'duration': int(max(0, rng.normal(d * 60, 30))),
                         'type': str(rng.choice(['incoming', 'outgoing', 'missed'],
                                                p=[.5, .35, .15]))})
    return pd.DataFrame(rows)


def find_col(df, keywords):
    for kw in keywords:
        for c in df.columns:
            if kw in c.lower():
                return c
    return None


def parse_time(series):
    if pd.api.types.is_numeric_dtype(series):
        unit = 'ms' if series.dropna().median() > 1e11 else 's'
        return pd.to_datetime(series, unit=unit, errors='coerce')
    return pd.to_datetime(series, errors='coerce')


def build_features(df):
    name_col = find_col(df, ['name'])
    num_col = find_col(df, ['number', 'phone'])
    time_col = find_col(df, ['date', 'time'])
    dur_col = find_col(df, ['duration'])
    type_col = find_col(df, ['type'])

    if time_col is None or (name_col is None and num_col is None):
        raise ValueError("Need a date column and a name or number column.")

    if name_col and num_col:
        contact = df[name_col].fillna('').astype(str).str.strip()
        contact = contact.where(contact != '', df[num_col].astype(str))
    else:
        contact = df[name_col or num_col].astype(str)

    times = parse_time(df[time_col])
    if times.notna().sum() == 0:
        raise ValueError("Could not read the dates in your file.")
    hour = times.dt.hour + times.dt.minute / 60

    if dur_col:
        duration = pd.to_numeric(df[dur_col], errors='coerce').fillna(0) / 60
    else:
        duration = pd.Series(0.0, index=df.index)

    if type_col:
        t = df[type_col]
        if pd.api.types.is_numeric_dtype(t):
            missed = t == 3
        else:
            missed = t.astype(str).str.lower().str.contains('miss|reject')
        answered = ~missed
    else:
        answered = pd.Series(True, index=df.index)

    calls = pd.DataFrame({'contact': contact, 'hour': hour,
                          'duration': duration, 'answered': answered})
    calls = calls.dropna(subset=['hour'])
    calls = calls[calls['contact'].str.strip() != '']

    contacts = calls.groupby('contact').agg(
        calls=('hour', 'size'),
        avg_duration=('duration', 'mean'),
        avg_hour=('hour', 'mean'),
        answered_ratio=('answered', 'mean'),
    ).reset_index()
    return calls, contacts


def score_and_tier(f):
    score = (0.5 * f['calls'].rank(pct=True)
             + 0.3 * f['avg_duration'].rank(pct=True)
             + 0.2 * f['answered_ratio'].rank(pct=True))
    tier = pd.cut(score, bins=[-1, 0.4, 0.7, 2], labels=['LOW', 'MEDIUM', 'HIGH'])
    return tier.astype(str)


def build_model(f):
    scaler = StandardScaler().fit(f[FEATURES])
    X = scaler.transform(f[FEATURES])
    y = score_and_tier(f)
    k = min(5, len(f))
    knn = KNeighborsClassifier(n_neighbors=k).fit(X, y)
    agreement = None
    try:
        cv = min(5, int(y.value_counts().min()))
        if cv >= 2:
            agreement = cross_val_score(
                KNeighborsClassifier(n_neighbors=k), X, y, cv=cv).mean()
    except Exception:
        pass
    return scaler, knn, agreement


def run_analysis(df, is_sample=False):
    """Shared by the upload route and the sample route."""
    calls, contacts = build_features(df)
    if len(contacts) < 6:
        raise ValueError('Need at least 6 different contacts to analyse.')

    scaler, knn, agreement = build_model(contacts)
    contacts['priority'] = knn.predict(scaler.transform(contacts[FEATURES]))

    prio = dict(zip(contacts['contact'], contacts['priority']))
    calls['priority'] = calls['contact'].map(prio)
    low = calls[calls['priority'] == 'LOW']
    low_hours = [f"{int(h):02d}:00"
                 for h in low['hour'].astype(int).value_counts().head(3).index]

    rows = (contacts.assign(order=contacts['priority'].map(ORDER))
            .sort_values(['order', 'calls'], ascending=[True, False])
            .round(1).to_dict('records'))

    return render_template('results.html', rows=rows, total_calls=len(calls),
                           counts=contacts['priority'].value_counts().to_dict(),
                           agreement=agreement, low_hours=low_hours,
                           is_sample=is_sample)


# Default model for "single contact" mode, trained on synthetic contacts
rng = np.random.default_rng(42)
n = 80
synthetic = pd.DataFrame({
    'calls': rng.integers(1, 40, n),
    'avg_duration': rng.uniform(0.2, 15, n).round(1),
    'avg_hour': rng.uniform(8, 23, n).round(1),
    'answered_ratio': rng.uniform(0.2, 1, n).round(2),
})
default_scaler, default_knn, _ = build_model(synthetic)


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/sample')
def sample_view():
    return run_analysis(generate_sample_df(), is_sample=True)


@app.route('/sample.csv')
def sample_csv():
    csv = generate_sample_df().to_csv(index=False)
    return Response(csv, mimetype='text/csv',
                    headers={'Content-Disposition': 'attachment; filename=sample_call_log.csv'})


@app.route('/upload', methods=['POST'])
def upload():
    file = request.files.get('file')
    if not file or not file.filename.lower().endswith('.csv'):
        return render_template('index.html', error='Please upload a .csv file.')
    try:
        df = pd.read_csv(file, encoding_errors='replace')
        return run_analysis(df)
    except Exception as e:
        return render_template('index.html', error=f'Could not read that file: {e}')


@app.route('/predict', methods=['POST'])
def predict():
    try:
        vals = [float(request.form['calls']),
                float(request.form['avg_duration']),
                float(request.form['avg_hour']),
                float(request.form['answered']) / 100]
    except (KeyError, ValueError):
        return render_template('index.html', error='Please fill in every field with numbers.')
    X = default_scaler.transform(pd.DataFrame([vals], columns=FEATURES))
    return render_template('index.html', result=default_knn.predict(X)[0])
@app.route('/notifications')
def notif_sample():
    return render_template('notifications.html', r=analyse(generate_sample()), is_sample=True)


@app.route('/notifications/sample.csv')
def notif_csv():
    csv = generate_sample().to_csv(index=False)
    return Response(csv, mimetype='text/csv',
                    headers={'Content-Disposition': 'attachment; filename=sample_notifications.csv'})


@app.route('/notifications/upload', methods=['POST'])
def notif_upload():
    file = request.files.get('file')
    if not file or not file.filename.lower().endswith('.csv'):
        return render_template('index.html', error='Please upload a .csv file.')
    try:
        raw = pd.read_csv(file, encoding_errors='replace')
        return render_template('notifications.html', r=analyse(load_upload(raw)), is_sample=False)
    except Exception as e:
        return render_template('index.html', error=f'Could not read that file: {e}')

if __name__ == '__main__':
    app.run(debug=True, port=5001)