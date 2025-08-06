import io
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV, GroupKFold
from sklearn.metrics import (
    classification_report, confusion_matrix, average_precision_score,
    precision_recall_curve, roc_auc_score
)
from sklearn.calibration import calibration_curve, CalibratedClassifierCV

# -----------------------------
# Feature engineering
# -----------------------------
def make_features(df, win=3):
    """
    Input df with columns: Year, GDP, CPI, HH Consumption, Capital Formation, Crisis
    Returns engineered features; drops rows with NaNs from rolling/lagging.
    """
    d = df.sort_values('Year').copy()

    # First differences
    for col in ['GDP','CPI','HH Consumption','Capital Formation']:
        d[f'{col}_delta'] = d[col].diff()

    # Rolling mean/volatility and standardized deviations
    for col in ['GDP','CPI']:
        d[f'{col}_ma{win}']  = d[col].rolling(win).mean()
        d[f'{col}_std{win}'] = d[col].rolling(win).std()
        d[f'{col}_z{win}']   = (d[col] - d[f'{col}_ma{win}']) / d[f'{col}_std{win}']

    # Simple stress indicators
    d['GDP_under0']   = (d['GDP'] < 0).astype(int)
    d['Joint_stress'] = ((d['GDP'] < d[f'GDP_ma{win}']) & (d[f'CPI_z{win}'] > 0)).astype(int)

    # Lags (1 year) for key signals
    for col in ['GDP','CPI','GDP_delta','CPI_delta',f'GDP_z{win}',f'CPI_z{win}']:
        if col in d.columns:
            d[f'{col}_lag1'] = d[col].shift(1)

    d = d.dropna().reset_index(drop=True)
    return d

def add_interactions(df, win=3):
    d = df.copy()
    pairs = [
        ('GDP','CPI'),
        ('GDP_delta','CPI_delta'),
        (f'GDP_z{win}', f'CPI_z{win}'),
        (f'GDP_z{win}_lag1', f'CPI_z{win}_lag1')
    ]
    for a,b in pairs:
        if a in d.columns and b in d.columns:
            d[f'{a}__x__{b}'] = d[a] * d[b]
    if f'GDP_z{win}' in d.columns and f'CPI_z{win}' in d.columns:
        d['Stress_combo'] = np.clip(d[f'GDP_z{win}'], -3, 3) + np.clip(d[f'CPI_z{win}'], -3, 3)
    return d

BASE_FEATURES = [
    'GDP','CPI','HH Consumption','Capital Formation',
    'GDP_delta','CPI_delta',
    'GDP_ma3','CPI_ma3','GDP_std3','CPI_std3','GDP_z3','CPI_z3',
    'GDP_under0','Joint_stress',
    'GDP_lag1','CPI_lag1','GDP_delta_lag1','CPI_delta_lag1','GDP_z3_lag1','CPI_z3_lag1'
]

# -----------------------------
# Modeling helpers
# -----------------------------
def fit_logit_cv(X, y, C_grid, class_weight, random_state=0):
    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('clf', LogisticRegression(
            class_weight=class_weight,
            penalty='l1', solver='liblinear',
            max_iter=3000, random_state=random_state
        ))
    ])
    tscv = TimeSeriesSplit(n_splits=min(5, max(2, len(y)//6)))
    gcv = GridSearchCV(pipe, {'clf__C':C_grid}, cv=tscv, scoring='average_precision')
    gcv.fit(X, y)
    return gcv.best_estimator_, gcv.best_params_, gcv

def choose_threshold_by_fbeta(model, X, y, beta=2.0):
    probs = model.predict_proba(X)[:,1]
    prec, rec, thr = precision_recall_curve(y, probs)
    fbeta = (1+beta**2)*(prec*rec)/(beta**2*prec + rec + 1e-12)
    t_star = thr[np.argmax(fbeta)] if len(thr)>0 else 0.5
    return float(t_star), (prec, rec, thr, fbeta)

def align_features(train_df, test_df, drop_cols=('Year','Crisis','Country')):
    cols = [c for c in train_df.columns if c not in drop_cols]
    cols = [c for c in cols if c in test_df.columns]
    return cols

def calibration_plot(model, X_te, y_te, title):
    prob = model.predict_proba(X_te)[:,1]
    frac_pos, mean_pred = calibration_curve(y_te, prob, n_bins=min(5, max(3, y_te.sum() + 2)), strategy='quantile')
    fig, ax = plt.subplots(figsize=(4.5,4))
    ax.plot([0,1],[0,1], linestyle='--')
    ax.plot(mean_pred, frac_pos, marker='o')
    ax.set_xlabel('Predicted probability'); ax.set_ylabel('Observed frequency')
    ax.set_title(title); fig.tight_layout()
    return fig

def pr_curve_plot(prec, rec, title):
    fig, ax = plt.subplots(figsize=(4.5,4))
    ax.plot(rec, prec)
    ax.set_xlabel('Recall'); ax.set_ylabel('Precision'); ax.set_title(title)
    ax.grid(True, linestyle=':', linewidth=0.5)
    fig.tight_layout()
    return fig

def confusion_matrix_plot(cm, labels=('No crisis','Crisis'), title='Confusion Matrix'):
    fig, ax = plt.subplots(figsize=(4.5,4))
    im = ax.imshow(cm, vmin=0, vmax=cm.max() if cm.max()>0 else 1)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i,j]), ha='center', va='center', color='white' if cm[i,j]>cm.max()/2 else 'black')
    ax.set_xticks([0,1]); ax.set_yticks([0,1])
    ax.set_xticklabels(['Pred 0','Pred 1']); ax.set_yticklabels(['True 0','True 1'])
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return fig

def prob_timeline_plot(df, prob_col='Prob', title='Crisis probability over time'):
    fig, ax = plt.subplots(figsize=(8,3))
    ax.plot(df['Year'], df[prob_col], marker='o')
    ax.set_ylim(0, 1)
    for y in df.loc[df['Crisis']==1, 'Year']:
        ax.axvspan(y-0.5, y+0.5, color='red', alpha=0.15)
    ax.set_title(title); ax.set_ylabel('Probability'); ax.set_xlabel('Year')
    fig.tight_layout()
    return fig

# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="Crisis Modeling Dashboard", layout="wide")
st.title("Crisis Modeling Dashboard")

st.sidebar.header("1) Upload country CSVs")
uploads = st.sidebar.file_uploader(
    "Upload one or more CSVs (same schema for each country)",
    accept_multiple_files=True, type=['csv']
)

country_dfs = {}
if uploads:
    for f in uploads:
        name = f.name.rsplit('.',1)[0]
        df = pd.read_csv(f)
        # basic validation
        expected = {'Year','GDP','CPI','HH Consumption','Capital Formation','Crisis'}
        missing = expected - set(df.columns)
        if missing:
            st.error(f"File {f.name} is missing columns: {missing}")
        else:
            country_dfs[name] = df

if not country_dfs:
    st.info("Upload at least two CSVs to enable Train→Test; upload ≥3 for LOCO.")
    st.stop()

st.sidebar.header("2) Settings")
win = st.sidebar.number_input("Rolling window (years) for z/mean/vol", min_value=2, max_value=5, value=3, step=1)
use_interactions = st.sidebar.checkbox("Add interaction features (GDP×CPI etc.)", value=True)
class_weight = st.sidebar.selectbox("Class weight", options=['balanced','none'], index=0)
C_grid = st.sidebar.text_input("C grid (comma-separated)", value="0.05,0.1,0.3,1.0")
C_grid = [float(x.strip()) for x in C_grid.split(",") if x.strip()]
beta = st.sidebar.slider("F-beta for threshold tuning (higher = more recall)", min_value=1.0, max_value=4.0, value=2.0, step=0.5)

mode = st.sidebar.radio("Mode", options=['Train→Test (pick countries)', 'LOCO (leave-one-country-out)'])

# Precompute engineered features per country
engineered = {}
for name, df in country_dfs.items():
    d = make_features(df, win=win)
    if use_interactions:
        d = add_interactions(d, win=win)
    d['Country'] = name
    engineered[name] = d

# Feature set intersection across all (to keep things aligned)
drop_cols = {'Year','Crisis','Country'}
all_cols = set.intersection(*(set(v.columns) for v in engineered.values()))
feature_cols_all = sorted([c for c in all_cols if c not in drop_cols])

# -----------------------------
# Mode: Train → Test
# -----------------------------
if mode == 'Train→Test (pick countries)':
    if len(engineered) < 2:
        st.warning("Upload at least two countries to use this mode.")
        st.stop()

    c1, c2 = st.columns(2)
    with c1:
        train_country = st.selectbox("Train on", options=list(engineered.keys()))
    with c2:
        test_country = st.selectbox("Test on", options=[k for k in engineered.keys() if k != train_country])

    tr = engineered[train_country].copy()
    te = engineered[test_country].copy()
    feature_cols = sorted([c for c in feature_cols_all if (c in tr.columns and c in te.columns)])

    st.subheader(f"Training on **{train_country}**, testing on **{test_country}**")
    st.caption(f"Using {len(feature_cols)} features")

    X_tr, y_tr = tr[feature_cols], tr['Crisis']
    X_te, y_te = te[feature_cols], te['Crisis']

    cw = 'balanced' if class_weight=='balanced' else None
    model, best_params, gcv = fit_logit_cv(X_tr, y_tr, C_grid=C_grid, class_weight=cw)
    t_star, (prec, rec, thr, fbeta_vals) = choose_threshold_by_fbeta(model, X_tr, y_tr, beta=beta)

    # Train-set diagnostics
    colA, colB, colC = st.columns(3)
    with colA:
        st.metric("Best C", list(best_params.values())[0])
    with colB:
        st.metric("Chosen threshold", f"{t_star:.3f}")
    with colC:
        st.metric("Train PR-AUC", f"{average_precision_score(y_tr, model.predict_proba(X_tr)[:,1]):.4f}")

    st.pyplot(pr_curve_plot(prec, rec, "Train PR curve"))

    # Test-set evaluation
    probs_te = model.predict_proba(X_te)[:,1]
    y_hat = (probs_te >= t_star).astype(int)
    cm = confusion_matrix(y_te, y_hat)
    st.pyplot(confusion_matrix_plot(cm, title="Test Confusion Matrix"))
    st.text(classification_report(y_te, y_hat, digits=4))
    st.metric("Test PR-AUC", f"{average_precision_score(y_te, probs_te):.4f}")
    try:
        st.metric("Test ROC-AUC", f"{roc_auc_score(y_te, probs_te):.4f}")
    except Exception:
        pass

    # Probability timeline + top years
    out = te[['Year','Crisis']].copy()
    out['Prob'] = probs_te
    out['Pred'] = y_hat
    st.pyplot(prob_timeline_plot(out, 'Prob', f"{test_country}: probability over time"))
    st.dataframe(out.sort_values('Prob', ascending=False).head(12))

    # Coefficients
    clf = model.named_steps['clf']
    coef_series = pd.Series(clf.coef_.ravel(), index=feature_cols).sort_values(key=np.abs, ascending=False)
    st.subheader("Top coefficients (absolute)")
    st.dataframe(pd.DataFrame({
        'feature': coef_series.index,
        'weight': coef_series.values
    }).head(20))

    # Calibration
    st.pyplot(calibration_plot(model, X_te, y_te, f"{test_country}: calibration"))

    # Threshold sweep on the test set using train-derived thresholds
    st.subheader("Threshold sensitivity (test set)")
    extra = [0.40, 0.45, 0.50, 0.55]
    unique_thr = []
    # Add F-betas around selected beta
    for b in [beta-0.5, beta, beta+0.5]:
        if b >= 1.0:
            t_b, _ = choose_threshold_by_fbeta(model, X_tr, y_tr, beta=b)
            unique_thr.append((f"F{b:.1f}", t_b))
    for t in extra:
        unique_thr.append((f"fixed {t:.2f}", t))
    # Deduplicate by value
    seen = set(); thr_rows = []
    for name, t in unique_thr:
        if round(t,3) in seen: 
            continue
        seen.add(round(t,3))
        y_hat_t = (probs_te >= t).astype(int)
        cm_t = confusion_matrix(y_te, y_hat_t)
        prec_t = (cm_t[1,1] / (cm_t[0,1] + cm_t[1,1])) if (cm_t[0,1] + cm_t[1,1]) > 0 else 0.0
        rec_t  = (cm_t[1,1] / (cm_t[1,0] + cm_t[1,1])) if (cm_t[1,0] + cm_t[1,1]) > 0 else 0.0
        thr_rows.append({
            'name': name, 'threshold': round(t,3),
            'precision_1': round(prec_t,4), 'recall_1': round(rec_t,4),
            'TP': int(cm_t[1,1]), 'FP': int(cm_t[0,1]), 'FN': int(cm_t[1,0]), 'TN': int(cm_t[0,0])
        })
    st.dataframe(pd.DataFrame(thr_rows))

# -----------------------------
# Mode: LOCO
# -----------------------------
else:
    if len(engineered) < 3:
        st.warning("Upload at least three countries to run LOCO.")
        st.stop()

    names = list(engineered.keys())
    st.subheader("LOCO (leave-one-country-out) results")

    results_table = []
    for test_name in names:
        te_raw = engineered[test_name]
        tr_raw = pd.concat([engineered[k] for k in names if k != test_name], ignore_index=True)

        cols = align_features(tr_raw, te_raw)
        X_tr, y_tr = tr_raw[cols], tr_raw['Crisis']
        X_te, y_te = te_raw[cols], te_raw['Crisis']

        cw = 'balanced' if class_weight=='balanced' else None
        # CV grouped by country names inside the training pool
        gkf = GroupKFold(n_splits=min(3, tr_raw['Country'].nunique()))
        pipe = Pipeline([
            ('scaler', StandardScaler()),
            ('clf', LogisticRegression(
                class_weight=cw, penalty='l1', solver='liblinear',
                max_iter=3000, random_state=0))
        ])
        grid = {'clf__C': C_grid}
        # use groups for CV
        gcv = GridSearchCV(pipe, grid, cv=gkf.split(X_tr, y_tr, groups=tr_raw['Country']),
                           scoring='average_precision')
        gcv.fit(X_tr, y_tr)
        best = gcv.best_estimator_
        t_star, _ = choose_threshold_by_fbeta(best, X_tr, y_tr, beta=beta)

        probs_te = best.predict_proba(X_te)[:,1]
        y_hat = (probs_te >= t_star).astype(int)
        cm = confusion_matrix(y_te, y_hat)
        prauc = average_precision_score(y_te, probs_te)

        results_table.append({
            'Test country': test_name,
            'Best C': list(gcv.best_params_.values())[0],
            'Threshold': round(t_star,3),
            'PR-AUC': round(prauc,4),
            'TN': int(cm[0,0]), 'FP': int(cm[0,1]),
            'FN': int(cm[1,0]), 'TP': int(cm[1,1])
        })

        with st.expander(f"Details: {test_name}"):
            st.pyplot(confusion_matrix_plot(cm, title=f"{test_name} - Confusion Matrix"))
            st.text(classification_report(y_te, y_hat, digits=4))
            timeline = te_raw[['Year','Crisis']].copy()
            timeline['Prob'] = probs_te
            timeline['Pred'] = y_hat
            st.pyplot(prob_timeline_plot(timeline, 'Prob', f"{test_name}: probability over time"))
            # Coefs
            clf = best.named_steps['clf']
            coef_series = pd.Series(clf.coef_.ravel(), index=cols).sort_values(key=np.abs, ascending=False)
            st.write("Top 15 coefficients (absolute):")
            st.dataframe(pd.DataFrame({'feature': coef_series.index, 'weight': coef_series.values}).head(15))

    st.subheader("LOCO summary")
    st.dataframe(pd.DataFrame(results_table))
