"""Run traditional maintenance baselines on the original Mamba test split."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
                             classification_report, f1_score, roc_auc_score)
from sklearn.model_selection import ParameterGrid, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits
import torch

from advanced_maintenance_prediction import (build_model, create_future_activity_labels,
                                             create_sequence_matrix, load_monthly_activity,
                                             make_month_range, _predict_probabilities)


ROOT = Path(__file__).resolve().parents[1]
SEED = 42
FEATURES = (
    'push_events', 'issues_opened', 'issues_closed', 'prs_opened', 'prs_closed',
    'prs_merged', 'issue_comments', 'pr_review_comments', 'releases_published',
    'watch_started', 'active_contributors_count', 'days_since_most_recent_release',
)
HISTORY = ('2023_12', '2025_07')
FUTURE = ('2025_08', '2025_11')
PUBLISHED_MAMBA = (0.8990, 0.9015)
TREE_MODELS = {
    'Random Forest': (
        RandomForestClassifier,
        {'n_estimators': [100, 200], 'max_depth': [None, 12], 'min_samples_leaf': [1, 5]},
    ),
    'Gradient Boosting': (
        GradientBoostingClassifier,
        {'n_estimators': [100, 200], 'max_depth': [2, 3], 'learning_rate': [0.05, 0.1]},
    ),
}


def reconstruct_data(monthly_dir):
    history = make_month_range(*HISTORY)
    future = make_month_range(*FUTURE)
    activity, months = load_monthly_activity(monthly_dir, start_month=history[0], end_month=future[-1])
    if months != history + future:
        raise ValueError('The original 24 monthly files are required.')
    # The release-recency feature falls back to last_release_at in the legacy files.
    sequences, repositories = create_sequence_matrix(activity, history, FEATURES)
    labels = create_future_activity_labels(activity, future)
    y = np.array([labels[repo] for repo in repositories])
    development, test = train_test_split(np.arange(y.size), test_size=0.2,
                                         stratify=y, random_state=SEED)
    train, validation = train_test_split(development, test_size=0.2,
                                         stratify=y[development], random_state=SEED)
    return sequences, repositories, y, development, train, validation, test


def scores(y, probabilities):
    if not (np.isfinite(probabilities).all() and ((0 <= probabilities) & (probabilities <= 1)).all()):
        raise ValueError('Expected finite probabilities in [0, 1].')
    labels = probabilities >= 0.5
    return {
        'roc_auc': roc_auc_score(y, probabilities),
        'average_precision': average_precision_score(y, probabilities, pos_label=1),
        'active_f1': f1_score(y, labels, pos_label=1, zero_division=0),
        'weighted_f1': f1_score(y, labels, average='weighted', zero_division=0),
        'accuracy': accuracy_score(y, labels),
    }


def replay_mamba(checkpoint_dir, sequences, y, development, test):
    n_features = sequences.shape[-1]
    development_history = sequences[development].reshape(-1, n_features).astype(np.float64)
    scaler = MinMaxScaler().fit(development_history)
    test_history = sequences[test].astype(np.float64)
    scaled = scaler.transform(test_history.reshape(-1, n_features)).reshape(test_history.shape)
    model = build_model('Mamba', n_features)
    model.load_state_dict(torch.load(checkpoint_dir / 'Mamba_model.pt',
                                     map_location='cpu', weights_only=True))
    probability = _predict_probabilities(model, scaled, torch.device('cpu'))
    result = scores(y[test], probability)
    actual = classification_report(y[test], probability >= 0.5, labels=[0, 1],
                                   target_names=['Inactive', 'Active'], output_dict=True)
    original = pd.read_csv(checkpoint_dir / 'Mamba_classification_report.csv', index_col=0)
    actual_table = pd.DataFrame(actual).transpose().loc[original.index, original.columns]
    report_matches = bool(np.allclose(original, actual_table, atol=1e-12, rtol=0))
    auc_matches = tuple(round(result[key], 4) for key in ('roc_auc', 'average_precision')) == PUBLISHED_MAMBA
    print(f'Mamba replay: {result}; classification report matches: {report_matches}', flush=True)
    if not (report_matches and auc_matches):
        raise ValueError('The historical Mamba classification report and AUCs did not both reproduce.')
    return probability, {'classification_report_matches': report_matches, 'published_aucs_match': auc_matches}


def positive_probability(model, X):
    positive_column, = np.flatnonzero(model.classes_ == 1)
    return model.predict_proba(X)[:, positive_column]


def fit_linear_family(name, X_train, y_train, X_val, y_val):
    results = []
    for scaled in (False, True):
        variant = 'StandardScaler' if scaled else 'Unscaled'
        print(f'Fitting {name} ({variant})', flush=True)
        estimator = LogisticRegression(max_iter=2000) if name == 'Logistic Regression' else SVC(cache_size=768)
        model = make_pipeline(StandardScaler(), estimator) if scaled else estimator
        model.fit(X_train, y_train)
        if name == 'SVM (RBF)':
            # Calibrate the fixed decision function with independent validation rows.
            model = CalibratedClassifierCV(model, method='sigmoid', cv='prefit').fit(X_val, y_val)
        iterations = int(estimator.n_iter_[0])
        results.append((name, variant, model, {'iterations': iterations}))
        print(f'Finished {name} ({variant})', flush=True)
    return results, []


def fit_tree_family(name, X_train, y_train, X_val, y_val):
    estimator, grid = TREE_MODELS[name]
    settings = {'random_state': SEED}
    if name == 'Random Forest':
        settings['n_jobs'] = 4
    default_params = {key: estimator().get_params()[key] for key in grid}
    candidates = [default_params] + [p for p in ParameterGrid(grid) if p != default_params]
    default = None
    best = None
    best_key = (-np.inf, -np.inf)
    validation_scores = []
    for params in candidates:
        print(f'Fitting {name}: {params}', flush=True)
        model = estimator(**settings, **params).fit(X_train, y_train)
        result = scores(y_val, positive_probability(model, X_val))
        key = (result['roc_auc'], result['average_precision'])
        if params == default_params:
            default = (name, 'Default', model, params)
        if key > best_key:
            best = (name, 'Tuned', model, params)
            best_key = key
        validation_scores.append({'model': name, 'parameters': json.dumps(params),
                                  'is_default': params == default_params, **result})
        print(f'{name} validation ROC-AUC: {result["roc_auc"]:.6f}', flush=True)
    for row in validation_scores:
        row['selected'] = json.loads(row['parameters']) == best[3]
    return [default, best], validation_scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--monthly-dir', type=Path, default=ROOT / 'data' / 'monthly')
    parser.add_argument('--checkpoint-dir', type=Path, default=ROOT / 'result' / 'advanced_prediction_20260508_200416')
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)

    torch.set_num_threads(2)
    sequences, repos, y, development, train, val, test = reconstruct_data(args.monthly_dir)
    split = np.full(y.size, 'test', dtype=object)
    split[train] = 'train'
    split[val] = 'validation'
    split_manifest = pd.DataFrame({'repository': repos, 'split': split, 'actual_label': y})
    print(split_manifest.groupby(['split', 'actual_label']).size().to_string(), flush=True)
    mamba, audit = replay_mamba(args.checkpoint_dir, sequences, y, development, test)
    split_manifest.to_csv(args.output_dir / 'repository_split.csv', index=False)
    predictions = split_manifest.iloc[test][['repository', 'actual_label']].copy()
    predictions['Mamba | Historical checkpoint'] = mamba
    predictions.to_csv(args.output_dir / 'test_probabilities.csv', index=False)
    comparison = [{'model': 'Mamba', 'configuration': 'Historical checkpoint',
                   'parameters': '{}', **scores(y[test], mamba)}]
    metadata = {
        'historical_months_inclusive': HISTORY, 'label_months_inclusive': FUTURE,
        'features_per_month': FEATURES, 'seed': SEED, 'split_counts': split_manifest['split'].value_counts().to_dict(),
        'test_positive_count': int(y[test].sum()), 'positive_label': 1,
        'positive_definition': 'Any future push, opened issue, opened or merged PR, or active contributor',
        'positive_probability': 'Mamba sigmoid; scikit-learn predict_proba column with classes_ == 1',
        'pr_auc_definition': 'average_precision_score with pos_label=1',
        'checkpoint': str(args.checkpoint_dir), 'mamba_replay': audit,
        'baseline_feature_representation': 'Flatten the 20 x 12 historical input tensor in chronological order',
        'scaling': 'StandardScaler fit on training repositories only for the standardized baselines',
        'svm_probability': 'Sigmoid calibration of the fixed decision function with validation repositories',
        'tree_selection': 'Highest validation ROC-AUC with average precision as tiebreaker',
        'refit_after_selection': False, 'sklearn_version': sklearn.__version__, 'torch_version': torch.__version__,
    }
    (args.output_dir / 'run_metadata.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')

    X = sequences.reshape(y.size, -1)
    fit_inputs = (X[train], y[train], X[val], y[val])
    jobs = [('Logistic Regression', fit_linear_family), ('SVM (RBF)', fit_linear_family)]
    jobs.extend((name, fit_tree_family) for name in TREE_MODELS)
    grid_scores = []
    with threadpool_limits(limits=2, user_api='blas'), ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(fit, name, *fit_inputs) for name, fit in jobs]
        for future in futures:
            models, validation_scores = future.result()
            grid_scores.extend(validation_scores)
            for name, variant, model, params in models:
                probability = positive_probability(model, X[test])
                predictions[f'{name} | {variant}'] = probability
                comparison.append({'model': name, 'configuration': variant,
                                   'parameters': json.dumps(params), **scores(y[test], probability)})

    pd.DataFrame(grid_scores).to_csv(args.output_dir / 'validation_grid.csv', index=False)
    predictions.to_csv(args.output_dir / 'test_probabilities.csv', index=False)
    summary = pd.DataFrame(comparison)
    summary.to_csv(args.output_dir / 'test_metrics.csv', index=False)
    print(summary.drop(columns='parameters').to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
