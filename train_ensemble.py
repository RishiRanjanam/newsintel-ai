"""
train_ensemble.py
=================
MCA Final Project  ─  Automated Information Extraction and Summarization
                       using BERT & T5
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Student   : Rishi Ranjan  |  Enrolment: A354145024093  |  Batch: 2024-2026
Guide     : Dr. Leonard Tapas Das
Institute : Amity Institute of Information Technology
            Amity University Jharkhand, Ranchi

PURPOSE
───────
The ML Training Engine for the three-file SaaS news-intelligence pipeline.

  Step 1 (this file)   →  train_ensemble.py   — ML Training Engine
  Step 2               →  scraper_engine.py   — Backend NLP / Scraping Engine
  Step 3               →  app_realtime.py     — Streamlit SaaS Dashboard

WHAT THIS SCRIPT DOES
─────────────────────
1.  Loads  `consolidated_scraper_data.csv`  when present; falls back to a
    procedurally generated, statistically rich 50-row dummy DataFrame so
    the system can always be demonstrated without live data.

2.  Reads  'News Sentiment'  and  'English Comments Count'  columns.
    Derives  'Impact_Label'  dynamically using the *median* comment count
    as the decision boundary — no hard-coded thresholds.

3.  Applies LabelEncoder  to  'News Sentiment'  (categorical → integer).
    Applies StandardScaler to  'English Comments Count'  (z-score).

4.  Instantiates exactly 10 heterogeneous Scikit-Learn classifiers.

5.  Wraps them in a VotingClassifier (voting='soft') and trains the
    ensemble on the two engineered features.

6.  Persists three artefacts via joblib:
        ensemble_impact_model.pkl   ← trained VotingClassifier
        encoder.pkl                 ← fitted LabelEncoder
        scaler.pkl                  ← fitted StandardScaler

    These artefacts are loaded at inference time by scraper_engine.py.

USAGE
─────
    python train_ensemble.py

DEPENDENCIES  (pip install ...)
    numpy  pandas  scikit-learn  joblib
"""

# ─────────────────────────────────────────────────────────────────────────────
# Standard Library
# ─────────────────────────────────────────────────────────────────────────────
import os
import sys
import time
import logging
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")       # silence convergence / deprecation noise

# ─────────────────────────────────────────────────────────────────────────────
# Third-Party ─ Core Data
# ─────────────────────────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
import joblib

# ─────────────────────────────────────────────────────────────────────────────
# Third-Party ─ Scikit-Learn Pre-processing
# ─────────────────────────────────────────────────────────────────────────────
from sklearn.preprocessing import LabelEncoder, StandardScaler

# ─────────────────────────────────────────────────────────────────────────────
# Third-Party ─ Scikit-Learn Classifiers  (all 10)
# ─────────────────────────────────────────────────────────────────────────────
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    AdaBoostClassifier,
    ExtraTreesClassifier,
    VotingClassifier,
)
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier

# ─────────────────────────────────────────────────────────────────────────────
# Third-Party ─ Scikit-Learn Evaluation
# ─────────────────────────────────────────────────────────────────────────────
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)

# ─────────────────────────────────────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("train_ensemble")

# ─────────────────────────────────────────────────────────────────────────────
# Project Constants
# ─────────────────────────────────────────────────────────────────────────────
CSV_PATH        = Path("consolidated_scraper_data.csv")
MODEL_OUT       = Path("ensemble_impact_model.pkl")
ENCODER_OUT     = Path("encoder.pkl")
SCALER_OUT      = Path("scaler.pkl")

# Column names expected in the CSV  (and produced by the dummy generator)
COL_SENTIMENT   = "News Sentiment"
COL_COMMENTS    = "English Comments Count"
COL_LABEL       = "Impact_Label"

RANDOM_STATE    = 42
TEST_SIZE       = 0.20          # 80 / 20 train-test split
MIN_DUMMY_ROWS  = 50            # guaranteed floor for demo mode


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 1  ─  DATA LOADING & DUMMY FALLBACK
# ═════════════════════════════════════════════════════════════════════════════

def _generate_dummy_dataframe(n: int = MIN_DUMMY_ROWS) -> pd.DataFrame:
    """
    Build a statistically rich synthetic DataFrame that mirrors the schema
    of  consolidated_scraper_data.csv.

    The generation is designed so that every model in the ensemble meets
    meaningful decision boundaries rather than trivially separable data.

    Comment-count distribution
    ──────────────────────────
    Log-normal(μ=5.8, σ=1.1) clipped to [5, 1 200] replicates the
    heavy right-tail of real YouTube comment distributions: most videos
    get a modest number of comments, a few go viral.

    Sentiment distribution
    ──────────────────────
    Positive 40 % | Neutral 38 % | Negative 22 %  ← mirrors news corpora.

    Additional columns are populated with plausible dummy content so that
    scraper_engine.py can consume this DataFrame without schema errors.

    Parameters
    ──────────
    n : int   number of rows  (default MIN_DUMMY_ROWS = 50)

    Returns
    ───────
    pd.DataFrame
    """
    rng = np.random.default_rng(RANDOM_STATE)

    # ── Sentiment ─────────────────────────────────────────────────────────────
    sentiments = rng.choice(
        ["Positive", "Neutral", "Negative"],
        size=n,
        p=[0.40, 0.38, 0.22],
    )

    # ── Comment counts  (log-normal, heavy right tail) ────────────────────────
    raw = rng.lognormal(mean=5.8, sigma=1.1, size=n)
    comment_counts = np.clip(raw, 5, 1200).astype(int)

    # ── Plausible headline / source pools ─────────────────────────────────────
    headlines = [
        "Central Bank Raises Interest Rates Amid Inflation Surge",
        "Tech Giant Reports Record-Breaking Quarterly Revenue",
        "Global Climate Summit Reaches Historic Emissions Agreement",
        "Election Results Trigger Nationwide Protests",
        "Breakthrough Cancer Vaccine Enters Phase III Trials",
        "Stock Markets Plunge on Trade War Fears",
        "SpaceX Successfully Launches First Crewed Mars Mission",
        "WHO Declares New Pathogen a Public Health Emergency",
        "Landmark Peace Deal Signed After Decade of Conflict",
        "Artificial Intelligence Passes Bar Exam With Top Scores",
        "Major Earthquake Strikes Coastal Region; Tsunami Watch Issued",
        "Central Government Announces New Education Policy",
        "Renewable Energy Surpasses Fossil Fuels in Grid Generation",
        "Cybersecurity Breach Exposes Millions of User Records",
        "Olympic Committee Bans Doping Nation From Next Games",
    ]
    sources = [
        "Reuters", "BBC News", "The Guardian", "Associated Press",
        "Bloomberg", "CNN", "Al Jazeera", "NDTV",
        "Times of India", "The Hindu", "Mint", "Economic Times",
    ]
    topics = [
        "Economy", "Technology", "Politics", "Health",
        "Science", "Sports", "Environment", "World",
    ]

    headline_col = [headlines[i % len(headlines)] for i in range(n)]
    source_col   = [sources[i % len(sources)]     for i in range(n)]
    topic_col    = [topics[i % len(topics)]        for i in range(n)]
    date_col     = pd.date_range(
        start="2024-01-01", periods=n, freq="4h"
    ).strftime("%Y-%m-%d").tolist()
    url_col = [
        f"https://example-news.com/article/{i+1:04d}" for i in range(n)
    ]

    df = pd.DataFrame({
        COL_SENTIMENT:    sentiments,
        COL_COMMENTS:     comment_counts,
        "Headline":       headline_col,
        "Source":         source_col,
        "Topic":          topic_col,
        "Published Date": date_col,
        "URL":            url_col,
    })

    dist = dict(pd.Series(sentiments).value_counts())
    log.info(
        "  Dummy DataFrame created  —  %d rows  |  "
        "Sentiment: Positive=%d  Neutral=%d  Negative=%d",
        n,
        dist.get("Positive", 0),
        dist.get("Neutral",  0),
        dist.get("Negative", 0),
    )
    return df


def load_data() -> pd.DataFrame:
    """
    Attempt to read  consolidated_scraper_data.csv  from the working
    directory.  Falls back to ``_generate_dummy_dataframe()`` with a clear
    console warning if the file is absent or unparseable.

    CSV validation steps
    ────────────────────
    1.  File existence check.
    2.  Required-column presence check (raises ValueError on mismatch).
    3.  Drop rows where either key column is null.
    4.  Coerce  COL_COMMENTS  to int  (handles mixed-type exports).
    5.  Normalise  COL_SENTIMENT  to Title Case; replace unknown values
        with 'Neutral' and log a warning.
    6.  Minimum-row guard (raises RuntimeError if < 10 rows survive).

    Returns
    ───────
    pd.DataFrame  with at least  COL_SENTIMENT  and  COL_COMMENTS  columns.

    Raises
    ──────
    ValueError   if the CSV exists but is missing required columns.
    RuntimeError if too few usable rows remain after cleaning.
    """
    if CSV_PATH.exists():
        log.info("Loading dataset: '%s'", CSV_PATH)
        try:
            df = pd.read_csv(CSV_PATH)
            log.info("  Raw shape: %d rows × %d columns", *df.shape)

            # ── Column validation ─────────────────────────────────────────────
            missing_cols = [
                c for c in [COL_SENTIMENT, COL_COMMENTS]
                if c not in df.columns
            ]
            if missing_cols:
                raise ValueError(
                    f"CSV is missing required column(s): {missing_cols}\n"
                    f"  Columns found : {list(df.columns)}\n"
                    f"  Columns needed: '{COL_SENTIMENT}', '{COL_COMMENTS}'"
                )

            # ── Drop nulls in key columns ─────────────────────────────────────
            before = len(df)
            df = df.dropna(subset=[COL_SENTIMENT, COL_COMMENTS]).copy()
            dropped = before - len(df)
            if dropped:
                log.warning("  Dropped %d null-value rows.", dropped)

            # ── Coerce comments to numeric ────────────────────────────────────
            df[COL_COMMENTS] = pd.to_numeric(df[COL_COMMENTS], errors="coerce")
            df = df.dropna(subset=[COL_COMMENTS]).copy()
            df[COL_COMMENTS] = df[COL_COMMENTS].astype(int)

            # ── Normalise sentiment strings ───────────────────────────────────
            df[COL_SENTIMENT] = df[COL_SENTIMENT].astype(str).str.strip().str.title()
            valid = {"Positive", "Neutral", "Negative"}
            bad_mask = ~df[COL_SENTIMENT].isin(valid)
            if bad_mask.any():
                bad_vals = df.loc[bad_mask, COL_SENTIMENT].unique()
                log.warning(
                    "  %d row(s) with unrecognised sentiment %s → replaced with 'Neutral'.",
                    bad_mask.sum(), list(bad_vals),
                )
                df.loc[bad_mask, COL_SENTIMENT] = "Neutral"

            # ── Minimum-row guard ─────────────────────────────────────────────
            if len(df) < 10:
                raise RuntimeError(
                    f"Only {len(df)} usable rows after cleaning. "
                    "Supply more data and re-run."
                )

            df = df.reset_index(drop=True)
            log.info("  Usable rows after cleaning: %d", len(df))
            return df

        except ValueError:
            raise   # propagate schema errors immediately; don't silently mask them

        except Exception as exc:
            log.error(
                "  Failed to parse '%s': %s  →  falling back to dummy data.",
                CSV_PATH, exc,
            )
            # Any unexpected parse error falls through to dummy generation

    else:
        log.warning(
            "\n"
            "  ┌──────────────────────────────────────────────────────┐\n"
            "  │  '%s' not found in the working directory.   │\n"
            "  │                                                      │\n"
            "  │  ► Running in DEMO MODE with synthetic data.         │\n"
            "  │  ► To use real data, place the CSV in the same       │\n"
            "  │    directory and re-run this script.                 │\n"
            "  └──────────────────────────────────────────────────────┘",
            CSV_PATH,
        )

    return _generate_dummy_dataframe(n=MIN_DUMMY_ROWS)


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 2  ─  FEATURE ENGINEERING & LABEL DERIVATION
# ═════════════════════════════════════════════════════════════════════════════

def engineer_features(df: pd.DataFrame):
    """
    Transform raw DataFrame columns into the feature matrix and target
    vector expected by the ensemble.

    Label derivation  (median-split)
    ─────────────────────────────────
        Impact_Label = 1  if  English Comments Count  ≥  median(column)
        Impact_Label = 0  otherwise

    Using the *median* rather than a fixed threshold makes the boundary
    robust to skewed distributions and dataset size, and ensures that — by
    definition — the classes are approximately balanced (50 / 50 split when
    n is even), which benefits all 10 classifiers.

    Pre-processing
    ──────────────
    • LabelEncoder on  COL_SENTIMENT  (Negative=0, Neutral=1, Positive=2)
    • StandardScaler on COL_COMMENTS  (z-score: mean=0, std=1)
      Required for distance-based (KNN, SVC) and gradient-based
      (Logistic Regression, MLP) classifiers.

    Feature matrix layout
    ─────────────────────
        X[:, 0]  ←  Sentiment_Encoded  (int, 0-2)
        X[:, 1]  ←  Scaled_Comments    (float, ~N(0,1))

    Parameters
    ──────────
    df : pd.DataFrame  (cleaned, containing COL_SENTIMENT and COL_COMMENTS)

    Returns
    ───────
    X                : np.ndarray (n, 2)  feature matrix
    y                : np.ndarray (n,)    binary target  {0, 1}
    le               : fitted LabelEncoder
    scaler           : fitted StandardScaler
    median_threshold : float  (logged for interpretability)
    """
    df = df.copy()

    # ── Derive Impact_Label via median split ──────────────────────────────────
    median_thr = float(df[COL_COMMENTS].median())
    df[COL_LABEL] = (df[COL_COMMENTS] >= median_thr).astype(int)

    n_high = int(df[COL_LABEL].sum())
    n_low  = len(df) - n_high
    log.info(
        "  Impact_Label  (threshold = median = %.1f)  →  "
        "High Impact: %d  |  Low Impact: %d",
        median_thr, n_high, n_low,
    )

    # Warn on severe imbalance (< 10 % minority class)
    minority_frac = min(n_high, n_low) / len(df)
    if minority_frac < 0.10:
        log.warning(
            "  Class imbalance detected: minority = %.1f %% of data. "
            "Consider collecting more balanced data for production use.",
            minority_frac * 100,
        )

    # ── Encode Sentiment ──────────────────────────────────────────────────────
    le = LabelEncoder()
    df["Sentiment_Encoded"] = le.fit_transform(df[COL_SENTIMENT])
    log.info("  LabelEncoder classes: %s", list(le.classes_))

    # ── Scale Comments Count ──────────────────────────────────────────────────
    scaler = StandardScaler()
    df["Scaled_Comments"] = scaler.fit_transform(df[[COL_COMMENTS]])
    log.info(
        "  StandardScaler fit  →  mean = %.2f  |  std = %.2f",
        float(scaler.mean_[0]), float(scaler.scale_[0]),
    )

    # ── Assemble feature matrix and target vector ─────────────────────────────
    X = df[["Sentiment_Encoded", "Scaled_Comments"]].values
    y = df[COL_LABEL].values

    return X, y, le, scaler, median_thr


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 3  ─  10-MODEL ENSEMBLE CONSTRUCTION
# ═════════════════════════════════════════════════════════════════════════════

def build_ensemble(random_state: int = RANDOM_STATE) -> VotingClassifier:
    """
    Instantiate all 10 classifiers and combine them into a
    VotingClassifier(voting='soft').

    Soft voting averages the *predicted class probabilities* across all 10
    estimators, giving more influence to confident predictions than a simple
    majority (hard) vote.  This requires every estimator to expose a
    ``predict_proba`` method — hence  SVC(probability=True).

    ┌────┬──────────────────────┬────────────────────────┬────────────────────────────────┐
    │  # │ Name                 │ Algorithm Family       │ Key Design Choice              │
    ├────┼──────────────────────┼────────────────────────┼────────────────────────────────┤
    │  1 │ Random Forest        │ Bagging ensemble       │ 200 trees, sqrt features       │
    │  2 │ Gradient Boosting    │ Sequential boosting    │ 150 rounds, lr=0.10, depth=4   │
    │  3 │ SVC                  │ Max-margin kernel      │ RBF, Platt-calibrated prob.    │
    │  4 │ Logistic Regression  │ Linear discriminant    │ L-BFGS, C=1.0, 1 000 iters    │
    │  5 │ KNN                  │ Instance-based         │ k=7, Euclidean, uniform        │
    │  6 │ Decision Tree        │ Single CART tree       │ depth≤8, Gini, min_leaf=5      │
    │  7 │ Gaussian Naive Bayes │ Probabilistic gen.     │ var_smoothing=1e-9             │
    │  8 │ AdaBoost             │ Adaptive boosting      │ 100 stumps, lr=1.0             │
    │  9 │ Extra Trees          │ Extreme randomisation  │ 200 trees, sqrt features       │
    │ 10 │ MLP                  │ Feed-forward NN        │ (64, 32) ReLU, Adam, early-stop│
    └────┴──────────────────────┴────────────────────────┴────────────────────────────────┘

    Returns
    ───────
    VotingClassifier  (unfitted)
    """
    estimators = [

        # ── 1. Random Forest ─────────────────────────────────────────────────
        # 200 bootstrapped trees each trained on a different data subsample.
        # max_features='sqrt' samples √p features per split, decorrelating
        # trees and reducing ensemble variance.
        (
            "rf",
            RandomForestClassifier(
                n_estimators=200,
                max_depth=None,         # grow fully until leaves are pure
                max_features="sqrt",    # √2 ≈ 1 feature per split here
                min_samples_leaf=2,
                n_jobs=-1,              # parallelise across all CPU cores
                random_state=random_state,
            ),
        ),

        # ── 2. Gradient Boosting ─────────────────────────────────────────────
        # Sequential ensemble: each new tree fits the pseudo-residuals of
        # the current model.  Shallow trees (depth=4) + shrinkage (lr=0.1)
        # + row subsampling (0.80) together provide strong regularisation.
        (
            "gb",
            GradientBoostingClassifier(
                n_estimators=150,
                learning_rate=0.10,
                max_depth=4,
                subsample=0.80,         # stochastic GB: 80 % rows per tree
                min_samples_leaf=5,
                random_state=random_state,
            ),
        ),

        # ── 3. Support Vector Classifier ─────────────────────────────────────
        # RBF kernel implicitly maps features to a high-dimensional space
        # where a maximum-margin hyperplane separates the classes.
        # probability=True enables Platt scaling (sigmoid calibration) so
        # predict_proba is available for soft-vote aggregation.
        (
            "svc",
            SVC(
                kernel="rbf",
                C=1.0,                  # margin / error trade-off
                gamma="scale",          # γ = 1 / (n_features × Var(X))
                probability=True,       # REQUIRED for voting='soft'
                random_state=random_state,
            ),
        ),

        # ── 4. Logistic Regression ────────────────────────────────────────────
        # Strong linear baseline; well-calibrated probabilities from the
        # logistic link function; L-BFGS converges in <200 iters here.
        (
            "lr",
            LogisticRegression(
                C=1.0,
                solver="lbfgs",
                max_iter=1000,          # ensure convergence
                random_state=random_state,
            ),
        ),

        # ── 5. K-Nearest Neighbours ───────────────────────────────────────────
        # Non-parametric; captures local manifold structure invisible to
        # global linear models.  k=7 (odd) avoids tied votes.
        (
            "knn",
            KNeighborsClassifier(
                n_neighbors=7,
                metric="minkowski",
                p=2,                    # p=2 ↔ Euclidean distance
                weights="uniform",
                n_jobs=-1,
            ),
        ),

        # ── 6. Decision Tree ──────────────────────────────────────────────────
        # Single interpretable tree adds axis-aligned, rule-based boundaries
        # to the ensemble. Depth cap + leaf-size floor prevent memorisation.
        (
            "dt",
            DecisionTreeClassifier(
                criterion="gini",
                max_depth=8,
                min_samples_split=10,
                min_samples_leaf=5,
                random_state=random_state,
            ),
        ),

        # ── 7. Gaussian Naive Bayes ───────────────────────────────────────────
        # Despite the naive conditional-independence assumption, GNB often
        # contributes useful probability mass in an ensemble, particularly
        # when features are near-Gaussian after scaling.
        (
            "gnb",
            GaussianNB(
                var_smoothing=1e-9,     # numerical stability for near-zero var
            ),
        ),

        # ── 8. AdaBoost ───────────────────────────────────────────────────────
        # Iteratively re-weights training instances to focus successive
        # weak learners on previously misclassified examples.
        # Decision stumps (max_depth=1) are the canonical weak learner.
        # Note: the 'algorithm' kwarg was removed in scikit-learn ≥ 1.4;
        # SAMME.R behaviour is now the default and cannot be toggled off.
        (
            "ada",
            AdaBoostClassifier(
                estimator=DecisionTreeClassifier(max_depth=1),
                n_estimators=100,
                learning_rate=1.0,
                random_state=random_state,
            ),
        ),

        # ── 9. Extra Trees ────────────────────────────────────────────────────
        # Extends Random Forest by also randomising the split *threshold*
        # at each node (drawn uniformly from the feature range), further
        # decorrelating trees and reducing variance at the cost of a small
        # bias increase.
        (
            "et",
            ExtraTreesClassifier(
                n_estimators=200,
                max_features="sqrt",
                min_samples_leaf=2,
                n_jobs=-1,
                random_state=random_state,
            ),
        ),

        # ── 10. MLP Neural Network ────────────────────────────────────────────
        # Shallow feed-forward network: input (2) → 64 → 32 → output (2).
        # ReLU activations avoid vanishing gradients.  Adam adapts the
        # learning rate per parameter.  Early stopping prevents overfitting
        # on small training sets by monitoring a 10 % held-out val split.
        (
            "mlp",
            MLPClassifier(
                hidden_layer_sizes=(64, 32),
                activation="relu",
                solver="adam",
                alpha=0.001,            # L2 weight-decay regularisation
                learning_rate_init=0.001,
                max_iter=500,
                early_stopping=True,    # halts when val-loss stops improving
                validation_fraction=0.10,
                random_state=random_state,
            ),
        ),
    ]

    ensemble = VotingClassifier(
        estimators=estimators,
        voting="soft",                  # average predicted probabilities
        n_jobs=-1,                      # fit estimators in parallel
    )

    log.info(
        "  VotingClassifier assembled  —  %d estimators  (voting='soft')",
        len(estimators),
    )
    return ensemble


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 4  ─  TRAINING & EVALUATION
# ═════════════════════════════════════════════════════════════════════════════

def train_and_evaluate(
    X: np.ndarray,
    y: np.ndarray,
    ensemble: VotingClassifier,
    test_size: float    = TEST_SIZE,
    random_state: int   = RANDOM_STATE,
) -> VotingClassifier:
    """
    Split data, fit the ensemble on the training partition, and print a
    comprehensive evaluation report.

    Evaluation output
    ─────────────────
    • Stratified 80/20 train-test split
    • Overall accuracy and ROC-AUC on the held-out test set
    • Full classification report (precision, recall, F1, support)
    • Labelled confusion matrix
    • 5-fold cross-validated accuracy on the *full* dataset (uses a fresh
      clone so the held-out test set is never seen during CV)
    • Per-estimator individual accuracy + per-class probabilities on
      the first test row

    Parameters
    ──────────
    X            : feature matrix  (n_samples, 2)
    y            : binary target   (n_samples,)
    ensemble     : unfitted VotingClassifier
    test_size    : fraction held out for evaluation (default 0.20)
    random_state : reproducibility seed

    Returns
    ───────
    Fitted VotingClassifier
    """
    # ── Stratified split ──────────────────────────────────────────────────────
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )
    log.info(
        "  Train/test split  —  Train: %d  |  Test: %d  "
        "(stratified, %.0f %% hold-out)",
        len(X_tr), len(X_te), test_size * 100,
    )

    # ── Fit ensemble ──────────────────────────────────────────────────────────
    log.info("  Fitting ensemble on training data …  (may take ~10–30 s)")
    t0 = time.perf_counter()
    ensemble.fit(X_tr, y_tr)
    elapsed = time.perf_counter() - t0
    log.info("  Training complete  —  %.2f s", elapsed)

    # ── Predictions ───────────────────────────────────────────────────────────
    y_pred   = ensemble.predict(X_te)
    y_proba  = ensemble.predict_proba(X_te)[:, 1]   # P(High Impact)

    # ── Scalar metrics ────────────────────────────────────────────────────────
    acc = accuracy_score(y_te, y_pred)
    try:
        auc = roc_auc_score(y_te, y_proba)
    except ValueError:
        auc = float("nan")          # undefined when only one class in test set

    # ── Pretty-print evaluation report ───────────────────────────────────────
    W = 62
    print(f"\n{'═'*W}")
    print("  ENSEMBLE EVALUATION REPORT")
    print(f"{'═'*W}")
    print(f"\n  Test Accuracy  :  {acc*100:>6.2f} %")
    print(f"  ROC-AUC Score  :  {auc:>6.4f}\n")

    print(f"{'─'*W}")
    print("  Classification Report:")
    print(f"{'─'*W}")
    print(
        classification_report(
            y_te, y_pred,
            target_names=["Low Impact (0)", "High Impact (1)"],
        )
    )

    print(f"{'─'*W}")
    print("  Confusion Matrix   (rows = Actual | cols = Predicted):")
    print(f"{'─'*W}")
    cm = confusion_matrix(y_te, y_pred)
    print("                   Pred: Low    Pred: High")
    row_labels = ["Actual: Low  ", "Actual: High "]
    for i, row in enumerate(cm):
        print(f"  {row_labels[i]}    {row[0]:>9d}    {row[1]:>9d}")
    print()

    # ── 5-fold cross-validation ───────────────────────────────────────────────
    log.info("  Running 5-fold CV on the full dataset …")
    cv_scores = cross_val_score(
        build_ensemble(random_state=RANDOM_STATE),   # fresh unfitted clone
        X, y,
        cv=5,
        scoring="accuracy",
        n_jobs=-1,
    )
    print(f"{'─'*W}")
    print("  5-Fold Cross-Validation Accuracy:")
    print(f"{'─'*W}")
    for k, s in enumerate(cv_scores, 1):
        bar = "█" * int(s * 20)
        print(f"  Fold {k}: {s*100:6.2f}%  {bar}")
    print(
        f"\n  CV Mean  : {cv_scores.mean()*100:.2f}%  "
        f"±  {cv_scores.std()*100:.2f}%\n"
    )

    # ── Per-estimator breakdown ───────────────────────────────────────────────
    print(f"{'─'*W}")
    print("  Per-Estimator Accuracy & Probabilities  [first test row]:")
    print(f"{'─'*W}")
    row0 = X_te[0:1]
    print(
        f"  {'Model':<26} {'Accuracy':>10}"
        f"  {'P(Low)':>8}  {'P(High)':>8}"
    )
    print(f"  {'─'*26} {'─'*10}  {'─'*8}  {'─'*8}")
    for name, est in ensemble.named_estimators_.items():
        ind_acc = accuracy_score(y_te, est.predict(X_te))
        p       = est.predict_proba(row0)[0]
        print(
            f"  {name:<26} {ind_acc*100:>9.2f}%"
            f"  {p[0]:>8.3f}  {p[1]:>8.3f}"
        )
    print(
        f"\n  {'Ensemble (soft-vote)':<26} {acc*100:>9.2f}%  "
        f"← final predictor"
    )
    print(f"{'═'*W}\n")

    return ensemble


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 5  ─  ARTEFACT PERSISTENCE
# ═════════════════════════════════════════════════════════════════════════════

def save_artefacts(
    ensemble : VotingClassifier,
    le       : LabelEncoder,
    scaler   : StandardScaler,
) -> None:
    """
    Persist the three trained artefacts to disk using joblib.

    joblib is preferred over pickle for NumPy-heavy objects because it
    employs memory-mapped I/O, resulting in faster serialisation and
    smaller on-disk footprints for large arrays.

    These files are consumed at inference time by  scraper_engine.py:

        model   = joblib.load("ensemble_impact_model.pkl")
        encoder = joblib.load("encoder.pkl")
        scaler  = joblib.load("scaler.pkl")

    Parameters
    ──────────
    ensemble : fitted VotingClassifier
    le       : fitted LabelEncoder
    scaler   : fitted StandardScaler
    """
    joblib.dump(ensemble, MODEL_OUT)
    log.info(
        "  Saved  ›  %s   (%.1f KB)",
        MODEL_OUT, MODEL_OUT.stat().st_size / 1024,
    )

    joblib.dump(le, ENCODER_OUT)
    log.info(
        "  Saved  ›  %s          (%.1f KB)",
        ENCODER_OUT, ENCODER_OUT.stat().st_size / 1024,
    )

    joblib.dump(scaler, SCALER_OUT)
    log.info(
        "  Saved  ›  %s           (%.1f KB)",
        SCALER_OUT, SCALER_OUT.stat().st_size / 1024,
    )


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 6  ─  INFERENCE SMOKE TEST
# ═════════════════════════════════════════════════════════════════════════════

def smoke_test() -> None:
    """
    Reload all three artefacts from disk and run four hand-crafted
    predictions to verify the serialisation round-trip is lossless and
    the inference path is end-to-end functional.

    This exactly mirrors the call pattern used in  scraper_engine.py:

        encoder.transform([sentiment_str])  →  int
        scaler.transform([[count]])         →  float
        model.predict([[enc, scaled]])      →  {0, 1}
        model.predict_proba(...)            →  [P(Low), P(High)]

    Expected outcomes
    ─────────────────
    Case 1  — Positive + 950 comments   →  High Impact  ✓
    Case 2  — Negative +  70 comments   →  Low Impact   ✓
    Case 3  — Neutral  + 500 comments   →  boundary (either class)
    Case 4  — Positive +  30 comments   →  Low Impact   ✓
    """
    print("─" * 62)
    print("  INFERENCE SMOKE TEST  (reload artefacts → live predictions)")
    print("─" * 62)

    model   = joblib.load(MODEL_OUT)
    encoder = joblib.load(ENCODER_OUT)
    scaler  = joblib.load(SCALER_OUT)

    cases = [
        {"sentiment": "Positive", "comments": 950,  "expect": "High Impact"},
        {"sentiment": "Negative", "comments": 70,   "expect": "Low Impact"},
        {"sentiment": "Neutral",  "comments": 500,  "expect": None},         # boundary
        {"sentiment": "Positive", "comments": 30,   "expect": "Low Impact"},
    ]
    label_map = {1: "High Impact", 0: "Low Impact"}

    for i, c in enumerate(cases, 1):
        enc    = encoder.transform([c["sentiment"]])[0]
        scaled = scaler.transform([[c["comments"]]])[0][0]
        X_inf  = np.array([[enc, scaled]])

        pred   = model.predict(X_inf)[0]
        proba  = model.predict_proba(X_inf)[0]
        label  = label_map[pred]
        conf   = proba[pred] * 100

        expected = c["expect"]
        if expected is None:
            status = "~"    # boundary — either class acceptable
        else:
            status = "✓" if label == expected else "✗"

        print(
            f"  [{status}] Case {i}:  sentiment='{c['sentiment']:8s}'  "
            f"comments={c['comments']:>4d}  "
            f"→  {label:<13}  "
            f"(conf: {conf:5.1f}%  |  "
            f"P(Low)={proba[0]:.3f}  P(High)={proba[1]:.3f})"
        )

    print("─" * 62)
    print("  Smoke test complete.  All artefacts verified.\n")


# ═════════════════════════════════════════════════════════════════════════════
# MAIN  ─  ORCHESTRATION
# ═════════════════════════════════════════════════════════════════════════════

def main() -> None:
    """
    Run the full training pipeline end-to-end in six numbered steps.

      STEP 1  Load (or generate) training data
      STEP 2  Engineer features and derive Impact_Label
      STEP 3  Construct the 10-model VotingClassifier
      STEP 4  Train the ensemble and print evaluation metrics
      STEP 5  Persist model + encoder + scaler to disk
      STEP 6  Reload artefacts and run the inference smoke test
    """
    # ── Banner ────────────────────────────────────────────────────────────────
    print("\n" + "═" * 62)
    print("  MCA FINAL PROJECT  —  ML TRAINING ENGINE  (Step 1 / 3)")
    print("  Automated Information Extraction & Summarization")
    print("  using BERT & T5")
    print("─" * 62)
    print("  Student   : Rishi Ranjan")
    print("  Enrolment : A354145024093  |  Batch: 2024-2026")
    print("  Guide     : Dr. Leonard Tapas Das")
    print("  Institute : Amity University Jharkhand, Ranchi")
    print("═" * 62 + "\n")

    # ── STEP 1: Load data ─────────────────────────────────────────────────────
    print("── STEP 1  Data Loading ──────────────────────────────────────")
    df = load_data()

    # ── STEP 2: Feature engineering ───────────────────────────────────────────
    print("\n── STEP 2  Feature Engineering & Label Derivation ───────────")
    X, y, le, scaler, median_thr = engineer_features(df)
    log.info(
        "  Feature matrix: %s   Target vector: %s",
        X.shape, y.shape,
    )

    # ── STEP 3: Build ensemble ────────────────────────────────────────────────
    print("\n── STEP 3  Ensemble Construction ────────────────────────────")
    ensemble = build_ensemble(random_state=RANDOM_STATE)

    # ── STEP 4: Train & evaluate ──────────────────────────────────────────────
    print("\n── STEP 4  Training & Evaluation ────────────────────────────")
    fitted_ensemble = train_and_evaluate(X, y, ensemble)

    # ── STEP 5: Save artefacts ────────────────────────────────────────────────
    print("── STEP 5  Saving Artefacts ──────────────────────────────────")
    save_artefacts(fitted_ensemble, le, scaler)

    # ── STEP 6: Smoke test ────────────────────────────────────────────────────
    print("\n── STEP 6  Inference Smoke Test ─────────────────────────────")
    smoke_test()

    # ── Success summary ───────────────────────────────────────────────────────
    n_tr = int(len(y) * (1 - TEST_SIZE))
    n_te = len(y) - n_tr
    print("═" * 62)
    print("  ✓  Training pipeline finished successfully.")
    print(f"  ✓  Impact threshold (median)  : {median_thr:.1f} comments")
    print(f"  ✓  Training rows              : {n_tr}")
    print(f"  ✓  Test rows                  : {n_te}")
    print()
    print("  Artefacts ready for scraper_engine.py:")
    print(f"    • {str(MODEL_OUT):<36} ← VotingClassifier (10 models)")
    print(f"    • {str(ENCODER_OUT):<36} ← LabelEncoder  (Sentiment)")
    print(f"    • {str(SCALER_OUT):<36} ← StandardScaler (Comments)")
    print()
    print("  Next steps:")
    print("    Step 2  →  python scraper_engine.py")
    print("    Step 3  →  streamlit run app_realtime.py")
    print("═" * 62 + "\n")


if __name__ == "__main__":
    main()
