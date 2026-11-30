from __future__ import annotations

import io
import pickle
from pathlib import Path
from typing import Any

import nltk
import pandas as pd
import streamlit as st
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import wordpunct_tokenize
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


# ============================================================================
# APP SETTINGS
# ============================================================================
st.set_page_config(
    page_title="News Category Classifier",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded",
)

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "news_category_model.pkl"

st.markdown(
    """
    <style>
      .block-container {max-width: 1250px; padding-top: 1.8rem; padding-bottom: 3rem;}
      .hero {
        padding: 1.45rem 1.65rem;
        border: 1px solid rgba(128,128,128,.24);
        border-radius: 18px;
        background: linear-gradient(120deg, rgba(59,130,246,.13), rgba(16,185,129,.09));
        margin-bottom: 1.1rem;
      }
      .hero h1 {margin: 0 0 .35rem 0; font-size: 2rem;}
      .hero p {margin: 0; opacity: .78; font-size: 1rem;}
      div[data-testid="stMetric"] {
        border: 1px solid rgba(128,128,128,.22);
        border-radius: 12px;
        padding: .75rem .9rem;
        background: rgba(128,128,128,.035);
      }
      .small-note {opacity: .75; font-size: .9rem;}
      .stButton button, .stDownloadButton button {border-radius: 10px;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================================
# RESULTS RECORDED IN THE ORIGINAL train_model.ipynb OUTPUT
# ============================================================================
# These are not invented or recalculated values. They are copied from the
# saved output of the original notebook's "PER-CATEGORY EVALUATION" cell.
# The notebook's pickle does not serialize evaluation_table, so this fallback
# is used only when the loaded model has exactly these five notebook classes.
NOTEBOOK_EVALUATION = pd.DataFrame(
    [
        {"Category": "business", "Precision": 0.970, "Recall": 0.960, "F1-Score": 0.965, "Support": 101},
        {"Category": "entertainment", "Precision": 0.974, "Recall": 1.000, "F1-Score": 0.987, "Support": 74},
        {"Category": "politics", "Precision": 0.975, "Recall": 0.975, "F1-Score": 0.975, "Support": 81},
        {"Category": "sport", "Precision": 1.000, "Recall": 0.990, "F1-Score": 0.995, "Support": 100},
        {"Category": "tech", "Precision": 0.971, "Recall": 0.971, "F1-Score": 0.971, "Support": 68},
    ]
)
NOTEBOOK_CLASSES = ["business", "entertainment", "politics", "sport", "tech"]


# ============================================================================
# PREPROCESSING - MATCHES THE ORIGINAL NOTEBOOK
# ============================================================================
@st.cache_resource(show_spinner=False)
def get_text_tools() -> tuple[set[str], bool, PorterStemmer, WordNetLemmatizer]:
    """Load the same stopwords, WordNet lemmatizer, and Porter stemmer."""
    try:
        stop_words = set(stopwords.words("english"))
    except LookupError:
        nltk.download("stopwords", quiet=True)
        try:
            stop_words = set(stopwords.words("english"))
        except LookupError:
            stop_words = set(ENGLISH_STOP_WORDS)
    except Exception:
        stop_words = set(ENGLISH_STOP_WORDS)

    lemmatizer = WordNetLemmatizer()
    use_lemmatizer = False
    try:
        lemmatizer.lemmatize("running")
        use_lemmatizer = True
    except LookupError:
        nltk.download("wordnet", quiet=True)
        try:
            lemmatizer.lemmatize("running")
            use_lemmatizer = True
        except LookupError:
            use_lemmatizer = False
    except Exception:
        use_lemmatizer = False

    return stop_words, use_lemmatizer, PorterStemmer(), lemmatizer


def preprocess_text(
    text: Any,
    stop_words: set[str],
    use_lemmatizer: bool,
    stemmer: PorterStemmer,
    lemmatizer: WordNetLemmatizer,
) -> str:
    """Exact preprocessing sequence used by train_model.ipynb."""
    tokens = wordpunct_tokenize(str(text).lower())[:5000]
    clean_words: list[str] = []

    for word in tokens:
        if word.isalpha() and word not in stop_words:
            if use_lemmatizer:
                try:
                    word = lemmatizer.lemmatize(word)
                except LookupError:
                    # Retain compatibility if WordNet is unavailable locally.
                    pass
            word = stemmer.stem(word)
            clean_words.append(word)

    return " ".join(clean_words)


def clean_text_column(
    texts: pd.Series,
    stop_words: set[str],
    use_lemmatizer: bool,
) -> pd.Series:
    stemmer = PorterStemmer()
    lemmatizer = WordNetLemmatizer()
    cleaned = [
        preprocess_text(value, stop_words, use_lemmatizer, stemmer, lemmatizer)
        for value in texts
    ]
    return pd.Series(cleaned, index=texts.index, dtype="object")


# ============================================================================
# MODEL PIPELINE - MATCHES THE ORIGINAL NOTEBOOK
# ============================================================================
def create_model() -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 1),
                    min_df=1,
                    max_df=0.95,
                    sublinear_tf=True,
                    strip_accents="unicode",
                ),
            ),
            (
                "classifier",
                CalibratedClassifierCV(
                    LinearSVC(C=0.5),
                    method="sigmoid",
                    cv=3,
                ),
            ),
        ]
    )


def prepare_dataset(
    uploaded_df: pd.DataFrame,
    text_column: str,
    category_column: str,
    stop_words: set[str] | None = None,
    use_lemmatizer: bool | None = None,
) -> tuple[pd.DataFrame, set[str], bool]:
    """Clean labelled CSV data in the same way as the original notebook."""
    if text_column == category_column:
        raise ValueError("Choose different columns for article text and category.")

    if stop_words is None or use_lemmatizer is None:
        default_stops, default_lemma, _, _ = get_text_tools()
        if stop_words is None:
            stop_words = default_stops
        if use_lemmatizer is None:
            use_lemmatizer = default_lemma

    df = uploaded_df[[text_column, category_column]].copy()
    df.columns = ["text", "category"]
    df["text"] = df["text"].fillna("").astype(str)
    df["category"] = df["category"].fillna("").astype(str).str.strip().str.lower()
    df = df[(df["text"].str.strip() != "") & (df["category"] != "")].copy()
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)

    if df.empty:
        raise ValueError("No usable rows remain in the selected CSV columns.")

    counts = df["category"].value_counts()
    too_small = counts[counts < 4]
    if not too_small.empty:
        details = ", ".join(f"{name}: {count}" for name, count in too_small.items())
        raise ValueError(
            "Each category needs at least 4 unique articles for the notebook's "
            "stratified 80/20 split and 3-fold calibration. Too-small categories: " + details
        )

    df["clean_text"] = clean_text_column(df["text"], stop_words, bool(use_lemmatizer))
    df = df[df["clean_text"].str.strip() != ""].reset_index(drop=True)

    if df.empty:
        raise ValueError("Preprocessing removed every row. Check your article text.")

    cleaned_counts = df["category"].value_counts()
    too_small_after = cleaned_counts[cleaned_counts < 4]
    if not too_small_after.empty:
        details = ", ".join(f"{name}: {count}" for name, count in too_small_after.items())
        raise ValueError(
            "After preprocessing, each category needs at least 4 usable articles. "
            "Too-small categories: " + details
        )

    return df, stop_words, bool(use_lemmatizer)


# ============================================================================
# PER-CATEGORY EVALUATION
# ============================================================================
def calculate_evaluation(
    y_true: pd.Series,
    y_pred: Any,
    classes: list[str] | Any,
) -> tuple[pd.DataFrame, dict[str, float], pd.DataFrame]:
    """Create the per-category precision, recall, F1, support, and summary."""
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=classes,
        zero_division=0,
    )

    per_class = pd.DataFrame(
        {
            "Category": [str(label) for label in classes],
            "Precision": precision,
            "Recall": recall,
            "F1-Score": f1,
            "Support": support.astype(int),
        }
    )

    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=classes, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=classes, average="weighted", zero_division=0
    )
    summary = {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Macro Precision": float(macro_p),
        "Macro Recall": float(macro_r),
        "Macro F1-Score": float(macro_f1),
        "Weighted Precision": float(weighted_p),
        "Weighted Recall": float(weighted_r),
        "Weighted F1-Score": float(weighted_f1),
    }

    matrix = confusion_matrix(y_true, y_pred, labels=classes)
    confusion_df = pd.DataFrame(
        matrix,
        index=[str(label) for label in classes],
        columns=[str(label) for label in classes],
    )
    confusion_df.index.name = "Actual \\ Predicted"
    return per_class, summary, confusion_df


def evaluate_holdout(
    X_train: pd.Series,
    X_test: pd.Series,
    y_train: pd.Series,
    y_test: pd.Series,
) -> tuple[pd.DataFrame, dict[str, float], pd.DataFrame]:
    """Reproduce the notebook's evaluation before its final full-data refit."""
    evaluation_model = create_model()
    evaluation_model.fit(X_train, y_train)
    predictions = evaluation_model.predict(X_test)
    classes = evaluation_model.named_steps["classifier"].classes_
    return calculate_evaluation(y_test, predictions, classes)


def train_from_csv(
    uploaded_df: pd.DataFrame,
    text_column: str,
    category_column: str,
) -> dict[str, Any]:
    """Use the notebook's 80/20 evaluation, then refit the final model on all data."""
    df, stop_words, use_lemmatizer = prepare_dataset(
        uploaded_df, text_column, category_column
    )

    X = df["clean_text"]
    y = df["category"]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    evaluation, summary, confusion_df = evaluate_holdout(
        X_train, X_test, y_train, y_test
    )

    # Same as the notebook: fit the deployable model on the complete dataset.
    final_model = create_model()
    final_model.fit(X, y)

    return {
        "model": final_model,
        "stop_words": stop_words,
        "use_lemmatizer": use_lemmatizer,
        "training_rows": int(len(df)),
        "category_counts": df["category"].value_counts().to_dict(),
        "evaluation": evaluation.to_dict(orient="records"),
        "evaluation_summary": summary,
        "confusion_matrix": confusion_df.to_dict(),
        "confusion_labels": [str(label) for label in confusion_df.index],
        "evaluation_source": "Streamlit training: stratified 80/20 hold-out set",
    }


# ============================================================================
# MODEL LOADING AND SAVING
# ============================================================================
def normalise_model_object(saved_object: Any) -> dict[str, Any]:
    """Accept both the notebook's dictionary pickle and a plain sklearn Pipeline."""
    if isinstance(saved_object, dict) and "model" in saved_object:
        return saved_object
    return {"model": saved_object}


@st.cache_resource(show_spinner=False)
def load_local_model(modified_time: float) -> dict[str, Any] | None:
    del modified_time  # Used as the cache key so a replaced model is reloaded.
    if not MODEL_PATH.exists():
        return None
    with MODEL_PATH.open("rb") as model_file:
        return normalise_model_object(pickle.load(model_file))


def get_active_bundle() -> dict[str, Any] | None:
    if st.session_state.get("active_bundle") is not None:
        return st.session_state["active_bundle"]
    if MODEL_PATH.exists():
        try:
            return load_local_model(MODEL_PATH.stat().st_mtime)
        except Exception as exc:
            st.error(f"Could not load {MODEL_PATH.name}: {exc}")
    return None


def get_model_classes(model: Any) -> list[str]:
    classifier = getattr(model, "named_steps", {}).get("classifier")
    if classifier is not None:
        classes = getattr(classifier, "classes_", [])
    else:
        classes = getattr(model, "classes_", [])
    return [str(label) for label in classes]


def get_saved_evaluation(bundle: dict[str, Any]) -> tuple[pd.DataFrame | None, str]:
    """Find genuine saved metrics or the exact metrics recorded in the notebook."""
    stored = bundle.get("evaluation")
    if stored:
        return pd.DataFrame(stored), bundle.get(
            "evaluation_source", "Evaluation results saved with this model"
        )

    # The original notebook's output shows these exact metrics, but its pickle
    # contains only model, stop_words, and use_lemmatizer. Match classes before
    # using the notebook output so it cannot be displayed for unrelated models.
    model_classes = get_model_classes(bundle["model"])
    if sorted(model_classes) == sorted(NOTEBOOK_CLASSES):
        return NOTEBOOK_EVALUATION.copy(), (
            "Recorded output from the original train_model.ipynb: the stratified "
            "80/20 test evaluation, calculated before the final full-data refit. "
            "Values are shown at the same 3-decimal precision as the notebook output."
        )

    return None, ""


def serialize_bundle(bundle: dict[str, Any]) -> bytes:
    buffer = io.BytesIO()
    pickle.dump(bundle, buffer, protocol=pickle.HIGHEST_PROTOCOL)
    return buffer.getvalue()


# ============================================================================
# EVALUATION DISPLAY
# ============================================================================
def show_evaluation(
    evaluation: pd.DataFrame,
    summary: dict[str, float] | None = None,
    confusion_df: pd.DataFrame | None = None,
    source_note: str | None = None,
) -> None:
    if evaluation is None or evaluation.empty:
        st.info("No per-category evaluation is available yet.")
        return

    st.markdown("### Per-category evaluation")
    if source_note:
        st.caption(source_note)

    display_df = evaluation.copy()
    required_columns = ["Category", "Precision", "Recall", "F1-Score", "Support"]
    if not set(required_columns).issubset(display_df.columns):
        st.error("The evaluation table is missing one or more required columns.")
        st.dataframe(display_df, hide_index=True, use_container_width=True)
        return

    st.dataframe(
        display_df[required_columns].style.format(
            {
                "Precision": "{:.3f}",
                "Recall": "{:.3f}",
                "F1-Score": "{:.3f}",
                "Support": "{:.0f}",
            }
        ),
        hide_index=True,
        use_container_width=True,
    )

    st.markdown("#### Precision, recall, and F1-score by category")
    chart_df = display_df.set_index("Category")[["Precision", "Recall", "F1-Score"]]
    st.bar_chart(chart_df, horizontal=True)

    if summary:
        st.markdown("#### Overall evaluation summary")
        cols = st.columns(4)
        cols[0].metric("Accuracy", f"{summary.get('Accuracy', 0.0) * 100:.2f}%")
        cols[1].metric("Macro F1-score", f"{summary.get('Macro F1-Score', 0.0):.3f}")
        cols[2].metric("Weighted F1-score", f"{summary.get('Weighted F1-Score', 0.0):.3f}")
        cols[3].metric("Categories", f"{len(display_df)}")

        averages = pd.DataFrame(
            [
                {
                    "Average": "Macro average",
                    "Precision": summary.get("Macro Precision", 0.0),
                    "Recall": summary.get("Macro Recall", 0.0),
                    "F1-Score": summary.get("Macro F1-Score", 0.0),
                },
                {
                    "Average": "Weighted average",
                    "Precision": summary.get("Weighted Precision", 0.0),
                    "Recall": summary.get("Weighted Recall", 0.0),
                    "F1-Score": summary.get("Weighted F1-Score", 0.0),
                },
            ]
        )
        st.dataframe(
            averages.style.format(
                {"Precision": "{:.3f}", "Recall": "{:.3f}", "F1-Score": "{:.3f}"}
            ),
            hide_index=True,
            use_container_width=True,
        )

    if confusion_df is not None and not confusion_df.empty:
        with st.expander("View confusion matrix"):
            st.caption("Rows are actual categories; columns are predicted categories.")
            st.dataframe(confusion_df, use_container_width=True)


# ============================================================================
# SIDEBAR NAVIGATION
# ============================================================================
with st.sidebar:
    st.markdown("## 📰 News Classifier")
    st.caption("TF-IDF • Calibrated Linear SVM")
    page = st.radio(
        "Navigation",
        ["Classify news", "Train model", "Evaluation", "About the model"],
        label_visibility="collapsed",
    )
    st.divider()

    active_bundle = get_active_bundle()
    if active_bundle:
        st.success("Model loaded", icon="✅")
        st.caption(f"{len(get_model_classes(active_bundle['model']))} categories available")
        active_eval, _ = get_saved_evaluation(active_bundle)
        if active_eval is not None:
            st.caption("Per-category evaluation available")
        else:
            st.caption("Upload labelled data to calculate evaluation for this model")
    else:
        st.warning("No trained model loaded", icon="⚠️")
        st.caption("Load a .pkl file or train from a labelled CSV")

    st.divider()
    st.caption("Based on the original train_model.ipynb workflow")


# ============================================================================
# PAGE 1: CLASSIFY NEWS
# ============================================================================
if page == "Classify news":
    st.markdown(
        """
        <div class="hero">
          <h1>News Category Classifier</h1>
          <p>Enter a headline and summary to predict the most likely news topic.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    bundle = get_active_bundle()
    if not bundle:
        st.info("Load your notebook-generated `news_category_model.pkl` or train a model first.")
    else:
        model = bundle["model"]
        default_stops, default_lemma, stemmer, lemmatizer = get_text_tools()
        saved_stops = bundle.get("stop_words", default_stops)
        if not isinstance(saved_stops, set):
            saved_stops = set(saved_stops)
        saved_lemma = bool(bundle.get("use_lemmatizer", default_lemma))

        input_col, details_col = st.columns([1.45, 1], gap="large")
        with input_col:
            headline = st.text_input(
                "News headline",
                placeholder="Example: Central bank announces a new interest rate policy",
            )
            summary_text = st.text_area(
                "Short summary or article text",
                height=210,
                placeholder="Paste a few sentences describing the news story...",
            )
            classify_clicked = st.button(
                "Classify article", type="primary", use_container_width=True
            )

        with details_col:
            st.markdown("### Recognised categories")
            st.write(" · ".join(name.title() for name in get_model_classes(model)))
            st.markdown("### How it works")
            st.write(
                "Headline and summary are combined, then preprocessed using the notebook's "
                "tokenisation, stopword removal, optional lemmatisation, and Porter stemming. "
                "The result is classified by TF-IDF and a calibrated Linear SVM."
            )

        if classify_clicked:
            combined_text = f"{headline.strip()} {summary_text.strip()}".strip()
            if not combined_text:
                st.warning("Enter a headline or summary before classifying.")
            else:
                cleaned = preprocess_text(
                    combined_text, saved_stops, saved_lemma, stemmer, lemmatizer
                )
                if not cleaned:
                    st.warning("No usable words were found. Please enter more article detail.")
                else:
                    with st.spinner("Classifying the article..."):
                        if not hasattr(model, "predict_proba"):
                            st.error("This model does not support probability predictions.")
                            st.stop()
                        probabilities = model.predict_proba([cleaned])[0]
                        sorted_indices = probabilities.argsort()[::-1]
                        predicted_category = model.classes_[sorted_indices[0]]
                        confidence = float(probabilities[sorted_indices[0]])

                    st.divider()
                    st.markdown("### Prediction")
                    result_col, confidence_col = st.columns(2)
                    result_col.metric("Predicted category", str(predicted_category).title())
                    confidence_col.metric("Confidence", f"{confidence * 100:.2f}%")

                    if confidence < 0.45:
                        st.warning("Low-confidence prediction. The article may be ambiguous or outside the trained categories.")
                    else:
                        st.success("The model found a reasonably strong category match.")

                    top_rows = [
                        {
                            "Category": str(model.classes_[idx]).title(),
                            "Probability": float(probabilities[idx]),
                            "Probability (%)": f"{probabilities[idx] * 100:.2f}%",
                        }
                        for idx in sorted_indices[: min(3, len(sorted_indices))]
                    ]
                    top_df = pd.DataFrame(top_rows)
                    chart_col, table_col = st.columns([1.2, 1], gap="large")
                    with chart_col:
                        st.markdown("### Top category probabilities")
                        st.bar_chart(top_df.set_index("Category")[["Probability"]], horizontal=True)
                    with table_col:
                        st.markdown("### Probability details")
                        st.dataframe(top_df[["Category", "Probability (%)"]], hide_index=True, use_container_width=True)

                    with st.expander("View probabilities for every category"):
                        all_rows = [
                            {
                                "Category": str(model.classes_[idx]).title(),
                                "Probability": float(probabilities[idx]),
                                "Probability (%)": f"{probabilities[idx] * 100:.2f}%",
                            }
                            for idx in sorted_indices
                        ]
                        st.dataframe(pd.DataFrame(all_rows), hide_index=True, use_container_width=True)


# ============================================================================
# PAGE 2: TRAIN MODEL OR LOAD EXISTING PICKLE
# ============================================================================
elif page == "Train model":
    st.markdown(
        """
        <div class="hero">
          <h1>Train or load your model</h1>
          <p>Train using a labelled CSV, or load the .pkl created by your original notebook.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### Option 1 — Load the model generated by your notebook")
    st.write(
        "Choose the `news_category_model.pkl` file created by `train_model.ipynb`. "
        "The app recognises the original five categories and shows the per-category "
        "evaluation recorded in that notebook's output."
    )
    model_upload = st.file_uploader(
        "Upload existing model (.pkl)", type=["pkl"], key="existing_model_upload"
    )
    if model_upload is not None and st.button("Load uploaded model", use_container_width=True):
        try:
            # Only load pickle files that you created or otherwise trust.
            loaded = normalise_model_object(pickle.loads(model_upload.getvalue()))
            if not hasattr(loaded.get("model"), "predict"):
                raise ValueError("The pickle does not contain a compatible trained model.")
            st.session_state["active_bundle"] = loaded
            st.success("Model loaded successfully.", icon="✅")
        except Exception as exc:
            st.error(f"Could not load model: {exc}")

    st.divider()
    st.markdown("### Option 2 — Train from a labelled CSV")
    st.write(
        "CSV columns should contain article text and its category label. The notebook's "
        "default names are `text` and `category`. Training reproduces the stratified "
        "80/20 evaluation (random_state=42), then refits the final classifier on all rows."
    )

    uploaded_file = st.file_uploader("Choose labelled dataset (.csv)", type=["csv"], key="training_csv_upload")
    if uploaded_file is not None:
        try:
            uploaded_df = pd.read_csv(uploaded_file)
        except Exception as exc:
            uploaded_df = None
            st.error(f"Could not read CSV: {exc}")

        if uploaded_df is not None:
            if uploaded_df.empty or len(uploaded_df.columns) < 2:
                st.error("The CSV must contain at least two columns and one data row.")
            else:
                names = list(uploaded_df.columns)
                text_index = names.index("text") if "text" in names else 0
                category_index = names.index("category") if "category" in names else min(1, len(names) - 1)
                col_a, col_b = st.columns(2)
                with col_a:
                    text_column = st.selectbox("Article text column", names, index=text_index, key="train_text_col")
                with col_b:
                    category_column = st.selectbox("Category label column", names, index=category_index, key="train_category_col")

                if text_column == category_column:
                    st.error("Select different columns for article text and category label.")
                else:
                    preview = uploaded_df[[text_column, category_column]].copy()
                    preview.columns = ["text", "category"]
                    preview["text"] = preview["text"].fillna("").astype(str)
                    preview["category"] = preview["category"].fillna("").astype(str).str.strip().str.lower()
                    preview = preview[(preview["text"].str.strip() != "") & (preview["category"] != "")]
                    preview = preview.drop_duplicates(subset=["text"])
                    distribution = preview["category"].value_counts().rename_axis("Category").reset_index(name="Articles")

                    metrics = st.columns(3)
                    metrics[0].metric("Usable unique articles", f"{len(preview):,}")
                    metrics[1].metric("Categories", f"{preview['category'].nunique():,}")
                    metrics[2].metric("Smallest category", f"{int(distribution['Articles'].min()) if not distribution.empty else 0:,}")
                    with st.expander("View category distribution"):
                        st.dataframe(distribution, hide_index=True, use_container_width=True)

                    if st.button("Train classifier and calculate per-category scores", type="primary", use_container_width=True):
                        try:
                            with st.spinner("Preprocessing, evaluating, and training the classifier..."):
                                trained_bundle = train_from_csv(uploaded_df, text_column, category_column)
                                MODEL_PATH.write_bytes(serialize_bundle(trained_bundle))
                                load_local_model.clear()
                                st.session_state["active_bundle"] = trained_bundle
                            st.success("Training completed. The new model and per-category scores have been saved.", icon="✅")
                        except Exception as exc:
                            st.error(f"Training failed: {exc}")

    # Always show the active model's evaluation at the end of this page.
    bundle = get_active_bundle()
    if bundle:
        evaluation_df, note = get_saved_evaluation(bundle)
        if evaluation_df is not None:
            st.divider()
            st.markdown("## Per-category evaluation for the active model")
            matrix_data = bundle.get("confusion_matrix")
            matrix_labels = bundle.get("confusion_labels", [])
            matrix_df = (
                pd.DataFrame(matrix_data, index=matrix_labels, columns=matrix_labels)
                if matrix_data and matrix_labels
                else None
            )
            show_evaluation(evaluation_df, bundle.get("evaluation_summary"), matrix_df, note)
            st.download_button(
                "Download active model (.pkl)",
                data=serialize_bundle(bundle),
                file_name="news_category_model.pkl",
                mime="application/octet-stream",
                use_container_width=True,
            )


# ============================================================================
# PAGE 3: EVALUATION
# ============================================================================
elif page == "Evaluation":
    st.markdown(
        """
        <div class="hero">
          <h1>Model evaluation</h1>
          <p>View Precision, Recall, and F1-score separately for every news category.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    bundle = get_active_bundle()
    if bundle:
        evaluation_df, note = get_saved_evaluation(bundle)
    else:
        evaluation_df, note = None, ""

    if evaluation_df is not None:
        confusion_data = bundle.get("confusion_matrix")
        labels = bundle.get("confusion_labels", [])
        confusion_df = (
            pd.DataFrame(confusion_data, index=labels, columns=labels)
            if confusion_data and labels
            else None
        )
        show_evaluation(
            evaluation_df,
            bundle.get("evaluation_summary"),
            confusion_df,
            note,
        )
    else:
        st.warning(
            "This model does not have a stored per-category evaluation, and it does not "
            "match the five categories from the original notebook. Upload the labelled "
            "CSV used to train it to reproduce a hold-out evaluation."
        )

    st.divider()
    st.markdown("### Calculate evaluation from a labelled CSV")
    st.write(
        "This runs the same preprocessing, stratified 80/20 split (random_state=42), "
        "TF-IDF settings, and calibrated Linear SVM used by the notebook."
    )
    evaluation_file = st.file_uploader(
        "Upload labelled evaluation CSV", type=["csv"], key="evaluation_csv"
    )
    if evaluation_file is not None:
        try:
            evaluation_data = pd.read_csv(evaluation_file)
        except Exception as exc:
            evaluation_data = None
            st.error(f"Could not read CSV: {exc}")

        if evaluation_data is not None:
            columns = list(evaluation_data.columns)
            if len(columns) < 2:
                st.error("The CSV must have at least two columns.")
            else:
                default_text = columns.index("text") if "text" in columns else 0
                default_category = columns.index("category") if "category" in columns else min(1, len(columns) - 1)
                c1, c2 = st.columns(2)
                with c1:
                    eval_text_column = st.selectbox("Article text column", columns, index=default_text, key="evaluation_text_col")
                with c2:
                    eval_category_column = st.selectbox("Category column", columns, index=default_category, key="evaluation_category_col")

                if eval_text_column != eval_category_column:
                    if st.button("Run per-category evaluation", type="primary", use_container_width=True):
                        try:
                            active = get_active_bundle() or {}
                            saved_stops = active.get("stop_words")
                            saved_lemma = active.get("use_lemmatizer")
                            with st.spinner("Reproducing the notebook's evaluation split..."):
                                prepared, _, _ = prepare_dataset(
                                    evaluation_data,
                                    eval_text_column,
                                    eval_category_column,
                                    stop_words=saved_stops,
                                    use_lemmatizer=saved_lemma,
                                )
                                X_train, X_test, y_train, y_test = train_test_split(
                                    prepared["clean_text"],
                                    prepared["category"],
                                    test_size=0.20,
                                    random_state=42,
                                    stratify=prepared["category"],
                                )
                                eval_table, eval_summary, eval_confusion = evaluate_holdout(
                                    X_train, X_test, y_train, y_test
                                )
                                st.session_state["recomputed_evaluation"] = {
                                    "evaluation": eval_table.to_dict(orient="records"),
                                    "summary": eval_summary,
                                    "confusion": eval_confusion.to_dict(),
                                    "labels": [str(label) for label in eval_confusion.index],
                                }
                            st.success("Per-category evaluation completed.", icon="✅")
                        except Exception as exc:
                            st.error(f"Evaluation failed: {exc}")
                else:
                    st.error("Select different columns for article text and category.")

    recalculated = st.session_state.get("recomputed_evaluation")
    if recalculated:
        st.divider()
        st.markdown("### Recalculated per-category evaluation")
        recomputed_confusion = pd.DataFrame(
            recalculated["confusion"],
            index=recalculated["labels"],
            columns=recalculated["labels"],
        )
        show_evaluation(
            pd.DataFrame(recalculated["evaluation"]),
            recalculated["summary"],
            recomputed_confusion,
            "Recalculated from the uploaded labelled CSV using the notebook's evaluation workflow.",
        )


# ============================================================================
# PAGE 4: ABOUT
# ============================================================================
else:
    st.markdown(
        """
        <div class="hero">
          <h1>About this classifier</h1>
          <p>Streamlit implementation of the original news category classification notebook.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### Model pipeline")
    st.code(
        "Article headline / summary\n"
        "        ↓\n"
        "Lowercase + wordpunct tokenisation\n"
        "        ↓\n"
        "Alphabetic tokens + stopword removal\n"
        "        ↓\n"
        "WordNet lemmatisation (if available) + Porter stemming\n"
        "        ↓\n"
        "TF-IDF vectorisation (unigrams, sublinear TF)\n"
        "        ↓\n"
        "Calibrated LinearSVC (C=0.5)\n"
        "        ↓\n"
        "Predicted news category + class probabilities",
        language="text",
    )

    st.markdown("### Evaluation method")
    st.write(
        "The notebook first splits the cleaned dataset into 80% training and 20% testing "
        "with stratification and random_state=42. It fits the calibrated Linear SVM on "
        "the training portion and calculates per-category Precision, Recall, F1-score, "
        "and Support on the held-out test portion. It then refits the final prediction "
        "model on the complete dataset."
    )
    st.markdown("### What the app displays")
    st.write(
        "Per-category Precision, Recall, F1-score, and Support; a comparison chart; "
        "macro and weighted averages when available; accuracy; and a confusion matrix "
        "for evaluations performed inside this app."
    )
    st.caption(
        "Note: the original notebook saves model, stop_words, and use_lemmatizer in its "
        "pickle. Its per-category evaluation is present in the notebook cell output, "
        "not in the pickle. This app reads that recorded output for the original five-class model."
    )
