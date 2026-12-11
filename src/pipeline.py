from __future__ import annotations

import json
import time
import urllib.request
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "raw" / "SMSSpamCollection"
ZIP_FILE = ROOT / "data" / "raw" / "sms-spam-collection.zip"
DATA_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
SEED = 42


def download_dataset(force: bool = False) -> Path:
    """Download the UCI archive and extract its original tab-separated file."""
    DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    if DATA_FILE.exists() and not force:
        return DATA_FILE
    urllib.request.urlretrieve(DATA_URL, ZIP_FILE)
    with zipfile.ZipFile(ZIP_FILE) as archive:
        candidate = next(name for name in archive.namelist()
                         if Path(name).name == "SMSSpamCollection")
        DATA_FILE.write_bytes(archive.read(candidate))
    return DATA_FILE


def load_dataset(path: str | Path | None = None) -> pd.DataFrame:
    """Load the UCI labels and messages without changing their text."""
    path = Path(path) if path else DATA_FILE
    if not path.exists():
        raise FileNotFoundError("Falta data/raw/SMSSpamCollection; ejecute python -m src.train")
    frame = pd.read_csv(path, sep="\t", header=None, names=["label", "message"],
                        encoding="utf-8", quoting=3, on_bad_lines="error")
    frame = frame.dropna(subset=["label", "message"]).copy()
    frame["label"] = frame["label"].map({"ham": 0, "spam": 1})
    frame = frame.dropna(subset=["label"])
    frame["label"] = frame["label"].astype(int)
    frame["message"] = frame["message"].astype(str)
    return frame.reset_index(drop=True)


def duplicate_audit(frame: pd.DataFrame) -> dict:
    """Count repeated messages and label conflicts; duplicates stay in the data."""
    grouped = frame.groupby("message", dropna=False)["label"]
    return {
        "rows": int(len(frame)),
        "unique_messages": int(frame["message"].nunique()),
        "duplicate_rows_beyond_first": int(len(frame) - frame["message"].nunique()),
        "messages_with_conflicting_labels": int((grouped.nunique() > 1).sum()),
        "treatment": "Se conservan las filas; mensajes idénticos quedan en un mismo fold para reducir fuga."
    }


def make_groups(messages: pd.Series) -> np.ndarray:
    # Grouping exact text prevents identical messages crossing train/test folds.
    return pd.factorize(messages, sort=True)[0]


def model_pipeline(classifier) -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 1), min_df=1)),
        ("classifier", classifier),
    ])


def evaluate_model(model, X_test, y_test, name: str, train_seconds: float) -> tuple[dict, np.ndarray]:
    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, predictions, labels=[0, 1]).ravel()
    result = {
        "modelo": name,
        "accuracy": accuracy_score(y_test, predictions),
        "precision_spam": precision_score(y_test, predictions, zero_division=0),
        "recall_spam": recall_score(y_test, predictions, zero_division=0),
        "f1_spam": f1_score(y_test, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probabilities),
        "pr_auc_average_precision": average_precision_score(y_test, probabilities),
        "tiempo_entrenamiento_seg": train_seconds,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }
    return result, probabilities


def train_and_evaluate(data_path: str | Path | None = None, output_dir: str | Path | None = None) -> dict:
    root = Path(output_dir) if output_dir else ROOT
    results_dir = root / "results"
    models_dir = root / "models"
    (results_dir / "figures").mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    data = load_dataset(data_path)
    y = data["label"].to_numpy()
    groups = make_groups(data["message"])

    # Group stratification prevents repeated text from appearing in both sets.
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    train_idx, test_idx = next(outer.split(data["message"], y, groups))
    X_train, X_test = data["message"].iloc[train_idx], data["message"].iloc[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    train_groups = groups[train_idx]

    inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_splits = list(inner.split(X_train, y_train, train_groups))
    if min(np.bincount(y_train)) < 5:
        raise ValueError("No hay suficientes ejemplos de cada clase para 5 folds.")

    # Majority-class baseline provides a reference, not a deployable detector.
    majority = int(pd.Series(y_train).mode().iloc[0])
    baseline_pred = np.full(len(y_test), majority)
    baseline = {
        "modelo": "Dummy mayoritario",
        "accuracy": accuracy_score(y_test, baseline_pred),
        "precision_spam": precision_score(y_test, baseline_pred, zero_division=0),
        "recall_spam": recall_score(y_test, baseline_pred, zero_division=0),
        "f1_spam": f1_score(y_test, baseline_pred, zero_division=0),
        "roc_auc": None, "pr_auc_average_precision": None,
        "tiempo_entrenamiento_seg": 0.0,
        "tn": int(((y_test == 0) & (baseline_pred == 0)).sum()),
        "fp": int(((y_test == 0) & (baseline_pred == 1)).sum()),
        "fn": int(((y_test == 1) & (baseline_pred == 0)).sum()),
        "tp": int(((y_test == 1) & (baseline_pred == 1)).sum()),
    }

    nb = model_pipeline(MultinomialNB())
    start = time.perf_counter(); nb.fit(X_train, y_train); nb_time = time.perf_counter() - start
    nb_metrics, nb_probs = evaluate_model(nb, X_test, y_test, "Multinomial Naive Bayes", nb_time)

    logistic = model_pipeline(LogisticRegression(max_iter=2000, random_state=SEED))
    search = GridSearchCV(
        logistic,
        {"tfidf__ngram_range": [(1, 1), (1, 2)],
         # Scikit-learn 1.10 replaced C with alpha=1/C.
         "classifier__alpha": [10.0, 1.0, 0.2],
         "classifier__class_weight": [None, "balanced"]},
        scoring="average_precision", cv=cv_splits, n_jobs=-1, refit=True,
        return_train_score=False,
    )
    start = time.perf_counter(); search.fit(X_train, y_train); lr_time = time.perf_counter() - start
    improved = search.best_estimator_
    lr_metrics, lr_probs = evaluate_model(improved, X_test, y_test, "Regresión logística ajustada", lr_time)
    cv_table = pd.DataFrame(search.cv_results_).sort_values("rank_test_score")

    metrics = pd.DataFrame([baseline, nb_metrics, lr_metrics])
    metrics.to_csv(results_dir / "metricas.csv", index=False, encoding="utf-8-sig")
    cv_table[["params", "mean_test_score", "std_test_score", "rank_test_score"]].to_csv(
        results_dir / "validacion_cruzada.csv", index=False, encoding="utf-8-sig")
    predictions = pd.DataFrame({
        "message": X_test.to_numpy(), "real_spam": y_test,
        "nb_probability": nb_probs, "nb_prediction": (nb_probs >= .5).astype(int),
        "lr_probability": lr_probs, "lr_prediction": (lr_probs >= .5).astype(int),
    })
    predictions.to_csv(results_dir / "predicciones_prueba.csv", index=False, encoding="utf-8-sig")
    (results_dir / "auditoria_duplicados.json").write_text(
        json.dumps(duplicate_audit(data), indent=2, ensure_ascii=False), encoding="utf-8")
    config = {
        "semilla": SEED, "estrategia_particion": "Primer fold de StratifiedGroupKFold, 5 folds, shuffle=True",
        "grupo": "texto idéntico; se conservan registros repetidos",
        "seleccion": "GridSearchCV en entrenamiento; average precision; sin ajuste en test",
        "umbral": 0.5, "train_rows": int(len(train_idx)), "test_rows": int(len(test_idx)),
        "best_params": search.best_params_, "best_cv_average_precision": float(search.best_score_),
        "label_mapping": {"ham": 0, "spam": 1},
    }
    (results_dir / "configuracion.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    joblib.dump(improved, models_dir / "spamguard_logistic.joblib")
    _make_figures(data, metrics, y_test, nb_probs, lr_probs, results_dir / "figures")
    test_cases = run_test_cases(improved)
    test_cases.to_csv(results_dir / "pruebas_funcionales.csv", index=False, encoding="utf-8-sig")
    return {"metrics": metrics, "config": config, "duplicates": duplicate_audit(data),
            "model_path": str(models_dir / "spamguard_logistic.joblib"), "test_cases": test_cases}


def predict_one(model, text: str) -> dict:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Escriba un mensaje para analizar.")
    if len(text) > 5000:
        raise ValueError("El mensaje supera el máximo de 5.000 caracteres para esta demo.")
    probability = float(model.predict_proba([text])[0, 1])
    return {"label": "Spam probable" if probability >= 0.5 else "Legítimo probable",
            "spam_probability": probability, "threshold": 0.5}


def run_test_cases(model) -> pd.DataFrame:
    examples = [
        ("Legítimo cotidiano", "Hey, are we still meeting for lunch at 1?", "ham, esperado por contenido conversacional"),
        ("Promoción no solicitada", "Special offer! Buy now and save 50% today", "spam, esperado por promoción no solicitada"),
        ("Premio sospechoso", "Congratulations! You won a free prize. Call now to claim", "spam, esperado por señuelo de premio"),
        ("Finanzas legítimas", "Your bank statement is ready in the mobile app", "ham, solo para prueba; contenido financiero no basta para etiquetar"),
        ("Ambiguo", "Call me when you can", "sin etiqueta objetiva: caso exploratorio"),
        ("Español fuera de dominio", "Su paquete está retenido, confirme sus datos aquí", "fuera del idioma de entrenamiento; no inferir confiabilidad"),
    ]
    records = []
    for name, text, expected in examples:
        result = predict_one(model, text)
        records.append({"caso": name, "entrada": text, "expectativa_justificada": expected,
                        "resultado": result["label"], "probabilidad_spam": result["spam_probability"],
                        "estado": "Ejecutada; interpretación exploratoria, no verdad de referencia"})
    for name, text, expected in [("Vacío", "", "error esperado"),
                                 ("Excesivamente largo", "x" * 5001, "error esperado")]:
        try:
            result = predict_one(model, text)
            outcome, state = result["label"], "FALLO: debía rechazar la entrada"
        except ValueError as exc:
            outcome, state = str(exc), "Aprobada: validación de entrada"
        records.append({"caso": name, "entrada": text[:80], "expectativa_justificada": expected,
                        "resultado": outcome, "probabilidad_spam": None, "estado": state})
    return pd.DataFrame(records)


def _make_figures(data, metrics, y_test, nb_probs, lr_probs, folder: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay

    counts = data["label"].map({0: "Legítimo", 1: "Spam"}).value_counts().reindex(["Legítimo", "Spam"])
    fig, ax = plt.subplots(figsize=(7, 4)); counts.plot.bar(ax=ax, color=["#4f8a8b", "#e48363"])
    ax.set_title("Distribución de clases del conjunto SMS"); ax.set_ylabel("Mensajes"); ax.set_xlabel("")
    fig.tight_layout(); fig.savefig(folder / "distribucion_clases.png", dpi=180); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    RocCurveDisplay.from_predictions(y_test, nb_probs, name="Multinomial NB", ax=axes[0])
    RocCurveDisplay.from_predictions(y_test, lr_probs, name="Logística ajustada", ax=axes[0])
    PrecisionRecallDisplay.from_predictions(y_test, nb_probs, name="Multinomial NB", ax=axes[1])
    PrecisionRecallDisplay.from_predictions(y_test, lr_probs, name="Logística ajustada", ax=axes[1])
    axes[0].set_title("ROC"); axes[1].set_title("Precisión–recall")
    fig.tight_layout(); fig.savefig(folder / "curvas_modelos.png", dpi=180); plt.close(fig)

    for name, probs, file in [("Multinomial Naive Bayes", nb_probs, "matriz_nb.png"),
                              ("Regresión logística ajustada", lr_probs, "matriz_logistica.png")]:
        fig, ax = plt.subplots(figsize=(4.5, 4))
        ConfusionMatrixDisplay.from_predictions(y_test, probs >= .5, labels=[0, 1],
            display_labels=["Legítimo", "Spam"], cmap="Blues", colorbar=False, ax=ax)
        ax.set_title(name); fig.tight_layout(); fig.savefig(folder / file, dpi=180); plt.close(fig)

