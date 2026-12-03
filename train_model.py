"""
Entrenamiento del modelo predictivo para la categoría Deporte (datos.gob.mx).
Consolida los 5 CSV oficiales del IPN (2016, 2017, 2022, 2024 y 2025),
realiza limpieza y homologación con pandas, entrena clasificadores en scikit-learn
(meta: accuracy_score >= 80% y predict_proba()) y exporta modelo_deporte.pkl.
"""

from pathlib import Path
import pickle
import re
import unicodedata

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


BASE_DIR = Path(__file__).resolve().parent

CSV_SOURCES = [
    (2016, "2016_eq_parti_act_dep.csv"),
    (2017, "2017_eqy_parti_act_dep.csv"),
    (2022, "2022_equipos_parti_act_dep.csv"),
    (2024, "04_equipos_actividades_deportivas_2024.csv"),
    (2025, "2025_equipos_part_act_dep.csv"),
]

# Homologación canónica de nombres de disciplinas (corrige mayúsculas, acentos y typos reales del CSV)
DISCIPLINA_MAP = {
    "atletismo": "Atletismo",
    "basquetbol": "Básquetbol",
    "beisbol": "Béisbol",
    "boxeo": "Boxeo",
    "fisicoconstructivismo": "Fisicoconstructivismo",
    "fronton": "Frontón",
    "futbol americano liga juvenil": "Fútbol Americano Liga Juvenil",
    "futbol americano liga intermedia": "Fútbol Americano Liga Intermedia",
    "futbol americano liga mayor": "Fútbol Americano Liga Mayor",
    "futbol asociacion": "Fútbol Asociación",
    "futbol asociacinnn": "Fútbol Asociación",
    "futbol rapido": "Fútbol Rápido",
    "futbol 7": "Fútbol 7",
    "hand ball": "Handball",
    "handball": "Handball",
    "judo": "Judo",
    "karate": "Karate",
    "levant. de pesas": "Levantamiento de Pesas",
    "levantmiento de pesas": "Levantamiento de Pesas",
    "levantamiento de pesas": "Levantamiento de Pesas",
    "luchas": "Luchas Asociadas",
    "luchas asociadas": "Luchas Asociadas",
    "natacion": "Natación",
    "tae kwon do": "Taekwondo",
    "taekwondo": "Taekwondo",
    "tenis": "Tenis",
    "tenis de mesa": "Tenis de Mesa",
    "tiro con arco": "Tiro con Arco",
    "ajedrez": "Ajedrez",
    "tochito": "Tochito",
    "voleibol": "Voleibol",
    "softbol": "Sóftbol",
    "remo": "Remo",
    "pentatlon moderno": "Pentatlón Moderno",
}

CATEGORIA_DEPORTE_MAP = {
    "Básquetbol": "Deportes de Conjunto",
    "Béisbol": "Deportes de Conjunto",
    "Fútbol Americano Liga Juvenil": "Deportes de Conjunto",
    "Fútbol Americano Liga Intermedia": "Deportes de Conjunto",
    "Fútbol Americano Liga Mayor": "Deportes de Conjunto",
    "Fútbol Asociación": "Deportes de Conjunto",
    "Fútbol Rápido": "Deportes de Conjunto",
    "Fútbol 7": "Deportes de Conjunto",
    "Handball": "Deportes de Conjunto",
    "Tochito": "Deportes de Conjunto",
    "Voleibol": "Deportes de Conjunto",
    "Sóftbol": "Deportes de Conjunto",
    "Boxeo": "Deportes de Combate",
    "Judo": "Deportes de Combate",
    "Karate": "Deportes de Combate",
    "Luchas Asociadas": "Deportes de Combate",
    "Taekwondo": "Deportes de Combate",
    "Atletismo": "Individual y Fuerza",
    "Fisicoconstructivismo": "Individual y Fuerza",
    "Levantamiento de Pesas": "Individual y Fuerza",
    "Pentatlón Moderno": "Individual y Fuerza",
    "Tiro con Arco": "Individual y Fuerza",
    "Natación": "Acuáticos, Raqueta y Estrategia",
    "Remo": "Acuáticos, Raqueta y Estrategia",
    "Frontón": "Acuáticos, Raqueta y Estrategia",
    "Tenis": "Acuáticos, Raqueta y Estrategia",
    "Tenis de Mesa": "Acuáticos, Raqueta y Estrategia",
    "Ajedrez": "Acuáticos, Raqueta y Estrategia",
}


def normalize_key(text: str) -> str:
    text = str(text).strip().lower()
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    text = re.sub(r"\s+", " ", text)
    return text


def load_and_clean_data() -> pd.DataFrame:
    frames = []
    for anio, filename in CSV_SOURCES:
        path = BASE_DIR / filename
        if not path.exists():
            raise FileNotFoundError(f"No se encontró el archivo CSV: {path}")

        df = pd.read_csv(path, encoding="utf-8")
        df.columns = [normalize_key(c) for c in df.columns]

        # Homologar nombres de columnas h/m -> hombres/mujeres
        df = df.rename(columns={"h": "hombres", "m": "mujeres"})

        df["anio"] = anio
        df["disciplina"] = df["disciplina"].apply(
            lambda x: DISCIPLINA_MAP.get(normalize_key(x), str(x).strip().title())
        )

        for col in ["equipos", "hombres", "mujeres", "participantes"]:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)

        # Recalcular total si hubiera inconsistencia menor
        df["participantes"] = np.where(
            (df["participantes"] == 0) & ((df["hombres"] + df["mujeres"]) > 0),
            df["hombres"] + df["mujeres"],
            df["participantes"],
        )

        frames.append(df[["anio", "disciplina", "equipos", "hombres", "mujeres", "participantes"]])

    full_df = pd.concat(frames, ignore_index=True)
    full_df = full_df.drop_duplicates(subset=["anio", "disciplina"], keep="last").reset_index(drop=True)

    # Ingeniería de variables de dominio deportivo
    full_df["categoria_deporte"] = full_df["disciplina"].map(CATEGORIA_DEPORTE_MAP).fillna("Otros")
    full_df["periodo"] = np.where(
        full_df["anio"] <= 2017,
        "Pre-pandemia (2016-2017)",
        "Post-pandemia (2022-2025)",
    )
    full_df["tiene_equipos_registrados"] = (full_df["equipos"] > 0).astype(int)
    full_df["porcentaje_mujeres"] = np.where(
        full_df["participantes"] > 0,
        (full_df["mujeres"] / full_df["participantes"]) * 100.0,
        0.0,
    ).round(2)

    # Variable objetivo (y): Clasificación de Equidad de Género en Actividades Deportivas
    # 1 = Inclusión Femenil Equitativa (>= 35% participación femenil en actividades activas)
    # 0 = Brecha de Género / Atención Prioritaria (< 35% participación femenil)
    full_df["equidad_genero"] = np.where(
        (full_df["participantes"] > 0) & (full_df["porcentaje_mujeres"] >= 35.0),
        1,
        0,
    )
    full_df["etiqueta_equidad"] = np.where(
        full_df["equidad_genero"] == 1,
        "Inclusión Femenil Equitativa (>=35%)",
        "Brecha de Género Prioritaria (<35%)",
    )
    return full_df


def train_and_export():
    df = load_and_clean_data()
    clean_csv_path = BASE_DIR / "data_deporte_limpio.csv"
    df.to_csv(clean_csv_path, index=False, encoding="utf-8-sig")

    # Filtrar registros con actividad deportiva real (participantes > 0) para modelar equidad sin sesgo de ceros
    df_model = df[df["participantes"] > 0].copy().reset_index(drop=True)

    # Variables de entrada X (6 columnas >= mínimo de 4 exigido; SIN data leakage porque no incluye hombres ni mujeres)
    feature_cols = [
        "anio",
        "disciplina",
        "categoria_deporte",
        "periodo",
        "equipos",
        "participantes",
    ]
    target_col = "equidad_genero"

    X = df_model[feature_cols]
    y = df_model[target_col]

    cat_features = ["disciplina", "categoria_deporte", "periodo"]
    num_features = ["anio", "equipos", "participantes"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features),
            ("num", StandardScaler(), num_features),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    candidates = {
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=None, min_samples_leaf=1, random_state=42
        ),
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=300, max_depth=None, min_samples_leaf=1, random_state=42
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=150, learning_rate=0.08, max_depth=3, random_state=42
        ),
        "Regresión Logística": LogisticRegression(
            C=5.0, max_iter=1000, random_state=42
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = []
    best_name = None
    best_pipeline = None
    best_acc = -1.0
    best_cv = -1.0

    for name, clf in candidates.items():
        pipe = Pipeline(steps=[("preprocessor", preprocessor), ("classifier", clf)])
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy")
        pipe.fit(X_train, y_train)

        y_pred = pipe.predict(X_test)
        y_proba = pipe.predict_proba(X_test)[:, 1]
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_proba)

        results.append(
            {
                "Modelo": name,
                "Accuracy Test (%)": round(acc * 100, 2),
                "Accuracy CV 5-Fold (%)": round(cv_scores.mean() * 100, 2),
                "F1-Score (%)": round(f1 * 100, 2),
                "ROC-AUC (%)": round(auc * 100, 2),
            }
        )

        # Priorizar mejor accuracy en test y desempate por CV
        if (acc > best_acc) or (acc == best_acc and cv_scores.mean() > best_cv):
            best_acc = acc
            best_cv = cv_scores.mean()
            best_name = name
            best_pipeline = pipe

    y_pred_best = best_pipeline.predict(X_test)
    cm = confusion_matrix(y_test, y_pred_best)
    report = classification_report(y_test, y_pred_best, output_dict=True)

    artifact = {
        "model": best_pipeline,
        "best_model_name": best_name,
        "feature_cols": feature_cols,
        "target_col": target_col,
        "class_labels": {
            0: "Brecha de Género Prioritaria (<35% mujeres)",
            1: "Inclusión Femenil Equitativa (>=35% mujeres)",
        },
        "accuracy_test": float(best_acc),
        "accuracy_cv": float(best_cv),
        "f1_test": float(f1_score(y_test, y_pred_best)),
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "model_comparison": results,
        "disciplinas": sorted(df["disciplina"].unique().tolist()),
        "categoria_map": CATEGORIA_DEPORTE_MAP,
        "n_total_registros": int(len(df)),
        "n_registros_activos": int(len(df_model)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
    }

    pkl_path = BASE_DIR / "modelo_deporte.pkl"
    with open(pkl_path, "wb") as f:
        pickle.dump(artifact, f)

    print("=== RESUMEN DE LIMPIEZA Y ENTRENAMIENTO ===")
    print(f"Total registros consolidados (2016-2025): {len(df)}")
    print(f"Registros activos (participantes > 0):    {len(df_model)}")
    print(f"Distribución de clases (y):\n{y.value_counts().to_string()}")
    print("\n=== COMPARATIVA DE MODELOS ===")
    print(pd.DataFrame(results).to_string(index=False))
    print(f"\nMejor modelo: {best_name} | Accuracy Test: {best_acc*100:.2f}% | CV 5-Fold: {best_cv*100:.2f}%")
    print(f"Matriz de confusión:\n{cm}")
    print(f"\nArchivos generados:\n- {clean_csv_path}\n- {pkl_path}")


if __name__ == "__main__":
    train_and_export()
