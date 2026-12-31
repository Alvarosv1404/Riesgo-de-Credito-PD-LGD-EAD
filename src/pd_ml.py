"""Benchmark de Machine Learning para PD: LightGBM con preprocesamiento sklearn."""
from __future__ import annotations

import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.utils import SEED


def separar_tipos(
    df: pd.DataFrame, variables: list[str]
) -> tuple[list[str], list[str]]:
    numericas = [v for v in variables if pd.api.types.is_numeric_dtype(df[v])]
    categoricas = [v for v in variables if v not in numericas]
    return numericas, categoricas


def preparar_para_ml(df: pd.DataFrame, variables: list[str]) -> pd.DataFrame:
    """Convierte textos pyarrow a object y rellena nulos para LightGBM/sklearn."""
    X = df[variables].copy()
    numericas, categoricas = separar_tipos(X, variables)
    for col in numericas:
        X[col] = pd.to_numeric(X[col], errors="coerce").astype("float64")
    for col in categoricas:
        X[col] = X[col].astype("object").fillna("__MISSING__").astype(str)
    return X


def construir_pipeline_lgbm(
    numericas: list[str],
    categoricas: list[str],
    n_estimators: int = 200,
    learning_rate: float = 0.05,
    num_leaves: int = 31,
    min_child_samples: int = 200,
) -> Pipeline:
    """Pipeline reproducible; no usa la muestra de prueba para early stopping."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), numericas),
            (
                "cat",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categoricas,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )
    modelo = LGBMClassifier(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        num_leaves=num_leaves,
        min_child_samples=min_child_samples,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        random_state=SEED,
        n_jobs=-1,
        verbose=-1,
    )
    return Pipeline([("prep", preprocessor), ("modelo", modelo)])


def entrenar_lightgbm(
    df_train: pd.DataFrame, y_train: pd.Series, variables: list[str]
) -> Pipeline:
    numericas, categoricas = separar_tipos(df_train, variables)
    X_train = preparar_para_ml(df_train, variables)
    pipeline = construir_pipeline_lgbm(numericas, categoricas)
    pipeline.fit(X_train, y_train)
    return pipeline
