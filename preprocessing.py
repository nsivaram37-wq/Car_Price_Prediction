import re
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class CarDataCleaner(BaseEstimator, TransformerMixin):
    def __init__(self, reference_year: int = 2026):
        self.reference_year = reference_year
        self.num_cols_to_parse = [
            "Distance",
            "engine_displacement",
            "engine_power",
            "door_count",
            "seat_count",
            "Vroom Audit Rating",
            "manufacture_year",
            "Age of car",
        ]

    @staticmethod
    def _extract_number(val) -> float:
        if pd.isna(val):
            return np.nan
        if isinstance(val, (int, float)):
            return float(val)
        cleaned = str(val).replace(",", "").strip()
        match = re.search(r"[-+]?\d*\.?\d+", cleaned)
        return float(match.group()) if match else np.nan

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        # Strip any leading/trailing spaces from CSV column headers (e.g., 'Distance ' -> 'Distance')
        df.columns = df.columns.str.strip()

        if "ID" in df.columns:
            df = df.drop(columns=["ID"])

        for col in self.num_cols_to_parse:
            if col in df.columns:
                df[col] = df[col].apply(self._extract_number)

        if "Age of car" in df.columns and "manufacture_year" in df.columns:
            df["Age of car"] = df["Age of car"].fillna(
                self.reference_year - df["manufacture_year"]
            )
            df = df.drop(columns=["manufacture_year"])
        elif "manufacture_year" in df.columns:
            df["Age of car"] = self.reference_year - df["manufacture_year"]
            df = df.drop(columns=["manufacture_year"])

        if "Age of car" in df.columns:
            df["Age of car"] = df["Age of car"].clip(lower=0, upper=40)
        if "Distance" in df.columns:
            df["Distance"] = df["Distance"].clip(lower=0)

        if "Owner Type" in df.columns:
            owner_map = {
                "first": "First",
                "1st": "First",
                "1": "First",
                "second": "Second",
                "2nd": "Second",
                "2": "Second",
                "third": "Third",
                "3rd": "Third",
                "3": "Third",
                "fourth & above": "Fourth & Above",
                "fourth": "Fourth & Above",
                "4": "Fourth & Above",
            }
            df["Owner Type"] = (
                df["Owner Type"]
                .astype(str)
                .str.strip()
                .str.lower()
                .map(owner_map)
                .fillna("First")
            )

        if "Distance" in df.columns and "Age of car" in df.columns:
            df["Km_Per_Year"] = df["Distance"] / np.maximum(df["Age of car"], 1.0)

        if "engine_power" in df.columns and "engine_displacement" in df.columns:
            df["Power_Per_CC"] = df["engine_power"] / np.maximum(
                df["engine_displacement"], 1.0
            )

        cat_cols = [
            "Maker",
            "model",
            "Location",
            "body_type",
            "transmission",
            "fuel_type",
        ]
        for col in cat_cols:
            if col in df.columns:
                df[col] = df[col].fillna("Unknown").astype(str).str.strip()

        return df