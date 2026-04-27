import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer


class DataFrameEncoder:
    def __init__(self, ct: ColumnTransformer):
        self.ct = ct

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.ct.transform(df)