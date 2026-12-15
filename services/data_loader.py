from pathlib import Path

import pandas as pd
from sklearn.preprocessing import LabelEncoder


class DataSourceError(Exception):
    """Raised when the customer records cannot be used safely."""


class CustomerNotFoundError(Exception):
    """Raised when the requested customer number is absent."""


class DuplicateCustomerError(Exception):
    """Raised when a customer number maps to more than one record."""


class CustomerData:
    def __init__(self, path, customer_id_column, categorical_columns=()):
        self.path = Path(path)
        self.customer_id_column = customer_id_column
        self.label_encoders = {}
        if not self.path.is_file():
            raise DataSourceError(f"Customer CSV not found: {self.path}")
        try:
            self._records = pd.read_csv(
                self.path,
                dtype={self.customer_id_column: "string"},
                keep_default_na=True,
            )
        except (
            OSError,
            UnicodeDecodeError,
            ValueError,
            pd.errors.EmptyDataError,
            pd.errors.ParserError,
        ) as exc:
            raise DataSourceError("Customer CSV could not be read.") from exc
        if self.customer_id_column not in self._records.columns:
            raise DataSourceError(
                f"Customer CSV must contain '{self.customer_id_column}'."
            )
        for column in categorical_columns:
            if column not in self._records.columns:
                raise DataSourceError(
                    f"Customer CSV must contain categorical feature '{column}'."
                )
            try:
                encoder = LabelEncoder()
                encoder.fit(self._records[column])
            except (TypeError, ValueError) as exc:
                raise DataSourceError(
                    f"Categorical feature '{column}' could not be label-encoded."
                ) from exc
            self.label_encoders[column] = encoder

    @property
    def columns(self):
        return self._records.columns

    def find_customer(self, customer_number):
        matches = self._records.loc[
            self._records[self.customer_id_column].eq(customer_number)
        ]
        if matches.empty:
            raise CustomerNotFoundError
        if len(matches) > 1:
            raise DuplicateCustomerError
        return matches.iloc[0]
