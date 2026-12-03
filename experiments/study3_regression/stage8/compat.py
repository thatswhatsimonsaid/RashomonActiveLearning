"""Stage 8 only. Does not change Stage 6 or Stage 7 fits.

sklearn 1.9 removed BaseEstimator._validate_data. Stage 6 patches
SORTDRegressor. KThresholdBinarizer is a different class and raised
AttributeError on one Stage 7 replication. Stage 8 workers patch it too,
and only when the attribute is missing.
"""

from __future__ import annotations


def patch_binarizer():
    from sklearn.utils.validation import check_array
    from pysortd.binarizer import KThresholdBinarizer

    def _validate_data(self, X, y="no_validation", **check_params):
        check_params.pop("reset", None)
        return check_array(X, **check_params)

    if not hasattr(KThresholdBinarizer, "_validate_data"):
        KThresholdBinarizer._validate_data = _validate_data
    return KThresholdBinarizer
