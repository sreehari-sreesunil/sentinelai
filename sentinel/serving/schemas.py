"""Request and response shapes for the fraud API.

The request is one transaction with exactly the 30 columns the model was trained on.
Pydantic validates it before our code runs: a missing column, an extra column or a
non-number gets an automatic 422 error, so the model never sees a malformed row.
"""

from pydantic import BaseModel, ConfigDict, create_model

from sentinel.data.split import FEATURES

# Build the class from the FEATURES list instead of typing 30 fields by hand, so the API
# schema and the training columns can never drift apart. `(float, ...)` = required float.
Transaction = create_model(
    "Transaction",
    __config__=ConfigDict(extra="forbid"),  # unknown keys are an error, not silently ignored
    **{name: (float, ...) for name in FEATURES},
)


class PredictResponse(BaseModel):
    request_id: str          # unique id; the same id goes into the prediction log
    fraud_probability: float  # predict_proba[:, 1], in [0, 1]
    is_fraud: bool           # fraud_probability >= threshold
    threshold: float
    model_version: str       # which registry version answered (changes after a promotion)


class HealthResponse(BaseModel):
    status: str              # "ok" or "no_model"
    model_name: str
    model_version: str | None
