"""The vehicle counter as an MLflow pyfunc model.

Logging the detector this way makes every registered version runnable on its own:
``mlflow.pyfunc.load_model("models:/caurong-vehicle-counter@champion")`` returns a
model whose ``predict`` takes a table with one JPEG per row (column ``image``) and
returns the vehicles counted in the zone for each frame. The weights travel as an
artifact and the detector code with the model (``code_paths``).
"""

from __future__ import annotations

import mlflow
import numpy as np
import pandas as pd
from mlflow.models import ModelSignature
from mlflow.types import ColSpec, Schema

COUNT_COLUMNS = ("car", "motorbike", "bus", "truck")
SIGNATURE = ModelSignature(
    inputs=Schema([ColSpec("binary", "image")]),
    outputs=Schema([ColSpec("long", name) for name in COUNT_COLUMNS]),
)


class VehicleCounter(mlflow.pyfunc.PythonModel):
    """Counts cars, motorbikes, buses and trucks in the counting zone of each frame."""

    def load_context(self, context) -> None:
        """Load the weights with the thresholds the model was registered with."""
        from inference_service.detector import VehicleDetector

        config = context.model_config or {}
        self.detector = VehicleDetector(
            context.artifacts["weights"], class_confidence=config.get("class_confidence")
        )

    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
        """Decode every JPEG in the ``image`` column and count the vehicles in the zone."""
        from inference_service.detector import decode_image

        images = [decode_image(bytes(raw)) for raw in model_input["image"]]
        results = self.detector.detect_many(images) if images else []
        return pd.DataFrame(
            [[r.roi_counts[c] for c in COUNT_COLUMNS] for r in results], columns=list(COUNT_COLUMNS)
        ).astype(np.int64)
