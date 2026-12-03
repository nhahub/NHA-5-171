"""Request and response schemas for the prediction API."""
import math
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    StrictFloat,
    model_validator,
)
from src.config import ALL_COLS

class PredictionRequest(BaseModel):
    """Raw sensor history for a single engine."""
    model_config = ConfigDict(extra="forbid")
    engine_id: StrictInt = Field(gt=0)
    current_cycle: StrictInt = Field(gt=0)
    history: list[dict[str, StrictInt | StrictFloat]] = Field(
        min_length=1,
        max_length=10000
    )

    @model_validator(mode="after")
    def validate_history(self):
        required_columns = set(ALL_COLS)
        for index, row in enumerate(self.history):
            # Check that all required raw columns are present
            missing = required_columns - set(row)
            unexpected = set(row) - required_columns
            if missing:
                raise ValueError(
                    f"Reading {index + 1}: missing columns {sorted(missing)}"
                )
            if unexpected:
                raise ValueError(
                    f"Reading {index + 1}: unexpected columns "
                    f"{sorted(unexpected)}"
                )

            # Reject missing or non-finite numerical values
            for column, value in row.items():
                if not math.isfinite(value):
                    raise ValueError(
                        f"Invalid value in {column} at reading {index + 1}"
                    )

            # All readings must belong to the selected engine
            if row["unit"] != self.engine_id:
                raise ValueError(
                    "All readings must belong to the selected engine."
                )

            # History must start at cycle 1 and remain consecutive
            expected_cycle = index + 1
            if row["cycle"] != expected_cycle:
                raise ValueError(
                    "History must contain consecutive cycles starting at 1."
                )

        # The final reading must match the requested current cycle
        if len(self.history) != self.current_cycle:
            raise ValueError(
                "Sensor history must end at the specified current cycle."
            )
        return self


class PredictionResponse(BaseModel):
    """Failure prediction and maintenance recommendation."""
    engine_id: int
    current_cycle: int

    failure_probability: float = Field(ge=0, le=1)
    threshold: float = Field(ge=0, le=1)

    predicted_class: int
    maintenance_alert: bool
    recommendation: str

    estimated_rul: float

    model_name: str
    model_version: str