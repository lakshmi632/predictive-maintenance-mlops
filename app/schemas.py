from typing import Literal
from pydantic import BaseModel, Field


class SensorReading(BaseModel):
    product_type: Literal["L", "M", "H"] = Field(
        ..., description="Product quality variant: L (Low), M (Medium), or H (High)"
    )
    air_temperature: float = Field(..., gt=250.0, lt=350.0, description="Air temperature in Kelvin")
    process_temperature: float = Field(..., gt=250.0, lt=350.0, description="Process temperature in Kelvin")
    rotational_speed: int = Field(..., gt=0, lt=5000, description="Rotational speed in rpm")
    torque: float = Field(..., gt=0.0, lt=150.0, description="Torque in Nm")
    tool_wear: int = Field(..., ge=0, lt=500, description="Tool wear in minutes")


class PredictionResponse(BaseModel):
    failure_probability: float
    failure_predicted: bool
    threshold_used: float
    risk_level: Literal["LOW", "MODERATE", "HIGH"]