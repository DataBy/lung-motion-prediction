"""Versioned, framework-independent description of an exported model (the artifact contract)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

CONTRACT_VERSION = "1.0"


class TensorSpec(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    shape: list[str | int]
    dtype: str
    description: str


class ModelContract(BaseModel):
    """Everything an external application needs to run the model without the training code."""

    model_config = ConfigDict(frozen=True)

    contract_version: str = CONTRACT_VERSION
    model_name: str = "lung-motion-prediction"
    model_version: str
    architecture: Literal["lstm", "gru"]
    # Safety and scope attributes are part of the contract on purpose.
    research_only: bool = True
    clinical_validation: bool = False
    autonomous_surgery_supported: bool = False

    inputs: list[TensorSpec]
    outputs: list[TensorSpec]
    input_steps: int
    prediction_steps: int
    n_vertices: int
    n_components: int
    n_surface_points: int
    has_faces: bool

    coordinate_system: str | None
    spatial_units: str | None
    spatial_units_verified: bool
    time_step_s: float | None
    time_step_source: str | None

    preprocessing: list[str]
    postprocessing: list[str]
    supported_topology: str
    reference_geometry_requirements: str
    limitations: list[str]
    onnx_validation: dict[str, float | bool | str] = Field(default_factory=dict)
