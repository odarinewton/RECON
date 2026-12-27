"""Stable public contracts and explicitly experimental research APIs."""

from recon.contracts import (
    Observation,
    ObservationSet,
    RelationEdge,
    RelationGraph,
    RepresentationSpec,
    RepresentedObservation,
)
from recon.extraction import (
    ExtractionError,
    ReluExtractionConfig,
    ReluExtractionResult,
    extract_one_hidden_relu,
)
from recon.inference.mlp import MLPArchitecture, MLPFitConfig, MLPFitResult, fit_mlp
from recon.relations import PairwiseRelationBuilder

__version__ = "0.2.0"

__all__ = [
    "ExtractionError",
    "MLPArchitecture",
    "MLPFitConfig",
    "MLPFitResult",
    "Observation",
    "ObservationSet",
    "PairwiseRelationBuilder",
    "ReluExtractionConfig",
    "ReluExtractionResult",
    "RelationEdge",
    "RelationGraph",
    "RepresentationSpec",
    "RepresentedObservation",
    "__version__",
    "extract_one_hidden_relu",
    "fit_mlp",
]
