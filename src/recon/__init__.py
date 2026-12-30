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
    ACTIVATIONS,
    ActivationSpec,
    DeepExtractionError,
    DeepReluConfig,
    DeepReluResult,
    ExtractionError,
    FailureReport,
    OrientationResult,
    Reflection,
    ReluExtractionConfig,
    ReluExtractionResult,
    extract_one_hidden_relu,
    extract_relu_network,
    recover_last_layer_orientations,
)
from recon.inference.mlp import MLPArchitecture, MLPFitConfig, MLPFitResult, fit_mlp
from recon.relations import PairwiseRelationBuilder

__version__ = "0.2.0"

__all__ = [
    "ACTIVATIONS",
    "ActivationSpec",
    "DeepExtractionError",
    "DeepReluConfig",
    "DeepReluResult",
    "ExtractionError",
    "FailureReport",
    "MLPArchitecture",
    "MLPFitConfig",
    "MLPFitResult",
    "Observation",
    "ObservationSet",
    "OrientationResult",
    "PairwiseRelationBuilder",
    "Reflection",
    "ReluExtractionConfig",
    "ReluExtractionResult",
    "RelationEdge",
    "RelationGraph",
    "RepresentationSpec",
    "RepresentedObservation",
    "__version__",
    "extract_one_hidden_relu",
    "extract_relu_network",
    "fit_mlp",
    "recover_last_layer_orientations",
]
