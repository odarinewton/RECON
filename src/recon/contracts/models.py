"""Canonical, implementation-independent data contracts for RECON."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import NDArray

FloatVector = NDArray[np.float64]


def _vector(value: Any, *, name: str) -> FloatVector:
    """Return a defensive, finite, read-only float64 vector copy."""
    result = np.array(value, dtype=np.float64, copy=True)
    if result.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional vector; got shape {result.shape}")
    if result.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must contain only finite values")
    result.setflags(write=False)
    return result


@dataclass(frozen=True, slots=True)
class Observation:
    """One raw black-box input/output observation and its provenance."""

    observation_id: str
    input_value: Any
    output_value: Any
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.observation_id.strip():
            raise ValueError("observation_id must not be blank")
        object.__setattr__(self, "input_value", deepcopy(self.input_value))
        object.__setattr__(self, "output_value", deepcopy(self.output_value))
        object.__setattr__(self, "metadata", MappingProxyType(deepcopy(dict(self.metadata))))


@dataclass(frozen=True, slots=True)
class ObservationSet:
    """An ordered collection of observations with unique identifiers."""

    observations: tuple[Observation, ...]

    def __post_init__(self) -> None:
        values = tuple(self.observations)
        if not values:
            raise ValueError("ObservationSet must contain at least one observation")
        ids = [item.observation_id for item in values]
        if len(ids) != len(set(ids)):
            raise ValueError("observation_id values must be unique within an ObservationSet")
        object.__setattr__(self, "observations", values)

    @property
    def ids(self) -> tuple[str, ...]:
        return tuple(item.observation_id for item in self.observations)


@dataclass(frozen=True, slots=True)
class RepresentationSpec:
    """Declared semantics of a numerical coordinate system."""

    representation_id: str
    version: str
    dimension: int
    coordinate_system: str
    provenance: str
    transform_description: str

    def __post_init__(self) -> None:
        for name in (
            "representation_id",
            "version",
            "coordinate_system",
            "provenance",
            "transform_description",
        ):
            if not getattr(self, name).strip():
                raise ValueError(f"{name} must not be blank")
        if self.dimension < 1:
            raise ValueError("dimension must be a positive integer")


@dataclass(frozen=True, slots=True)
class RepresentedObservation:
    """An observation represented in explicitly named input/output spaces."""

    observation_id: str
    input_vector: FloatVector
    output_vector: FloatVector
    input_representation_id: str
    output_representation_id: str

    def __post_init__(self) -> None:
        if not self.observation_id.strip():
            raise ValueError("observation_id must not be blank")
        object.__setattr__(self, "input_vector", _vector(self.input_vector, name="input_vector"))
        object.__setattr__(self, "output_vector", _vector(self.output_vector, name="output_vector"))
        if not self.input_representation_id.strip() or not self.output_representation_id.strip():
            raise ValueError("representation identifiers must not be blank")


@dataclass(frozen=True, slots=True)
class RelationEdge:
    """Directed empirical secant from one represented observation to another."""

    source_id: str
    target_id: str
    input_delta: FloatVector
    output_delta: FloatVector

    def __post_init__(self) -> None:
        if self.source_id == self.target_id:
            raise ValueError("self-edges are not stored in the pairwise relation graph")
        object.__setattr__(self, "input_delta", _vector(self.input_delta, name="input_delta"))
        object.__setattr__(self, "output_delta", _vector(self.output_delta, name="output_delta"))


@dataclass(frozen=True, slots=True)
class RelationGraph:
    """Observation nodes and directed pairwise secant edges."""

    node_ids: tuple[str, ...]
    edges: tuple[RelationEdge, ...]
    input_representation_id: str
    output_representation_id: str
    input_dimension: int
    output_dimension: int

    def __post_init__(self) -> None:
        nodes = tuple(self.node_ids)
        edges = tuple(self.edges)
        if len(nodes) != len(set(nodes)) or not nodes:
            raise ValueError("node_ids must be non-empty and unique")
        node_set = set(nodes)
        if not self.input_representation_id.strip() or not self.output_representation_id.strip():
            raise ValueError("graph representation identifiers must not be blank")
        if self.input_dimension < 1 or self.output_dimension < 1:
            raise ValueError("graph dimensions must be positive")
        edge_keys = [(edge.source_id, edge.target_id) for edge in edges]
        if len(edge_keys) != len(set(edge_keys)):
            raise ValueError("duplicate directed edges are not permitted")
        for edge in edges:
            if edge.source_id not in node_set or edge.target_id not in node_set:
                raise ValueError("every edge endpoint must exist in node_ids")
            if edge.input_delta.size != self.input_dimension:
                raise ValueError("edge input_delta dimension does not match graph")
            if edge.output_delta.size != self.output_dimension:
                raise ValueError("edge output_delta dimension does not match graph")
        object.__setattr__(self, "node_ids", nodes)
        object.__setattr__(self, "edges", edges)

    @property
    def edge_count(self) -> int:
        return len(self.edges)
