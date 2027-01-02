"""Group measured kinks into neurons using relations between their local geometry.

A kink gives a point ``x`` and the unit gradient direction ``r`` of one neuron's
pre-activation there. On a flat patch of the neuron's boundary the plane
``r . x' + s = 0`` (with ``s = -r . x``) is the same for every kink, so kinks cluster
into *pieces*. Pieces of one neuron meet at the boundary of a known earlier unit
``h``: across ``h`` the neuron's pre-activation changes by a multiple of ``h`` itself, so
the planes of the two pieces and ``h`` are linearly dependent. That exact test, applied
to every pair of pieces and every known unit, is the edge relation of a graph whose
connected components are neurons.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from recon.extraction.features import ReluFeatureMap

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class Piece:
    """Kinks lying on one flat patch of a neuron boundary."""

    row: FloatArray  # (r, s) with r a unit normal: the plane r . x + s = 0
    point: FloatArray  # one measured kink on the patch
    normal: FloatArray  # unit gradient direction measured at ``point``
    count: int
    column: FloatArray | None = None  # output response to the slope jump at ``point``

    @property
    def signature(self) -> FloatArray:
        """Unit output response. A unit feeding a linear readout has the same one everywhere."""
        if self.column is None:
            raise ValueError("this piece was built without an output response")
        return np.asarray(self.column / np.linalg.norm(self.column))

    @property
    def plane(self) -> FloatArray:
        return np.asarray(self.row / np.linalg.norm(self.row))


def cluster_pieces(
    points: FloatArray,
    normals: FloatArray,
    tolerance: float,
    columns: FloatArray | None = None,
) -> list[Piece]:
    """Cluster kinks whose measured planes coincide; planes are compared up to sign."""
    rows = np.column_stack((normals, -np.einsum("nd,nd->n", normals, points)))
    planes = rows / np.linalg.norm(rows, axis=1, keepdims=True)
    representatives: list[FloatArray] = []
    members: list[list[int]] = []
    signs: list[list[float]] = []
    for index, plane in enumerate(planes):
        if representatives:
            stack = np.stack(representatives)
            distance = np.minimum(
                np.linalg.norm(stack - plane, axis=1), np.linalg.norm(stack + plane, axis=1)
            )
            nearest = int(np.argmin(distance))
            if distance[nearest] < tolerance:
                sign = 1.0 if float(stack[nearest] @ plane) >= 0.0 else -1.0
                members[nearest].append(index)
                signs[nearest].append(sign)
                continue
        representatives.append(plane)
        members.append([index])
        signs.append([1.0])
    pieces = []
    for group, group_signs in zip(members, signs, strict=True):
        first = group[0]
        averaged = np.mean([s * rows[i] for i, s in zip(group, group_signs, strict=True)], axis=0)
        averaged = averaged / np.linalg.norm(averaged[:-1])
        column = None if columns is None else columns[first]
        pieces.append(Piece(averaged, points[first], normals[first], len(group), column))
    return pieces


def unit_planes(rows: list[FloatArray], dimension: int) -> FloatArray:
    """Rows ``(r, s)`` as unit vectors, shaped (k, d + 1) even when ``rows`` is empty."""
    return np.array([row / np.linalg.norm(row) for row in rows]).reshape(-1, dimension + 1)


def coincides(plane: FloatArray, others: FloatArray, tolerance: float) -> bool:
    """Whether ``plane`` equals any row of ``others`` up to sign."""
    if len(others) == 0:
        return False
    distance = np.minimum(
        np.linalg.norm(others - plane, axis=1), np.linalg.norm(others + plane, axis=1)
    )
    return bool(distance.min() < tolerance)


def bend_components(
    planes: FloatArray,
    boundaries: FloatArray,
    tolerance: float,
    accept: Callable[[list[int]], bool] | None = None,
    signatures: FloatArray | None = None,
    signature_tolerance: float = 1e-4,
) -> list[list[int]]:
    """Connected components of pieces related by a bend across a known boundary.

    Pieces ``p`` and ``q`` are related across boundary ``h`` when ``q`` lies in the span of
    ``p`` and ``h``; equivalently their components orthogonal to ``h`` are parallel.
    """
    parent = list(range(len(planes)))

    def find(item: int) -> int:
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    agree = np.ones((len(planes), len(planes)), dtype=bool)
    if signatures is not None:
        gaps = np.linalg.norm(signatures[:, None, :] - signatures[None, :, :], axis=2)
        agree = gaps < signature_tolerance
        # With two or more outputs a shared response direction identifies the unit by itself.
        # With one output it is only a sign, which can veto a merge but never propose one.
        if signatures.shape[1] > 1:
            for a, b in zip(*np.nonzero(np.triu(agree, k=1)), strict=True):
                left, right = find(int(a)), find(int(b))
                # A first-layer unit seen where one later unit is active shares its
                # direction, so a proposed link must still leave a solvable system.
                if left == right or (
                    accept is not None
                    and not accept([i for i in range(len(planes)) if find(i) in (left, right)])
                ):
                    continue
                parent[left] = right

    for boundary in boundaries:
        residual = planes - np.outer(planes @ boundary, boundary)
        norms = np.linalg.norm(residual, axis=1)
        usable = np.flatnonzero(norms > tolerance)
        directions = residual[usable] / norms[usable, None]
        cosine = np.abs(directions @ directions.T)
        sine = np.sqrt(np.clip(1.0 - cosine**2, 0.0, None))
        for a, b in zip(*np.nonzero(np.triu(sine < tolerance, k=1)), strict=True):
            left, right = find(int(usable[a])), find(int(usable[b]))
            if left == right or not agree[usable[a], usable[b]]:
                continue
            if accept is not None and not accept(
                [i for i in range(len(planes)) if find(i) in (left, right)]
            ):
                continue
            parent[left] = right
    groups: dict[int, list[int]] = {}
    for index in range(len(planes)):
        groups.setdefault(find(index), []).append(index)
    return list(groups.values())


def neuron_subspace(
    pieces: list[Piece], feature_map: ReluFeatureMap, rank_tolerance: float
) -> FloatArray | None:
    """Basis (D, k) of every coefficient vector consistent with the neuron's pieces, or None.

    Each piece contributes ``c . F(x) = 0`` at its point and, from its measured normal,
    that the gradient of ``c . F`` is parallel to it. The solutions form a subspace whose
    dimension ``k`` is 1 when the pieces fix the neuron up to scale. A larger ``k`` means
    the boundary visits too few regions to pin the neuron down from kinks alone. None means
    the equations are inconsistent, as when pieces of different neurons were merged.
    """
    points = np.stack([piece.point for piece in pieces])
    normals = np.stack([piece.normal for piece in pieces])
    values, jacobian = feature_map.evaluate(points)
    projector = np.eye(points.shape[1]) - np.einsum("ni,nj->nij", normals, normals)
    gradient_rows = np.einsum("nij,nfj->nif", projector, jacobian)
    equations = np.concatenate((values[:, None, :], gradient_rows), axis=1)
    equations = equations.reshape(-1, feature_map.dimension)
    norms = np.linalg.norm(equations, axis=1)
    equations = equations[norms > 1e-12] / norms[norms > 1e-12, None]
    _, singular, right = np.linalg.svd(equations)
    rank = int(np.sum(singular > rank_tolerance * singular[0])) if len(singular) else 0
    if rank >= feature_map.dimension:
        return None
    return np.asarray(right[rank:].T)
