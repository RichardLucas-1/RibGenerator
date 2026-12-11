"""Minimum Rhino-independent semantic identity for V0.4-F Rib realizations."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RibSemanticIdentity:
    """Application-owned identity within one active logical-model lineage."""

    identity_namespace: str
    rib_id: str
    nominal_path_id: str

    def __post_init__(self) -> None:
        for name in ("identity_namespace", "rib_id", "nominal_path_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty application-owned string.")
