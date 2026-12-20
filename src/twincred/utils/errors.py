"""
Standardized error codes and typed exceptions for TwinCred-FL.
Enforces fail-closed behavior across all validation and execution steps.
"""

from enum import Enum
from typing import Optional


class ErrorCode(str, Enum):
    # System & Protocol Errors (100-199)
    CONFIG_INVALID = "TC-101"
    AUTHENTICATION_FAILED = "TC-102"
    NON_FINITE_WEIGHTS = "TC-103"
    SHAPE_MISMATCH = "TC-104"
    STATE_HASH_MISMATCH = "TC-105"
    PROTOCOL_INCOMPATIBLE = "TC-106"

    # Reference & Calibration Errors (200-299)
    REFERENCE_MISSING = "TC-201"
    REFERENCE_CLASS_DEFICIT = "TC-202"
    CALIBRATION_COLLAPSED = "TC-203"
    PROBE_EVAL_ERROR = "TC-204"
    GUARD_EVAL_ERROR = "TC-205"

    # Twin & Credibility Errors (300-399)
    TWIN_NOT_INITIALIZED = "TC-301"
    TWIN_DESYNCHRONIZED = "TC-302"
    INSUFFICIENT_OBSERVATIONS = "TC-303"
    CREDIBILITY_UNDERFLOW = "TC-304"
    INSUFFICIENT_ELIGIBLE = "TC-305"

    # Aggregation & Guard Errors (400-499)
    GUARD_BACKTRACKING_FAILED = "TC-401"
    AGGREGATE_REJECTED = "TC-402"
    CHECKPOINT_COMMIT_FAILED = "TC-403"
    ROLLBACK_FAILED = "TC-404"

    # Dataset & Partition Errors (500-599)
    DATASET_NOT_FOUND = "TC-501"
    SCHEMA_VIOLATION = "TC-502"
    UNKNOWN_LABEL = "TC-503"
    LEAKAGE_DETECTED = "TC-504"
    PARTITION_FAILED = "TC-505"


class TwinCredError(Exception):
    """Base exception for all TwinCred-FL domain errors."""

    def __init__(self, message: str, code: ErrorCode, details: Optional[dict] = None):
        super().__init__(f"[{code.value}] {message}")
        self.message = message
        self.code = code
        self.details = details or {}


class FailClosedError(TwinCredError):
    """Raised when safety invariants fail, forcing an atomic round abort."""
    pass


class IntegrityError(TwinCredError):
    """Raised when tensor or hash integrity checks fail."""
    pass


class ProvenanceError(TwinCredError):
    """Raised when dataset, split, or reference set provenance is broken."""
    pass
