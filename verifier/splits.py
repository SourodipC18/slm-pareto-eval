"""Schema-disjoint Train / Validation / Test split enforcement."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Protocol, TypeVar


class HasSchemaAndSplit(Protocol):
    schema_id: str
    split: str


T = TypeVar("T", bound=HasSchemaAndSplit)


def assert_schema_disjoint(
    train_items: Iterable[HasSchemaAndSplit],
    val_items: Iterable[HasSchemaAndSplit],
    test_items: Iterable[HasSchemaAndSplit],
) -> dict[str, list[str]]:
    """Verify zero schema_id overlap across train, val, and test splits."""
    train_schemas = {item.schema_id for item in train_items}
    val_schemas = {item.schema_id for item in val_items}
    test_schemas = {item.schema_id for item in test_items}

    overlaps = {
        "train_val": sorted(train_schemas & val_schemas),
        "train_test": sorted(train_schemas & test_schemas),
        "val_test": sorted(val_schemas & test_schemas),
    }
    non_empty = {k: v for k, v in overlaps.items() if v}
    if non_empty:
        raise ValueError(f"Schema leakage detected across splits: {non_empty}")

    return {
        "train": sorted(train_schemas),
        "val": sorted(val_schemas),
        "test": sorted(test_schemas),
    }


def build_schema_disjoint_splits(items: Sequence[T]) -> tuple[list[T], list[T], list[T]]:
    """Partition items by their assigned split and verify strict schema disjointness."""
    train = [item for item in items if item.split == "train"]
    val = [item for item in items if item.split == "val"]
    test = [item for item in items if item.split == "test"]
    assert_schema_disjoint(train, val, test)
    return train, val, test
