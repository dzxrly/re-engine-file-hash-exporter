"""Read resource suffix versions from registration calls in an x86-64 executable."""

from __future__ import annotations

from dataclasses import dataclass
from mmap import ACCESS_READ, mmap
from pathlib import Path
from time import perf_counter

from ..constants import IGNORED_RESOURCE_EXTENSIONS
from .pe import PeImage
from .registration import decode_calls, find_register


@dataclass
class BinaryExtractionResult:
    source_path: Path
    source_kind: str
    method: str
    suffix_versions: dict[str, int]
    unresolved_dynamic_extensions: list[str]
    register_rva: int
    elapsed_seconds: float
    warnings: list[str]


def extract_binary(source_path: Path) -> BinaryExtractionResult:
    if source_path.suffix.lower() != ".exe":
        raise ValueError(f"Expected an executable (.exe) file: {source_path}")
    start = perf_counter()
    with source_path.open(mode="rb") as stream, mmap(
        fileno=stream.fileno(),
        length=0,
        access=ACCESS_READ,
    ) as data:
        image = PeImage(data=data)
        register = find_register(image=image)
        if register is None:
            raise ValueError(
                f"Resource registration function not found in {source_path}."
            )
        versions, unresolved, skipped = decode_calls(
            image=image,
            register=register,
        )
    versions = {
        name: version
        for name, version in versions.items()
        if name not in IGNORED_RESOURCE_EXTENSIONS
    }
    if not versions:
        raise ValueError(f"No RE Engine resource versions identified in {source_path}.")
    return BinaryExtractionResult(
        source_path=source_path,
        source_kind="exe",
        method="code",
        suffix_versions=versions,
        unresolved_dynamic_extensions=sorted(unresolved - IGNORED_RESOURCE_EXTENSIONS),
        register_rva=register,
        elapsed_seconds=perf_counter() - start,
        warnings=(
            [f"Unsupported argument loads at {skipped} registration call(s)."]
            if skipped
            else []
        ),
    )
