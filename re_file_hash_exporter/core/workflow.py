from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Callable

from .binary import BinaryExtractionResult, extract_binary
from .config.builder import merge_suffix_counts, read_suffix_map, write_config


def validate_executable_path(source_path: Path) -> None:
    if any(char in str(object=source_path) for char in "*?"):
        raise ValueError(
            f"Wildcards are not allowed in executable paths: {source_path}"
        )
    if not source_path.is_file():
        raise ValueError(f"Expected an existing regular file: {source_path}")
    if source_path.suffix.lower() != ".exe":
        raise ValueError(f"Expected an executable (.exe) file: {source_path}")


class ExportWorkflow:
    @staticmethod
    def run_binary_export(
        source_path: Path,
        output_path: Path,
        merge_config_path: Path | None = None,
        progress: Callable[[str], None] | None = None,
    ) -> BinaryExtractionResult:
        validate_executable_path(source_path=source_path)
        protected = {".exe", ".dmp", ".pak"}
        if (
            output_path.suffix.lower() in protected
            or output_path.resolve().suffix.lower() in protected
            or (output_path.exists() and output_path.samefile(other_path=source_path))
        ):
            raise ValueError("Choose a config output separate from the game binaries.")
        if progress:
            progress(f"Reading registered resource versions from {source_path}")
        result = extract_binary(source_path=source_path)
        current = {
            name: Counter({version: 1})
            for name, version in result.suffix_versions.items()
        }
        if progress:
            recovered = len(current)
            registered = recovered + len(result.unresolved_dynamic_extensions)
            progress(
                f"Recovered versions for {recovered}/{registered} identified registered extensions in {result.elapsed_seconds:.2f} s."
            )
            if result.unresolved_dynamic_extensions:
                progress(
                    "Unresolved dynamic versions (.bss): "
                    + ", ".join(result.unresolved_dynamic_extensions)
                    + ". Use an initialized *_dump.exe to recover them."
                )
            for warning in result.warnings:
                progress(f"Warning: {warning}")

        if merge_config_path is not None:
            historical = read_suffix_map(path=merge_config_path)
            additional = sum(
                len(set(versions) - {result.suffix_versions.get(name)})
                for name, versions in historical.items()
            )
            current = merge_suffix_counts(
                current,
                historical,
            )
            if progress:
                progress(
                    f"Merged {additional} additional historical extension/version pair(s) from {merge_config_path}."
                )
        write_config(
            output_path=output_path,
            suffix_counts=current,
        )
        if progress:
            progress(f"Wrote config: {output_path.resolve()}")
        return result
