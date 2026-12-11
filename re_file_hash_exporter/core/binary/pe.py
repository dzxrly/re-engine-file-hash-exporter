"""The PE32+ headers and address translations needed by the resource registry."""

from __future__ import annotations

import re
from dataclasses import dataclass
from mmap import mmap
from struct import unpack_from

_EXTENSION = re.compile(pattern=rb"(?:[A-Za-z]\x00)(?:[A-Za-z0-9_]\x00)*\x00\x00")


@dataclass(frozen=True)
class PeSection:
    name: str
    virtual_addr: int
    virtual_size: int
    raw_ptr: int
    raw_size: int
    flags: int

    @property
    def executable(self) -> bool:
        return bool(self.flags & 0x20000000)


class PeImage:
    def __init__(self, data: bytes | bytearray | mmap) -> None:
        self.data = data
        if len(data) < 64 or data[:2] != b"MZ":
            raise ValueError("Expected a PE64 executable (MZ header missing).")
        nt = unpack_from(
            "<I",
            buffer=data,
            offset=60,
        )[0]
        if nt + 24 > len(data) or data[nt : nt + 4] != b"PE\0\0":
            raise ValueError("Invalid PE header.")
        machine, count = unpack_from(
            "<HH",
            buffer=data,
            offset=nt + 4,
        )
        optional_size = unpack_from(
            "<H",
            buffer=data,
            offset=nt + 20,
        )[0]
        optional = nt + 24
        table = optional + optional_size
        if optional_size < 64 or table + count * 40 > len(data):
            raise ValueError("Truncated PE section table.")
        if (
            machine != 0x8664
            or unpack_from(
                "<H",
                buffer=data,
                offset=optional,
            )[0]
            != 0x20B
        ):
            raise ValueError("Expected an x86-64 PE32+ image.")
        self.header_size = unpack_from(
            "<I",
            buffer=data,
            offset=optional + 60,
        )[0]
        self.sections = []
        for index in range(count):
            pos = table + index * 40
            name = (
                data[pos : pos + 8]
                .rstrip(b"\0")
                .decode(
                    encoding="ascii",
                    errors="replace",
                )
            )
            size, va, raw_size, raw = unpack_from(
                "<IIII",
                buffer=data,
                offset=pos + 8,
            )
            flags = unpack_from(
                "<I",
                buffer=data,
                offset=pos + 36,
            )[0]
            self.sections.append(
                PeSection(
                    name=name,
                    virtual_addr=va,
                    virtual_size=size,
                    raw_ptr=raw,
                    raw_size=raw_size,
                    flags=flags,
                )
            )

    def section_span(self, section: PeSection) -> tuple[int, int]:
        start, size = section.raw_ptr, section.raw_size
        return start, min(
            start + size,
            len(self.data),
        )

    def rva_to_offset(self, rva: int, size: int = 1) -> int | None:
        if 0 <= rva and rva + size <= min(
            self.header_size,
            len(self.data),
        ):
            return rva
        for section in self.sections:
            delta = rva - section.virtual_addr
            if delta < 0 or delta >= max(
                section.virtual_size,
                section.raw_size,
            ):
                continue
            start, end = self.section_span(section=section)
            if start + delta + size <= end:
                return start + delta
        return None

    def read_u32_at_rva(self, rva: int) -> int | None:
        pos = self.rva_to_offset(
            rva=rva,
            size=4,
        )
        return (
            None
            if pos is None
            else unpack_from(
                "<I",
                self.data,
                pos,
            )[0]
        )

    def read_utf16_ascii_at_rva(self, rva: int) -> str | None:
        if rva % 2:
            return None
        pos = self.rva_to_offset(
            rva=rva,
            size=4,
        )
        if pos is None:
            return None
        match = _EXTENSION.match(
            string=self.data,
            pos=pos,
            endpos=pos + 128,
        )
        if (
            match
            and self.rva_to_offset(
                rva=rva,
                size=match.end() - pos,
            )
            is not None
        ):
            return self.data[pos : match.end() - 2 : 2].decode(encoding="ascii").lower()
        return None
