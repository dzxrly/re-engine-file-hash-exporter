"""Locate the common registry function and recover arguments at its call sites."""

from __future__ import annotations

import re
from collections import defaultdict
from struct import unpack_from
from typing import Iterator

from .pe import PeImage, PeSection

CORE_EXTENSIONS = (
    "tex",
    "mesh",
    "mdf2",
    "user",
    "scn",
    "pfb",
    "mot",
    "motlist",
    "rcol",
    "efx",
    "uvs",
    "msg",
    "gui",
    "clip",
    "vsrc",
)
_NAME_LEA = re.compile(pattern=rb"\x48\x8d[\x0d\x15]")
_LEA_NEAR_CALL = re.compile(
    pattern=rb"\x48\x8d[\x0d\x15](?=.{4,24}\xe8)",
    flags=re.DOTALL,
)


def _anchor_rvas(image: PeImage, sections: list[PeSection]) -> dict[int, str]:
    anchors = {}
    for section in sections:
        start, end = image.section_span(section=section)
        pool = image.data[start:end].lower()
        for name in CORE_EXTENSIONS:
            pattern = (name + "\0").encode(encoding="utf-16le")
            for match in re.finditer(
                pattern=pattern,
                string=pool,
            ):
                rva = match.start() + section.virtual_addr
                if not rva % 2:
                    anchors[rva] = name
    return anchors


def _register_votes(image: PeImage, anchors: dict[int, str]) -> tuple[int | None, int]:
    hits = defaultdict(set)
    for section in image.sections:
        if not section.executable:
            continue
        start, end = image.section_span(section=section)
        bias = section.virtual_addr - start
        for match in _LEA_NEAR_CALL.finditer(
            string=image.data,
            pos=start,
            endpos=end,
        ):
            pos = match.start()
            name = anchors.get(
                pos
                + 7
                + bias
                + unpack_from(
                    "<i",
                    buffer=image.data,
                    offset=pos + 3,
                )[0]
            )
            if name is None:
                continue
            last = min(
                pos + 28,
                end - 4,
            )
            call = image.data.find(
                b"\xe8",
                pos + 7,
                last,
            )
            while call >= 0:
                target = (
                    call
                    + bias
                    + 5
                    + unpack_from(
                        "<i",
                        buffer=image.data,
                        offset=call + 1,
                    )[0]
                )
                hits[target].add(name)
                call = image.data.find(
                    b"\xe8",
                    call + 1,
                    last,
                )
    for target in sorted(
        hits,
        key=lambda rva: len(hits[rva]),
        reverse=True,
    ):
        if len(hits[target]) < 5:
            break
        if any(
            s.executable
            and s.virtual_addr
            <= target
            < s.virtual_addr
            + max(
                s.virtual_size,
                s.raw_size,
            )
            for s in image.sections
        ):
            return target, len(hits[target])
    return None, 0


def find_register(image: PeImage) -> int | None:
    # If all core names vote for one target, scanning another pool cannot
    # increase its score. Games usually keep the literals together in .rdata.
    pools = [s for s in image.sections if not s.executable]
    rdata = [s for s in pools if s.name == ".rdata"]
    anchors = _anchor_rvas(
        image=image,
        sections=rdata,
    )
    register = None
    if anchors:
        register, votes = _register_votes(
            image=image,
            anchors=anchors,
        )
        if votes == len(CORE_EXTENSIONS):
            return register
    rest = _anchor_rvas(
        image=image,
        sections=[s for s in pools if s not in rdata],
    )
    if rest:
        anchors.update(rest)
        return _register_votes(
            image=image,
            anchors=anchors,
        )[0]
    return register


def _calls_to(image: PeImage, section: PeSection, register: int) -> Iterator[int]:
    start, end = image.section_span(section=section)
    bias = section.virtual_addr - start
    # Across 16 MiB of code there are at most two possible high bytes for a
    # signed displacement to a fixed target. Filter them in the regex engine.
    for lo in range(
        start,
        end - 4,
        1 << 24,
    ):
        hi = min(
            lo + (1 << 24),
            end - 4,
        )
        first = (register - bias - hi - 4) >> 24
        last = (register - bias - lo - 5) >> 24
        high_bytes = bytes(
            v & 255
            for v in range(
                first,
                last + 1,
            )
        )
        pattern = re.compile(
            pattern=b"\xe8(?=...[" + re.escape(pattern=high_bytes) + b"])",
            flags=re.DOTALL,
        )
        for match in pattern.finditer(
            string=image.data,
            pos=lo,
            endpos=hi + 4,
        ):
            pos = match.start()
            if (
                pos < hi
                and pos
                + bias
                + 5
                + unpack_from(
                    "<i",
                    buffer=image.data,
                    offset=pos + 1,
                )[0]
                == register
            ):
                yield pos


# Each version register can be loaded on either side of the name LEA.
_LOADS = (
    (
        (b"\xba", "imm"),
        (b"\x8b\x15", "mem"),
        (b"\x33\xd2", "zero"),
        (b"\x31\xd2", "zero"),
    ),
    (
        (b"\x41\xb8", "imm"),
        (b"\x44\x8b\x05", "mem"),
        (b"\x45\x33\xc0", "zero"),
        (b"\x45\x31\xc0", "zero"),
    ),
)


def _decode_version(
    image: PeImage,
    lea: int,
    call: int,
    bias: int,
    section_start: int,
) -> tuple[str, int | None]:
    loads = _LOADS[image.data[lea + 2] == 0x15]
    # Prefer instructions ending at the call or LEA boundary. This avoids
    # mistaking an immediate or RIP displacement byte for an opcode.
    for end in (call, lea):
        for opcode, kind in loads:
            start = end - len(opcode) - (0 if kind == "zero" else 4)
            if start < section_start or (end == call and start < lea + 7):
                continue
            if image.data[start : start + len(opcode)] != opcode:
                continue
            if kind == "zero":
                return kind, 0
            if kind == "imm":
                return (
                    kind,
                    unpack_from(
                        "<I",
                        buffer=image.data,
                        offset=end - 4,
                    )[0],
                )
            rva = (
                end
                + bias
                + unpack_from(
                    "<i",
                    buffer=image.data,
                    offset=end - 4,
                )[0]
            )
            version = image.read_u32_at_rva(rva=rva)
            if version is None and not any(
                section.raw_size
                <= rva - section.virtual_addr
                <= section.virtual_size - 4
                for section in image.sections
            ):
                return "unknown", None
            return kind, version
    return "unknown", None


def decode_calls(image: PeImage, register: int) -> tuple[dict[str, int], set[str], int]:
    versions = {}
    unresolved = set()
    skipped = 0
    for section in image.sections:
        if not section.executable:
            continue
        start, end = image.section_span(section=section)
        bias = section.virtual_addr - start
        for call in _calls_to(
            image=image,
            section=section,
            register=register,
        ):
            for lea_match in reversed(
                list(
                    _NAME_LEA.finditer(
                        string=image.data,
                        pos=max(
                            start,
                            call - 27,
                        ),
                        endpos=call - 4,
                    )
                )
            ):
                lea = lea_match.start()
                rva = (
                    lea
                    + bias
                    + 7
                    + unpack_from(
                        "<i",
                        buffer=image.data,
                        offset=lea + 3,
                    )[0]
                )
                name = image.read_utf16_ascii_at_rva(rva=rva)
                if not name:
                    continue
                kind, version = _decode_version(
                    image=image,
                    lea=lea,
                    call=call,
                    bias=bias,
                    section_start=start,
                )
                if kind == "unknown":
                    skipped += 1
                elif version is None:
                    unresolved.add(name)
                else:
                    versions[name] = version
                break
            else:
                skipped += 1
    return versions, unresolved - versions.keys(), skipped
