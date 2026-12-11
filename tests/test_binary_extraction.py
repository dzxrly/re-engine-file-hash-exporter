from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from struct import pack, pack_into

from re_file_hash_exporter.core.binary import extract_binary
from re_file_hash_exporter.core.binary.pe import PeImage
from re_file_hash_exporter.core.config.builder import read_suffix_map
from re_file_hash_exporter.core.workflow import ExportWorkflow

BASE = 0x140000000
REGISTER = 0x1100
EXPECTED = {
    "tex": 95,
    "mesh": 31,
    "scn": 0,
    "mdf2": 31,
    "user": 7,
    "rcol": 38,
    "mot": 0,
}


def make_pe() -> bytes:
    # Start in RVA space, then lay out the same sections with distinct file offsets.
    data = bytearray(source=0x5000)
    data[:2] = b"MZ"
    pack_into(
        "<I",
        data,
        0x3C,
        0x80,
    )
    pack_into(
        "<4sHHIIIHH",
        data,
        0x80,
        b"PE\0\0",
        0x8664,
        4,
        0,
        0,
        0,
        0xF0,
        0x22,
    )
    pack_into(
        "<H",
        data,
        0x98,
        0x20B,
    )
    pack_into(
        "<Q",
        data,
        0x98 + 24,
        BASE,
    )
    pack_into(
        "<II",
        data,
        0x98 + 56,
        len(data),
        0x400,
    )
    sections = [
        (b".text", 0x1000, 0x400, 0x60000020),
        (b".rdata", 0x2000, 0xA00, 0x40000040),
        (b".data", 0x3000, 0x1000, 0xC0000040),
        (b".other", 0x4000, 0x1600, 0x40000040),
    ]
    for i, (name, va, offset, flags) in enumerate(iterable=sections):
        pos = 0x188 + 40 * i
        pack_into(
            "<8sIIII",
            data,
            pos,
            name,
            0xA00,
            va,
            0x600,
            offset,
        )
        pack_into(
            "<I",
            data,
            pos + 36,
            flags,
        )
    pack_into(
        "<I",
        data,
        0x3000,
        31,
    )
    pack_into(
        "<I",
        data,
        0x3650,
        123,
    )  # In the virtual .data tail only.
    pack_into(
        "<I",
        data,
        0x4050,
        456,
    )  # Incorrect raw offset would read this.
    names = [*EXPECTED, "gpuc", "json", "exe", "unmapped"]
    for idx, name in enumerate(iterable=names):
        string = 0x2000 + 32 * idx
        label = ("rtex" if name == "tex" else name.upper()) + "\0"
        encoded = label.encode(encoding="utf-16le")
        data[string : string + len(encoded)] = encoded
        if name == "tex":
            string += 2  # The LEA addresses the suffix of a pooled literal.
        pos = 0x1200 + 32 * idx
        r8 = name in {"mdf2", "mot", "user"}
        if name in {"mesh", "mdf2", "gpuc", "unmapped"}:
            opcode = b"\x44\x8b\x05" if r8 else b"\x8b\x15"
            target = {"gpuc": 0x3650, "unmapped": 0x7000}.get(
                name,
                0x3000,
            )
        elif name in {"scn", "mot"}:
            opcode = b"\x45\x31\xc0" if r8 else b"\x33\xd2"
            target = None
        else:
            opcode = (b"\x41\xb8" if r8 else b"\xba") + pack(
                "<I",
                EXPECTED.get(
                    name,
                    10,
                ),
            )
            target = None
        version_first = idx % 2 == 0
        load_pos = pos if version_first else pos + 7
        if target is not None:
            opcode += pack(
                "<i",
                target - load_pos - len(opcode) - 4,
            )
        lea_pos = pos + len(opcode) if version_first else pos
        lea = (b"\x48\x8d\x15" if r8 else b"\x48\x8d\x0d") + pack(
            "<i",
            string - lea_pos - 7,
        )
        args = opcode + lea if version_first else lea + opcode
        call = pos + len(args)
        data[pos : call + 5] = (
            args
            + b"\xe8"
            + pack(
                "<i",
                REGISTER - call - 5,
            )
        )
    disk = data[:0x400]
    for _, va, _, _ in sections:
        disk.extend(data[va : va + 0x600])
    return bytes(source=disk)


class BinaryExtractionTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.game = self.root / "game"
        self.game.mkdir()
        self.dmp = self.game / "game.DMP"
        self.exe = self.game / "game.exe"
        self.out = self.root / "config.toml"

    def test_disk_call_arguments_and_bss(self) -> None:
        data = make_pe()
        dump_named_exe = self.game / "game_dump.EXE"
        dump_named_exe.write_bytes(data=data)
        pe = PeImage(
            data=data,
        )
        self.assertIsNone(obj=pe.read_u32_at_rva(rva=0x3650))
        self.assertIsNone(obj=pe.read_u32_at_rva(rva=0x35FF))
        result = extract_binary(source_path=dump_named_exe)
        self.assertEqual(
            first=result.source_kind,
            second="exe",
        )
        self.assertEqual(
            first=result.method,
            second="code",
        )
        self.assertEqual(
            first=result.warnings,
            second=["Unsupported argument loads at 1 registration call(s)."],
        )
        self.assertEqual(
            first=result.suffix_versions,
            second=EXPECTED,
        )
        self.assertEqual(
            first=result.unresolved_dynamic_extensions,
            second=["gpuc"],
        )
        self.assertEqual(
            first=result.register_rva,
            second=REGISTER,
        )

    def test_workflow_rejects_game_binaries_and_source_alias_as_output(self) -> None:
        self.exe.touch()
        self.out.hardlink_to(target=self.exe)
        for output in (self.exe, self.dmp, self.game / "game.pak", self.out):
            with self.subTest(output=output):
                with self.assertRaisesRegex(
                    expected_exception=ValueError,
                    expected_regex="Choose a config output separate",
                ):
                    ExportWorkflow.run_binary_export(
                        source_path=self.exe,
                        output_path=output,
                    )

    def cli(
        self,
        args: list[str],
        expected_returncode: int = 0,
    ) -> subprocess.CompletedProcess[str]:
        main = Path(__file__).resolve().parents[1] / "main.py"
        result = subprocess.run(
            args=[sys.executable, str(object=main), *args],
            cwd=self.root,
            text=True,
            capture_output=True,
        )
        self.assertEqual(
            first=result.returncode,
            second=expected_returncode,
            msg=result.stderr,
        )
        return result

    def test_cli_direct_executable_path(self) -> None:
        self.exe.write_bytes(data=make_pe())
        output = self.root / "config.toml"
        self.cli(
            args=[str(object=self.exe)],
        )
        config = read_suffix_map(path=output)
        self.assertEqual(
            first={ext: list(versions) for ext, versions in config.items()},
            second={ext: [version] for ext, version in EXPECTED.items()},
        )

    def test_cli_extract_merges_historical_versions(self) -> None:
        self.exe.write_bytes(data=make_pe())
        old = self.root / "old.toml"
        old.write_text(
            data="[suffix_map]\nrcol = [28, 38]\njson = [7]\n",
            encoding="utf-8",
        )
        result = self.cli(
            args=[
                "extract",
                str(object=self.exe),
                "-o",
                str(object=self.out),
                "--merge-config",
                str(object=old),
            ],
        )
        self.assertIn(
            member="gpuc",
            container=result.stdout,
        )
        config = read_suffix_map(path=self.out)
        self.assertEqual(
            first=sorted(config["rcol"]),
            second=[28, 38],
        )
        self.assertNotIn(
            member="json",
            container=config,
        )

    def test_cli_rejects_inexact_and_non_executable_paths(self) -> None:
        self.exe.write_bytes(data=make_pe())
        self.dmp.write_bytes(data=b"MDMP")
        other = self.game / "readme.txt"
        other.touch()
        for args, error, returncode in (
            ([str(object=self.game)], "existing regular file", 1),
            ([str(object=self.dmp)], "Expected an executable", 1),
            (["extract", str(object=self.game)], "existing regular file", 1),
            (["extract", str(object=self.dmp)], "Expected an executable", 1),
            (["extract", "*.exe"], "Wildcards are not allowed", 1),
            ([str(object=other)], "Expected an executable", 1),
            (["missing.exe"], "existing regular file", 1),
            (["--game-dir", str(object=self.game)], "--game-dir", 2),
            (["--cli", str(object=self.exe)], "--cli", 2),
            (["extract", str(object=self.exe), "--merge", "old.toml"], "--merge", 2),
        ):
            with self.subTest(args=args):
                result = self.cli(
                    args=args,
                    expected_returncode=returncode,
                )
                self.assertIn(
                    member=error,
                    container=result.stderr,
                )
        self.assertFalse(expr=self.out.exists())

    def test_help_and_gui_import(self) -> None:
        for args in (["-h"], ["--help"], ["extract", "--help"]):
            with self.subTest(args=args):
                self.assertIn(
                    member="--merge-config",
                    container=self.cli(args=args).stdout,
                )
        check = subprocess.run(
            args=[
                sys.executable,
                "-c",
                "import sys, re_file_hash_exporter.__main__; assert 're_file_hash_exporter.ui.app' not in sys.modules",
            ],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True,
            text=True,
        )
        self.assertEqual(
            first=check.returncode,
            second=0,
            msg=check.stderr,
        )


if __name__ == "__main__":
    unittest.main()
