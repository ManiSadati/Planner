#!/usr/bin/env python3
"""Read registered Cube/Vector resources without importing compiler bindings.

Print a source-presence catalog to stdout. No compiler, kernel, network or
filesystem mutation is performed. Unknown CMake resource syntax fails visibly
instead of producing an incomplete apparently successful inventory.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys


def git(root, *args):
    result = subprocess.run(
        ["git", "-C", str(root), *args], capture_output=True, text=True,
        check=False,
    )
    if result.returncode:
        raise ValueError(f"cannot read git provenance in {root.name}: {result.stderr.strip()}")
    return result.stdout.strip()


def registered_names(cmake, domain):
    variable = f"PTOAS_PTODSL_{domain.upper()}_RESOURCES"
    match = re.search(r"set\(\s*" + variable + r"\s+(.*?)\)", cmake, re.S)
    if not match:
        raise ValueError(f"missing or unsupported CMake list: {variable}")
    body = re.sub(r"#[^\n]*", "", match.group(1))
    tokens = re.findall(r'"([^"\n]+)"', body)
    prefix = "${PTOAS_PTODSL_" + domain.upper() + "_INSTANTIATION_DIR}/"
    if not tokens or re.sub(r'"[^"\n]+"', "", body).strip():
        raise ValueError(f"unsupported CMake resource syntax: {variable}")
    names = []
    for token in tokens:
        if not token.startswith(prefix):
            raise ValueError(f"unsupported CMake resource path: {token}")
        name = token[len(prefix):]
        if Path(name).name != name or not name.endswith(".mlir"):
            raise ValueError(f"unsupported resource filename: {name}")
        names.append(name)
    if len(names) != len(set(names)):
        raise ValueError(f"duplicate filenames in {variable}")
    return set(names)


def revision(root):
    # git -C in an uninitialized dependency directory can return the parent's
    # revision. Require an actual checkout before recording toolchain provenance.
    actual = Path(git(root, "rev-parse", "--show-toplevel")).resolve()
    if actual != root.resolve():
        raise ValueError(f"{root.name} is not an initialized checkout at its expected root")
    return git(root, "rev-parse", "HEAD")


def scan(root):
    if not (root / "bishengir").is_dir():
        raise ValueError("--root must be an AscendNPU-IR checkout containing bishengir")
    cmake_path = Path("bishengir/lib/Conversion/HIVMTemplatesToPTO/CMakeLists.txt")
    cmake = (root / cmake_path).read_text()
    records = []
    indexed_symbols = {}
    for domain in ("cube", "vector"):
        directory = Path("bishengir/lib/Template/lib/RegBase") / domain.title() / "PTODSL/instantiations"
        registered = registered_names(cmake, domain)
        present = {path.name for path in (root / directory).glob("*.mlir")}
        missing = registered - present
        if missing:
            raise ValueError(f"registered {domain} files missing: {', '.join(sorted(missing))}")
        for name in sorted(present):
            path = root / directory / name
            data = path.read_bytes()
            # Match the current CMake indexing convention, not an MLIR parser.
            symbols = []
            for line in data.decode("utf-8").splitlines():
                if re.search(r"func\.func.*@__pto_", line):
                    symbol = re.search(r"@(__pto_[A-Za-z0-9_.$]+)", line).group(1)
                    symbols.append(symbol)
                    if name in registered:
                        if symbol in indexed_symbols:
                            raise ValueError(f"duplicate registered export: {symbol}")
                        indexed_symbols[symbol] = str(directory / name)
            if name in registered and not symbols:
                raise ValueError(f"registered file has no CMake-indexable export: {directory / name}")
            records.append({
                "domain": domain,
                "resource": str(directory / name),
                "registered_in_cmake": name in registered,
                "cmake_style_exports": symbols,
                "sha256": hashlib.sha256(data).hexdigest(),
                "validation": "source-presence-only",
            })
    dependencies = {}
    for label, directory in (
        ("ascend_llvm", "third-party/llvm-project"),
        ("ptoas", "third-party/ptoas"),
        ("pto_llvm", "third-party/ptoas-llvm-project"),
    ):
        dependencies[label] = revision(root / directory)
    return {
        "observed_date_utc": datetime.now(timezone.utc).date().isoformat(),
        "branch": git(root, "branch", "--show-current") or "detached",
        "npuir_revision": revision(root),
        "working_tree_status": git(root, "status", "--short"),
        "dependencies": dependencies,
        "cmake_source": str(cmake_path),
        "cmake_sha256": hashlib.sha256((root / cmake_path).read_bytes()).hexdigest(),
        "scope": "Source files and literal CMake lists only; no build, import, ABI, lowering or runtime validation.",
        "resources": records,
    }


def markdown(catalog):
    lines = [
        "# PTODSL source catalog", "",
        f"Observed UTC date: {catalog['observed_date_utc']}. Branch: `{catalog['branch']}`.",
        f"NPU-IR: `{catalog['npuir_revision']}`.", "",
    ]
    for label, revision in catalog["dependencies"].items():
        lines.append(f"- {label}: `{revision}`.")
    lines += ["", f"Dirty status: {catalog['working_tree_status'] or 'clean at scan' }.", "",
              catalog["scope"], "",
              "Exports follow the current CMake line-scanning convention; this is not an MLIR parser.",
              "A helper suffix is not automatically a native identity. Record explicit mappings in instances/.", "",
              f"CMake source: `{catalog['cmake_source']}`.",
              f"CMake SHA256: `{catalog['cmake_sha256']}`.", "",
              "| Domain / resource filename | CMake registered | Observed exports | SHA256 |",
              "| --- | --- | --- | --- |"]
    for record in catalog["resources"]:
        exports = "<br>".join(f"`{name}`" for name in record["cmake_style_exports"]) or "none found"
        lines.append(
            f"| {record['domain']}/`{Path(record['resource']).name}` | "
            f"{'yes' if record['registered_in_cmake'] else 'no'} | {exports} | `{record['sha256']}` |"
        )
    registered = sum(record["registered_in_cmake"] for record in catalog["resources"])
    lines += ["", f"{len(catalog['resources'])} source resources observed; {registered} registered in CMake.",
              "No execution gates were run by this scan.", "",
              "Refresh from the team root into scratch, inspect it, then copy the reviewed output:", "",
              "```bash", "python3 scripts/inventory.py --root \"${ASCEND_NPU_IR_ROOT:-$HOME/AscendNPU-IR}\" --format markdown > /tmp/ptodsl-source-catalog.md",
              "```", "",
              "Use `--format json` for full source paths and structured fields."]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(os.environ.get("ASCEND_NPU_IR_ROOT", Path.home() / "AscendNPU-IR")))
    parser.add_argument("--format", choices=("markdown", "json"), default="markdown")
    args = parser.parse_args()
    try:
        catalog = scan(args.root.expanduser().resolve())
    except (ValueError, OSError, UnicodeError) as error:
        print(f"inventory: {error}", file=sys.stderr)
        return 1
    print(json.dumps(catalog, indent=2) if args.format == "json" else markdown(catalog), end="\n" if args.format == "json" else "")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
