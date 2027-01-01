#!/usr/bin/env python3
"""Regenerate MEXC protobuf modules into pb/ with package-correct imports.

Usage:
    uv run python scripts/gen-proto.py

Steps:
1. Generate the ``*_pb2.py`` modules into pb/ with grpc_tools.protoc.
2. Rewrite sibling imports with protoletariat (protol). protoc always
   emits top-level imports (``import X_pb2``) for sibling protos, which
   fail inside a package; this is a known protoc limitation
   (protocolbuffers/protobuf#1491). protol converts them to
   ``from . import X_pb2`` by inspecting the FileDescriptorSet.
3. Remove stale generated modules whose .proto no longer exists.
"""

import subprocess
import sys
import tempfile
from pathlib import Path

from grpc_tools import protoc as _grpc_protoc

ROOT = Path(__file__).resolve().parent.parent
PROTO_DIR = ROOT / "mexc-proto"
OUT_DIR = ROOT / "pb"


def _run_protoc(args: list[str]) -> int:
    # grpc_tools.protoc.main expects argv[0] to be the program name
    return _grpc_protoc.main(["grpc_tools.protoc", *args])


def main() -> int:
    proto_files = sorted(str(p) for p in PROTO_DIR.glob("*.proto"))
    if not proto_files:
        print(f"no .proto files in {PROTO_DIR}", file=sys.stderr)
        return 1
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Generate the *_pb2.py modules
    code = _run_protoc([f"-I{PROTO_DIR}", f"--python_out={OUT_DIR}", *proto_files])
    if code != 0:
        print(f"protoc exited with {code}", file=sys.stderr)
        return code

    # 2. Rewrite imports with protoletariat. Build the FileDescriptorSet with
    #    the same orgc bundled in grpc_tools, then hand it to `protol raw`.
    with tempfile.TemporaryDirectory() as tmp:
        desc_set = Path(tmp) / "descriptor.pb"
        code = _run_protoc(
            [
                "--include_imports",
                f"--descriptor_set_out={desc_set}",
                f"-I{PROTO_DIR}",
                *proto_files,
            ]
        )
        if code != 0:
            print(f"protoc (descriptor set) exited with {code}", file=sys.stderr)
            return code

        protol = (
            "uvx",
            "--from",
            "protoletariat",
            "protol",
            "--python-out",
            str(OUT_DIR),
            "--in-place",
            "raw",
            str(desc_set),
        )
        proc = subprocess.run(list(protol))
        if proc.returncode != 0:
            print(f"protol exited with {proc.returncode}", file=sys.stderr)
            print("hint: this needs the `uvx` tool (part of uv)", file=sys.stderr)
            return proc.returncode

    # 3. Drop generated modules that no longer correspond to a proto
    keep = {f"{p.stem}_pb2" for p in PROTO_DIR.glob("*.proto")}
    for stale in sorted(OUT_DIR.glob("*_pb2.py")):
        if stale.stem not in keep:
            stale.unlink()
            print(f"removed stale {stale.name}")

    print("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())