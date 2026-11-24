"""Build and verify the b12128 stock feedback launcher for fused dispatch and clip."""

import argparse
import json
from pathlib import Path
import subprocess

from runtime.build_forward_turn import ROOT, digest, require, save_json


CAP = 4096
STEM = "clip_feedback_ctx4096"
EXE = f"{STEM}.exe"
MANIFEST = "clip-feedback-transport.json"
STUDY = (ROOT.parent / "qwenpu-bonsai/work/stock-speed-study/stage5-portability/native4b"
         / "frontier/rethink/frame1000-stock-render/step4b")
VCVARS = Path(r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat")
# These match the source and header recorded by the stock projection transport.
SOURCE_SHA256 = "19df2248ebc6cd340eb772dd48f981f79aab0ccff6f20fc0f918aec6a31a9c35"
HEADER_SHA256 = "2c3ab16c06a148106f12a9ea2c56fdff49db27bcfd41c2f702401c0adca453e7"


def generated_source(study):
    root = study.resolve(strict=True).parent
    base = root / "opaque3a/final/runtime/probe_feedback_bus.cpp"
    header = root.parent / "shared-byte-vertical/runtime/stock.hpp"
    raw = base.read_bytes()
    require(digest(raw) == SOURCE_SHA256, f"Stock feedback source differs at {base}")
    require(digest(header.read_bytes()) == HEADER_SHA256, f"Stock feedback header differs at {header}")

    memory = "    auto * const memory = stock.llama_get_memory(guest.get());"
    context = r'    receipt << "{\"event\":\"context\",\"n_ctx\":" << stock.llama_n_ctx(guest.get()) << "}\n";'
    replacements = {
        '#include "../../../../shared-byte-vertical/runtime/stock.hpp"': f'#include "{header.as_posix()}"',
        "constexpr llama_pos ceiling = 17000;": f"constexpr llama_pos ceiling = {CAP};",
        "if (limit == 1) return stock.context(model, true);":
            'require(limit > 1, "Clip transport requires a batched stock context");',
        "params.n_ctx = capacity;": "params.n_ctx = ceiling;",
        "stock.llama_n_ctx(context.get()) == capacity":
            "stock.llama_n_ctx(context.get()) == static_cast<uint32_t>(ceiling)",
        memory: f"{context}\n{memory}",
    }
    text = raw.decode("utf-8")
    for original, replacement in replacements.items():
        require(text.count(original) == 1, f"Stock feedback source differs near {original}")
        text = text.replace(original, replacement, 1)
    return text.encode("utf-8")


def manifest(source, exe):
    return {
        "schema": "clip-feedback-ctx4096-v1",
        "context": CAP,
        "base_source_sha256": SOURCE_SHA256,
        "adapter_source_sha256": digest(source),
        "stock_header_sha256": HEADER_SHA256,
        "adapter_sha256": digest(exe.read_bytes()),
    }


def build(output, *, study=STUDY):
    study = study.resolve(strict=True)
    include = study.parents[5] / "b12128-headers"
    source = generated_source(study)
    output.mkdir(exist_ok=False)
    (output / f"{STEM}.cpp").write_bytes(source)
    command = output / "build.cmd"
    command.write_text(
        f'@echo off\ncall "{VCVARS}" > nul || exit /b 1\n'
        f'cl.exe /nologo /std:c++17 /EHsc /W4 /WX /O2 /utf-8 /I"{include}" '
        f'{STEM}.cpp /Fo:{STEM}.obj /Fe:{EXE} /link /Brepro bcrypt.lib\n',
        encoding="utf-8",
    )
    result = subprocess.run(["cmd.exe", "/d", "/c", command.name], cwd=output,
                            capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW, timeout=90)
    (output / "build.log").write_bytes(result.stdout + result.stderr)
    result.check_returncode()
    exe = output / EXE
    save_json(output / MANIFEST, manifest(source, exe))
    return checked_bus(exe, study=study)


def checked_bus(exe, *, study=STUDY):
    exe = exe.resolve(strict=True)
    source = generated_source(study)
    require((exe.parent / f"{STEM}.cpp").read_bytes() == source, "Generated clip feedback source differs")
    report = json.loads((exe.parent / MANIFEST).read_bytes())
    require(report == manifest(source, exe), "Clip feedback executable or manifest differs")
    return exe


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "check"))
    parser.add_argument("path", type=Path, help="Build output directory or executable to check")
    parser.add_argument("--study", type=Path, default=STUDY)
    args = parser.parse_args()
    action = build if args.action == "build" else checked_bus
    print(action(args.path, study=args.study))
