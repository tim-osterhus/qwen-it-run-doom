"""Run the published L4 opening choice as one verified console turn."""

from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from .runner import Action, Frame, RecordedRunner, RunnerError

MANIFEST_SHA256 = "0ac5f63bb1a774da087016929065b01919db4c12b319ffed5a63e7ba78f583a9"
CHOOSE = Action("vision", "Let Bonsai choose", b"\0" * 4)


class OpeningRunner:
    source = "Stock Prism L4 opening"

    def __init__(self, fixture, manifest, workspace):
        self.fixture = Path(fixture).resolve()
        self.manifest = Path(manifest).resolve()
        self.workspace = Path(workspace).resolve()
        data = self.manifest.read_bytes()
        if sha256(data).hexdigest() != MANIFEST_SHA256:
            raise RunnerError("The L4 package manifest does not match the published release")
        release = json.loads(data)
        self.paths = list(release["fixture_files"])
        for name, pin in release["fixture_files"].items():
            contents = (self.fixture / name).read_bytes()
            if len(contents) != pin["bytes"] or sha256(contents).hexdigest() != pin["sha256"]:
                raise RunnerError("The L4 opening fixture does not match the published release")
        for row in release["release_ggufs"]:
            self.paths.extend(row["local_names"].get("choice", ()))
        self.paths.extend(row["local_name"] for row in release["upstream_policy"])
        if any(not (self.fixture / name).is_file() for name in self.paths):
            raise RunnerError("Install the choice GGUFs before starting the L4 console")

        image = (self.fixture / "accepted.indexed").read_bytes()
        receipt = json.loads((self.fixture / "opening.verified.json").read_bytes())
        self.anchor = Frame(receipt["display"], receipt["world_sha256"], image, {
            "label": "Saved normal spawn",
            "detail": "The live vision turn starts from this accepted L4 frame.",
            "metrics": {"indexed_sha256": receipt["indexed_sha256"]},
        })
        self.workspace.mkdir(parents=True, exist_ok=True)

    def initial(self):
        return self.anchor

    def reset(self):
        return self.anchor

    def allowed(self, frame):
        return {CHOOSE.id: CHOOSE} if frame.state_id == self.anchor.state_id else {}

    def scripted(self, frame):
        return CHOOSE.id

    def recorded_route(self):
        return RecordedRunner.from_repository().recorded_route()

    def submit(self, parent_state_id, packet):
        if parent_state_id != self.anchor.state_id or packet != CHOOSE.packet:
            raise RunnerError("The opening choice needs its saved spawn frame")
        run = Path(tempfile.mkdtemp(prefix="opening-", dir=self.workspace))
        try:
            for name in self.paths:
                target = run / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.symlink_to((self.fixture / name).resolve())
            commands = [
                ["verify_release.py", "choice", ".", str(self.manifest), "--inputs"],
                ["opening_choice_l4.py", "."],
                ["verify_release.py", "choice", ".", str(self.manifest), "--result"],
            ]
            with (run / "console.log").open("wb") as log:
                for command in commands:
                    subprocess.run([sys.executable, "-B", *command], cwd=run,
                                   stdout=log, stderr=subprocess.STDOUT, check=True)
            results = run / "results"
            report = json.loads((results / "choice.json").read_bytes())
            image = (results / "full.indexed").read_bytes()
        except (OSError, subprocess.CalledProcessError, ValueError, KeyError) as error:
            raise RunnerError("Opening choice failed. Check console.log in the stock workspace.") from error
        choice = report["choice"].replace("_", " ").capitalize()
        return Frame(self.anchor.tic + 1, report["frame_sha256"], image, {
            "label": "Live stock Prism publication",
            "detail": "Bonsai selected " + choice + " from the two offered turns.",
            "metrics": {"model_choice": choice, "indexed_sha256": report["frame_sha256"],
                        "charged_positions": report["frame_positions"]},
        })
