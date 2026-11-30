import base64
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import unittest
import zlib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from console.runner import Frame, RunnerError  # noqa: E402
from console.vision import BonsaiVisionPolicy, grammar_for, render_png  # noqa: E402

FAKE = textwrap.dedent('''
    import json, os, sys
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from pathlib import Path
    cfg = Path(sys.argv[1]); args = sys.argv[2:]
    conf = json.loads(cfg.read_text())
    (cfg.parent / "seen-argv.json").write_text(json.dumps(args))
    if conf.get("exit_early"):
        sys.exit(3)
    port = int(args[args.index("--port") + 1])
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_GET(self):
            self.send_response(200); self.end_headers(); self.wfile.write(b"{}")
        def do_POST(self):
            if not os.environ.get("LLAMA_API_KEY") or self.headers.get("Authorization") != (
                    "Bearer " + os.environ["LLAMA_API_KEY"]):
                self.send_error(401)
                return
            body = self.rfile.read(int(self.headers["Content-Length"]))
            (cfg.parent / "seen-request.json").write_bytes(body)
            sys.stderr.write("encoding image slice...\\n"); sys.stderr.flush()
            out = json.dumps({"choices": [{"message": {"content": conf["content"]},
                              "finish_reason": "stop"}], "timings": {"prompt_n": 99}}).encode()
            self.send_response(200); self.send_header("Content-Length", str(len(out)))
            self.end_headers(); self.wfile.write(out)
    HTTPServer(("127.0.0.1", port), H).serve_forever()
''')


def _decode_png(data):
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    pos, idat, ihdr = 8, b"", None
    while pos < len(data):
        length = int.from_bytes(data[pos:pos + 4], "big")
        kind, body = data[pos + 4:pos + 8], data[pos + 8:pos + 8 + length]
        if kind == b"IHDR":
            ihdr = body
        if kind == b"IDAT":
            idat += body
        pos += 12 + length
    width, height = int.from_bytes(ihdr[:4], "big"), int.from_bytes(ihdr[4:8], "big")
    raw = zlib.decompress(idat)
    stride = width * 3 + 1
    return width, height, [raw[r * stride + 1:(r + 1) * stride] for r in range(height)]


class VisionTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        for name in ("llama-server.exe", "model.gguf", "mmproj.gguf"):
            (self.dir / name).write_bytes(b"x")
        self.fake = self.dir / "fake.py"
        self.fake.write_text(FAKE)
        self.cfg = self.dir / "cfg.json"
        self.palette = bytes((i * 7) % 256 for i in range(768))
        self.procs = []

    def tearDown(self):
        for proc in self.procs:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
        self.tmp.cleanup()

    def spawn(self, argv, **kwargs):
        proc = subprocess.Popen([sys.executable, "-I", str(self.fake), str(self.cfg)] + argv[1:], **kwargs)
        self.procs.append(proc)
        return proc

    def policy(self, **conf):
        self.cfg.write_text(json.dumps(conf))
        return BonsaiVisionPolicy(self.dir / "llama-server.exe", self.dir / "model.gguf",
                                  self.dir / "mmproj.gguf", self.dir / "ws", self.palette,
                                  startup_timeout=30, request_timeout=30, _spawn=self.spawn)

    def frame(self, seed=1):
        return Frame(1021, "state-abc", bytes((i * seed) % 256 for i in range(4000)))

    def test_grammar_is_exact_escaped_alternatives(self):
        self.assertEqual(grammar_for(("forward", 'a"b')), 'root ::= "forward" | "a\\"b"')

    def test_png_is_nearest_neighbour_palette_expansion(self):
        frame = self.frame(3)
        width, height, rows = _decode_png(render_png(frame.image, self.palette, 4))
        self.assertEqual((width, height), (320, 200))
        for y, x in ((0, 0), (17, 33), (49, 79)):
            index = frame.image[y * 80 + x]
            px = rows[y * 4 + 3][(x * 4 + 2) * 3:(x * 4 + 3) * 3]
            self.assertEqual(px, self.palette[index * 3:index * 3 + 3])

    def test_sends_latest_frame_and_records_receipt(self):
        policy = self.policy(content=" turn \n")
        self.assertEqual(policy(self.frame(5), ("forward", "turn")), "turn")
        request = json.loads((self.dir / "seen-request.json").read_text())
        url = request["messages"][0]["content"][0]["image_url"]["url"]
        png = base64.b64decode(url.split(",", 1)[1])
        self.assertEqual(png, render_png(self.frame(5).image, self.palette, 4))
        self.assertEqual(request["grammar"], 'root ::= "forward" | "turn"')
        self.assertEqual(request["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(request["temperature"], 0)
        argv = json.loads((self.dir / "seen-argv.json").read_text())
        for flag in (["-ngl", "99"], ["-fa", "on"], ["-np", "1"], ["--host", "127.0.0.1"]):
            self.assertIn(flag, [argv[i:i + 2] for i in range(len(argv))])
        self.assertIn("--no-webui", argv)
        receipt = json.loads((self.dir / "ws/vision/000001/receipt.json").read_text())
        self.assertEqual(receipt["status"], "ok")
        self.assertEqual(receipt["choice"], "turn")
        self.assertEqual(receipt["frame"]["tic"], 1021)
        self.assertEqual(receipt["png"]["sha256"],
                         __import__("hashlib").sha256(png).hexdigest())
        self.assertIsNotNone(receipt["server"]["exit_code"])
        self.assertTrue(any("image" in line for line in receipt["traces"]))
        self.assertTrue(all(p.poll() is not None for p in self.procs))

    def test_singleton_still_calls_model(self):
        policy = self.policy(content="forward")
        self.assertEqual(policy(self.frame(), ("forward",)), "forward")
        self.assertTrue((self.dir / "seen-request.json").exists())

    def test_invalid_reply_has_no_fallback(self):
        for content in ("backward", "", "forward turn", None):
            with self.subTest(content=content):
                policy = self.policy(content=content)
                with self.assertRaises(RunnerError):
                    policy(self.frame(), ("forward",))
                self.assertTrue(all(p.poll() is not None for p in self.procs))
        receipts = sorted((self.dir / "ws/vision").glob("*/receipt.json"))
        self.assertEqual(len(receipts), 4)
        self.assertTrue(all(json.loads(r.read_text())["status"] == "failed" for r in receipts))

    def test_early_exit_is_rejected(self):
        policy = self.policy(exit_early=True)
        with self.assertRaises(RunnerError) as caught:
            policy(self.frame(), ("forward", "turn"))
        self.assertIn("exited", caught.exception.public_message)
        receipt = json.loads((self.dir / "ws/vision/000001/receipt.json").read_text())
        self.assertEqual(receipt["server"]["exit_code"], 3)

    def test_malformed_inputs_rejected_before_launch(self):
        policy = self.policy(content="forward")
        with self.assertRaises(RunnerError):
            policy(Frame(1, "s", b"short"), ("forward",))
        with self.assertRaises(RunnerError):
            policy(self.frame(), ())
        self.assertEqual(self.procs, [])


if __name__ == "__main__":
    unittest.main()
