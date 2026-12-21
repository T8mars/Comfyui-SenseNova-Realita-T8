"""Speed mode settings survive the Studio queue and legacy ComfyUI inputs."""
import importlib.util
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PLUGIN = ROOT / "ComfyUI-SenseNova-Realita"
if not PLUGIN.is_dir():
    PLUGIN = ROOT
sys.path[:0] = [str(ROOT / "desktop"), str(PLUGIN)]
from app import create_app
from realita_native.speed import SPEED_MODES
from realita_native.tensorpack import PROFILES
from realita_native.timeline import LiveCues
from workspace import Workspace


class SpeedEntryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        cfg = self.root / "transformer_realita" / "config.json"
        cfg.parent.mkdir()
        cfg.write_text("{}", encoding="utf8")

    def test_settings_api_and_reopen(self):
        with patch.dict("os.environ", REALITA_STUDIO_ROOT=""):
            app = create_app(self.root / "data")
        work = app.state.workspace
        try:
            with TestClient(app, base_url="http://127.0.0.1") as client:
                url = "/api/settings"
                defaults = client.get(url).json()
                self.assertEqual(defaults["speed_mode"], "auto")
                saved = client.put(url, json={"speed_mode": "turbo", "previous": defaults})
                self.assertEqual(saved.json(), dict(defaults, speed_mode="turbo"))
                for invalid in ("", "fast", False, 1, None, []):
                    self.assertEqual(client.put(url, json={"speed_mode": invalid}).status_code, 400)
                conflict = client.put(url, json={"speed_mode": "off", "previous": defaults})
                self.assertEqual(conflict.status_code, 400)
                self.assertIn("另一窗口", conflict.json()["detail"])
                updated = client.put(url, json={"fast_weights": False, "previous": defaults})
                self.assertEqual(updated.json(), dict(defaults, speed_mode="turbo", fast_weights=False))
                self.assertIs(defaults["skin_stabilization"], False)
                self.assertEqual(defaults["skin_strength"], 1.)
                for bad in ({"skin_strength": True}, {"skin_strength": 1.26}, {"skin_strength": -1},
                            {"skin_stabilization": "false"}, {"skin_strength": None}):
                    self.assertEqual(client.put(url, json=bad).status_code, 400)
                updated = client.put(url, json={"skin_stabilization": True, "skin_strength": .75})
                self.assertTrue(updated.json()["skin_stabilization"])
                self.assertEqual(updated.json()["skin_strength"], .75)
        finally:
            work.shutdown()
        reopened = Workspace(work.home)
        self.addCleanup(reopened.shutdown)
        self.assertEqual(reopened.settings(), updated.json())

    def test_optional_precisions_in_studio(self):
        work = Workspace(self.root / "data")
        self.addCleanup(work.shutdown)
        ui = (ROOT / "desktop/ui/index.html").read_text("utf-8")
        for precision in PROFILES:
            self.assertIn(f"<option>{precision}</option>", ui)
            work.save_settings({"precision": precision})
            self.assertEqual(work.settings()["precision"], precision)
        with self.assertRaises(ValueError):
            work.save_settings({"precision": "INT4-unknown"})

    def test_queue_snapshots_and_legacy_default(self):
        work = Workspace(self.root / "data")
        self.addCleanup(work.shutdown)
        photo = self.root / "sample.png"
        Image.new("RGB", (64, 64)).save(photo)
        task = dict(task="Ref2VA", global_text="Person", reference_image=[str(photo)],
                    width=64, height=64, segments=[dict(end_frame=21, motion_text="Wave")])
        batch = {"video_shape": {(0, 0): 22}}

        def render(*args, speed_mode, **kwargs):
            return {"frames": 22, "speed_mode": speed_mode, "elapsed_seconds": 4.25, "first_preview_seconds": 2.5}

        work.engine = Mock()
        work.engine.render.side_effect = render
        with patch.dict(sys.modules, {
            "realita_native.engine": SimpleNamespace(Engine=Mock()),
            "realita_native.data": SimpleNamespace(ManifestItem=Mock(), build_batch=Mock(return_value=batch)),
            "realita_native.config": SimpleNamespace(InputConfig=Mock()),
        }):
            with work.condition:
                work.save_settings(dict(model_dir=str(self.root), speed_mode="turbo",
                                        skin_stabilization=True, skin_strength=.8))
                with self.assertRaises(ValueError):
                    work.enqueue([dict(task, settings={"skin_strength": 2})])
                with self.assertRaises(ValueError):
                    work.enqueue([dict(task, settings={"speed_mode": "unknown"})])
                fresh, legacy = work.enqueue([task, task])
                work.save_settings({"speed_mode": "off", "skin_strength": 1.1})
                old = work.job(legacy)["input"]
                old["settings"].pop("speed_mode")
                old["settings"].pop("skin_stabilization")
                old["settings"].pop("skin_strength")
                work.update(legacy, input=json.dumps(old))
                self.assertEqual(work.job(fresh)["input"]["settings"]["speed_mode"], "turbo")
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline and work.job(legacy)["status"] in ("queued", "running"):
                time.sleep(.01)
            jobs = {job["id"]: job for job in work.jobs()}
            self.assertEqual([c.kwargs["speed_mode"] for c in work.engine.render.call_args_list], ["turbo", "auto"])
            self.assertEqual([(c.kwargs["skin_stabilization"], c.kwargs["skin_strength"])
                              for c in work.engine.render.call_args_list], [(True, .8), (False, 1.)])
            for key, expected in ((fresh, "turbo"), (legacy, "auto")):
                job = jobs[key]
                self.assertEqual((job["status"], job["speed_mode"], job["elapsed_seconds"]), ("done", expected, 4.25))
                self.assertEqual(job["first_preview_seconds"], 2.5)

    def test_comfy_model_and_render(self):
        # Test the plugin entrypoint without a ComfyUI installation or CUDA.
        folders = SimpleNamespace(models_dir=str(self.root), add_model_folder_path=Mock(),
                                  get_folder_paths=lambda _: [], get_output_directory=lambda: str(self.root))
        routes = SimpleNamespace(post=lambda _: lambda fn: fn)
        server = SimpleNamespace(instance=SimpleNamespace(routes=routes, client_id="client", send_sync=Mock()))
        mm = SimpleNamespace(get_torch_device=lambda: SimpleNamespace(type="cpu"))
        with patch.dict(sys.modules, {
            "folder_paths": folders, "server": SimpleNamespace(PromptServer=server),
            "aiohttp": SimpleNamespace(web=Mock()), "torch": Mock(),
            "comfy": SimpleNamespace(model_management=mm), "comfy.model_management": mm,
            "comfy.utils": SimpleNamespace(ProgressBar=Mock()),
            "comfy_api.latest": SimpleNamespace(InputImpl=Mock()),
            "speed_entry_plugin.realita_native.engine": SimpleNamespace(Engine=Mock(), LiveCues=LiveCues),
        }):
            spec = importlib.util.spec_from_file_location("speed_entry_plugin", PLUGIN / "__init__.py")
            plugin = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = plugin
            spec.loader.exec_module(plugin)
            loader = plugin.NODE_CLASS_MAPPINGS["RealitaModel"]()
            for name in ("RealitaTextAV", "RealitaDrivenVideo", "RealitaVoiceAV", "RealitaManifest"):
                options = plugin.NODE_CLASS_MAPPINGS[name].INPUT_TYPES()["optional"]
                self.assertIs(options["skin_stabilization"][1]["default"], False)
                self.assertEqual(options["skin_strength"][1]["default"], 1.)
            choices = loader.INPUT_TYPES()["required"]["precision"][0]
            for precision in PROFILES:
                self.assertIn(precision, choices)
                self.assertEqual(loader.load("自动发现", precision, str(self.root), -1)[0]["precision"], precision)
            options, metadata = loader.INPUT_TYPES()["optional"]["speed_mode"]
            self.assertEqual((tuple(options), metadata["default"]), (SPEED_MODES, "auto"))
            args = ("自动发现", "Q4_0", str(self.root), -1, False, False)
            with self.assertRaises(ValueError):
                loader.load(*args, speed_mode="fast")
            old, = loader.load(*args)
            self.assertEqual(old.pop("speed_mode"), "auto")
            nodes = sys.modules["speed_entry_plugin.nodes"]
            nodes._engine = Mock()
            for mode in (*SPEED_MODES, None):
                model = loader.load(*args, speed_mode=mode)[0] if mode else old
                nodes._engine.render.return_value = {"frames": 22, "speed_mode": mode or "auto", "elapsed_seconds": 1.5}
                nodes._render(model, {"video_shape": {(0, 0): 22}}, 42, 22, False, "")
                kwargs = nodes._engine.render.call_args.kwargs
                self.assertEqual(kwargs["speed_mode"], mode or "auto")
                self.assertFalse(kwargs["fast_weights"])
                self.assertFalse(kwargs["fp8_gemm"])
                self.assertFalse(kwargs["skin_stabilization"])
                self.assertEqual(kwargs["skin_strength"], 1.)
                _, event, _ = server.instance.send_sync.call_args.args
                self.assertEqual((event["event"], event["speed_mode"], event["elapsed_seconds"]),
                                 ("end", mode or "auto", 1.5))
            nodes._render(old, {"video_shape": {(0, 0): 22}}, 42, 22, False, "",
                          skin_stabilization=True, skin_strength=.65)
            call = nodes._engine.render.call_args
            self.assertTrue(call.kwargs["skin_stabilization"])
            self.assertEqual(call.kwargs["skin_strength"], .65)


if __name__ == "__main__":
    unittest.main()
