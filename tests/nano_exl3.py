#!/usr/bin/env python3
"""CPU contract tests for the Nano EXL3 directory and plan path."""
from __future__ import annotations

import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from text import nano_exl3  # noqa: E402
from text.official import OfficialDirError, require_official_dir  # noqa: E402
from text.plan import PlanError, ensure_startup_plan, verify_startup_plan  # noqa: E402
from text.spec import SpecError, nano_mtp_present, resolve_spec  # noqa: E402

sys.path.insert(0, str(ROOT / "tools"))
import layout as layout_id  # noqa: E402


def _write_exl3_dir(root: Path) -> None:
    (root / "config.json").write_text(json.dumps({
        "model_type": "nemochonk",
        "text_config": {"hidden_size": 3072, "hybrid_layer_pattern": "M-"},
        "vision_config": {"hidden_size": 2048},
    }))
    (root / "quantization_config.json").write_text(json.dumps({
        "quant_method": "exl3",
        "bits": 3.12,
        "codebook": "mul1",
        "head_bits": 4,
    }))
    (root / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {
            "lm_head.trellis": "model-00001-of-00001.safetensors",
            "lm_head.suh": "model-00001-of-00001.safetensors",
            "lm_head.svh": "model-00001-of-00001.safetensors",
        }
    }))
    (root / "tekken.json").write_text("{}")
    (root / "model-00001-of-00001.safetensors").write_bytes(b"exl3-fixture")


class NanoExl3Tests(unittest.TestCase):
    def test_detects_exl3_and_refuses_basalt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_exl3_dir(root)
            self.assertTrue(nano_exl3.looks_like_nano_exl3_dir(root))
            self.assertEqual(require_official_dir(root), root.resolve())
            (root / "model.basalt").write_bytes(b"no")
            with self.assertRaises((OfficialDirError, nano_exl3.NanoExl3Error)):
                require_official_dir(root)

    def test_plan_round_trip_and_kernel(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "model"
            cache = Path(tmp) / "cache"
            root.mkdir()
            _write_exl3_dir(root)
            plan_dir = ensure_startup_plan(root, cache, pin_official=False)
            plan = json.loads((plan_dir / "execution.kplan").read_text())
            self.assertEqual(plan["kernel"], nano_exl3.KERNEL)
            self.assertEqual(plan["mapping"], nano_exl3.MAPPING)
            kir = json.loads((plan_dir / "model.kir").read_text())
            self.assertEqual(plan["layout"], kir["layout"])
            self.assertEqual(plan["layout_id"], layout_id.layout_id(plan["layout"]))
            self.assertEqual(plan["defaults"]["layout_id"], plan["layout_id"])
            defaults = layout_id.read_kplan_defaults(plan)
            selected = layout_id.select_kplan_kernel(defaults)
            self.assertEqual(selected["family"], "mistral5")
            self.assertEqual(selected["kernels"]["experts"], "basalt.mistral5.exl3")
            verify_startup_plan(root, cache, pin_official=False)
            launch = LAUNCH
            if launch is not None:
                env = os.environ.copy()
                env.pop("KESTREL_PYTHON", None)
                checked = subprocess.run(
                    [str(launch), "--model-dir", str(root), "--cache", str(cache),
                     "--mock-engine", "--check"],
                    text=True, capture_output=True, env=env)
                self.assertEqual(checked.returncode, 0, checked.stderr)
                self.assertIn("accepted Nano EXL3 directory", checked.stdout)
                stale = dict(plan)
                stale.pop("layout_id", None)
                stale.pop("layout", None)
                stale["defaults"] = dict(plan["defaults"])
                stale["defaults"].pop("layout_id", None)
                (plan_dir / "execution.kplan").write_text(json.dumps(stale))
                rewritten = subprocess.run(
                    [str(launch), "--model-dir", str(root), "--cache", str(cache),
                     "--mock-engine", "--check"],
                    text=True, capture_output=True, env=env)
                self.assertEqual(rewritten.returncode, 0, rewritten.stderr)
                restored = json.loads((plan_dir / "execution.kplan").read_text())
                self.assertEqual(restored["layout_id"], plan["layout_id"])
                self.assertEqual(restored["defaults"]["layout_id"], plan["layout_id"])
                mismatched = dict(restored)
                mismatched["defaults"] = dict(restored["defaults"])
                mismatched["defaults"]["layout_id"] = "0" * 64
                (plan_dir / "execution.kplan").write_text(json.dumps(mismatched))
                refused = subprocess.run(
                    [str(launch), "--model-dir", str(root), "--cache", str(cache),
                     "--mock-engine", "--check"],
                    text=True, capture_output=True, env=env)
                self.assertNotEqual(refused.returncode, 0)
                self.assertIn("layout", refused.stderr)
            key = nano_exl3.autotune_format_key(root)
            self.assertEqual(key[0], "exl3")
            self.assertTrue(any(item.startswith("quantization_config.json:") for item in key))

    def test_stale_model_dir_plan_is_rewritten_in_place(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "model"
            cache = Path(tmp) / "cache"
            root.mkdir()
            cache.mkdir()
            _write_exl3_dir(root)
            nano_exl3.create_plan(root, None, pin_official=False)
            plan = json.loads((root / "execution.kplan").read_text())
            plan.pop("layout_id", None)
            plan.pop("layout", None)
            plan["defaults"] = dict(plan.get("defaults") or {})
            plan["defaults"].pop("layout_id", None)
            (root / "execution.kplan").write_text(json.dumps(plan))
            verified = verify_startup_plan(root, cache, pin_official=False)
            self.assertEqual(verified, root.resolve())
            restored = json.loads((root / "execution.kplan").read_text())
            self.assertTrue(restored.get("layout_id"))
            self.assertEqual(restored["defaults"]["layout_id"], restored["layout_id"])
            self.assertFalse((cache / "execution.kplan").exists())

    def _strip_layout_id(self, dest: Path) -> None:
        plan = json.loads((dest / "execution.kplan").read_text())
        plan.pop("layout_id", None)
        plan.pop("layout", None)
        plan["defaults"] = dict(plan.get("defaults") or {})
        plan["defaults"].pop("layout_id", None)
        (dest / "execution.kplan").write_text(json.dumps(plan))

    def test_stale_plan_rewrite_keeps_lock_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "model"
            root.mkdir()
            _write_exl3_dir(root)
            nano_exl3.create_plan(root, None, pin_official=False)
            original = (root / "model.lock").read_bytes()
            self._strip_layout_id(root)
            (root / "model-00001-of-00001.safetensors").write_bytes(b"exl3-fixture-changed")
            with self.assertRaises(nano_exl3.NanoExl3Error) as raised:
                nano_exl3.verify_plan(root, None, pin_official=False)
            self.assertIn("hash mismatch", str(raised.exception))
            self.assertEqual((root / "model.lock").read_bytes(), original)
            stale = json.loads((root / "execution.kplan").read_text())
            self.assertFalse(stale.get("layout_id"))

    def test_stale_plan_rewrite_keeps_unpinned_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "model"
            root.mkdir()
            _write_exl3_dir(root)
            nano_exl3.create_plan(root, None, pin_official=False, unpinned=True)
            original = json.loads((root / "model.lock").read_text())
            self.assertTrue(original.get("unpinned"))
            self._strip_layout_id(root)
            with self.assertRaises(nano_exl3.NanoExl3Error) as raised:
                nano_exl3.verify_plan(root, None, pin_official=True)
            self.assertIn("unpinned plan", str(raised.exception))
            lock = json.loads((root / "model.lock").read_text())
            self.assertTrue(lock.get("unpinned"))
            stale = json.loads((root / "execution.kplan").read_text())
            self.assertFalse(stale.get("layout_id"))
            verified = nano_exl3.verify_plan(root, None, pin_official=False, unpinned=True)
            self.assertEqual(verified, root.resolve())
            restored = json.loads((root / "execution.kplan").read_text())
            self.assertTrue(restored.get("layout_id"))
            rewritten = json.loads((root / "model.lock").read_text())
            self.assertTrue(rewritten.get("unpinned"))

    def test_official_mxfp4_dir_is_not_exl3(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "params.json").write_text("{}")
            (root / "config.json").write_text("{}")
            (root / "quantization_config.json").write_text('{"quant_method":"exl3"}')
            (root / "model.safetensors.index.json").write_text("{}")
            (root / "tekken.json").write_text("{}")
            self.assertFalse(nano_exl3.looks_like_nano_exl3_dir(root))

    def test_exl3_prompt_relu2_rounds_to_bf16_before_square(self):
        source = (ROOT / "third_party/basalt/src/models/mistral5/kernels/moe_ring.cu").read_text()
        self.assertIn("__float2bfloat16(cap * tanhf(v / cap))", source)
        self.assertIn("v = c > 0.f ? c * c : 0.f;", source)

        def bf16_round(value: float) -> float:
            bits = struct.unpack(">I", struct.pack(">f", value))[0]
            if (bits & 0x7F800000) == 0x7F800000:
                return value
            bits += 0x7FFF + ((bits >> 16) & 1)
            bits &= 0xFFFF0000
            return struct.unpack(">f", struct.pack(">I", bits))[0]

        cap = 16.0
        raw = cap * math.tanh(1.0001 / cap)
        rounded = bf16_round(raw)
        self.assertNotEqual(raw, rounded)
        self.assertNotEqual(raw * raw, rounded * rounded)

    def test_exl3_config_declares_mtp(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "model"
            root.mkdir()
            _write_exl3_dir(root)
            self.assertFalse(nano_mtp_present(root))
            config = json.loads((root / "config.json").read_text())
            config["text_config"]["mtp_num_hidden_layers"] = 1
            config["text_config"]["mtp_depth"] = 3
            (root / "config.json").write_text(json.dumps(config))
            self.assertTrue(nano_mtp_present(root))
            self.assertEqual(resolve_spec("nano", root, 2), 2)
            self.assertEqual(resolve_spec("nano", root, None), 2)
            self.assertEqual(resolve_spec("nano", root, 0), 0)

    def test_stale_kernel_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "model"
            cache = Path(tmp) / "cache"
            root.mkdir()
            _write_exl3_dir(root)
            plan_dir = ensure_startup_plan(root, cache, pin_official=False)
            plan = json.loads((plan_dir / "execution.kplan").read_text())
            plan["kernel"] = "kestrel-basalt/mistral5/bf16-mxfp4"
            plan["defaults"]["kernel"] = plan["kernel"]
            (plan_dir / "execution.kplan").write_text(json.dumps(plan))
            with self.assertRaises((PlanError, nano_exl3.NanoExl3Error, layout_id.LayoutError)):
                verify_startup_plan(root, cache, pin_official=False)


LAUNCH = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else None


if __name__ == "__main__":
    if len(sys.argv) > 1:
        sys.argv = [sys.argv[0]]
    unittest.main()
