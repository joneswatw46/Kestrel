"""Check the native-to-upstream seams omitted from the CPU link."""
from hashlib import sha256
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2]
VENDOR = ROOT / "third_party/basalt"
NANO = VENDOR / "src/models/mistral5"


class Wiring(unittest.TestCase):
    def test_prompt_topk(self):
        # Upstream #4180. Preserve the full kernel, including the barrier before resetting n_gt.
        self.assertIn('#include "sdsa_sampled.cuh"', (NANO / "kernels/sdsa.cu").read_text())
        kernel = (NANO / "kernels/sdsa_sampled.cuh").read_bytes()
        self.assertEqual(sha256(kernel).hexdigest(), "ae357eb92fb76ee233fec044a469033a55f449f856c417ecb111762d1faeca73")

    def test_native_storage(self):
        model = (NANO / "model.cpp").read_text()
        load = model.split("bool Mistral5Model::mx8(", 1)[1].split("bool Mistral5Model::bf16(", 1)[0]
        self.assertIn("m.bf16 =", load)
        self.assertIn("dense_buf(t->bytes)", load)
        self.assertNotIn("device_buf(", load)
        self.assertIn("FileRange(expert_path, 0, experts->size(), experts)", model)
        self.assertIn("s.fd = expert_fd()", model)
        self.assertIn("file_ring_.open(experts.path, m_.expert_fd()", (NANO / "prompt_files.cpp").read_text())

    def test_kernel_targets(self):
        self.assertIn('set(BASALT_MODELS "mistral5;museglimmer"', (ROOT / "CMakeLists.txt").read_text())
        self.assertIn("src/kernels/cuda/bf16_vhead.cu", (VENDOR / "cmake/core_libs.cmake").read_text())
        self.assertIn("n_in != 4096", (VENDOR / "src/kernels/cuda/native_bf16.cu").read_text())
        for model, targets in (("mistral5", ("native_expert_fp32.cu", "window_gemm")),
                               ("museglimmer", ("stq_dense_kernels", "muse_tokenizer.cpp"))):
            cmake = (VENDOR / f"src/models/{model}/{model}.cmake").read_text()
            for target in (*targets, "adapter_bank", "native_pack.cpp", "native_plan.cpp"):
                self.assertIn(target, cmake)

    def test_adapter_config(self):
        import sys
        import json
        import tempfile
        sys.path.insert(0, str(VENDOR))
        from serve.config import build_parser, model_settings
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            path.write_text(json.dumps({"version": 2, "models": [
                {"alias": "fixture", "model": "base.basalt"},
                {"alias": "tuned", "base": "fixture", "adapter": {"file": "delta", "scale": 0.5}},
            ]}))
            [(settings, _, args, _)] = model_settings(build_parser(), ["--config", str(path)])
            self.assertEqual(settings.adapters[0][0].alias, "tuned")
            self.assertEqual(args[args.index("--adapter") + 1], f"{path.resolve().parent}/delta,scale=0.5,name=tuned")
        self.assertIn("lreq.adapters = o.adapters", (VENDOR / "src/program/generate/adapter.cpp").read_text())


if __name__ == "__main__":
    unittest.main()
