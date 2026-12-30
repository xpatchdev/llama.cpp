import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resources/frontend"))
from backends import llama_cpp, pytorch
from interfaces import daughter_eim1 as daughter
import main


class FrontendTests(unittest.TestCase):
    def test_linked_recipes(self):
        root = Path(__file__).resolve().parents[1]
        doc = json.loads((root / "setup.json").read_text())
        recipes = {}
        for name, digest in doc["recipeFiles"].items():
            data = (root / "recipes" / f"{name}.{digest}.json").read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), digest)
            recipes[name] = json.loads(data)
        selected = doc["workloads"]["dev"]["image"]["nodeId"]
        nodes = {node["id"]: node for node in doc["imageGraph"]["nodes"]}
        self.assertEqual(nodes[selected]["recipeId"], "ai-frontend")
        self.assertEqual(recipes["ai-frontend"]["ports"], [{"host": 8080, "container": 8080}])
        for key, parent in [("ai-frontend", "pytorch-dev"), ("pytorch-dev", "llama-cpp-dev")]:
            recipe = recipes[key]
            steps = {node["id"]: node for node in recipe["nodes"]}
            output = steps[recipe["output"]]
            self.assertEqual(steps[output["parentId"]]["recipeId"], parent)
            self.assertEqual(output["baseArg"], "NOSH_IMAGE")

    def test_switch_backends(self):
        actions = ["1", "B", "2", "B", "R", "Q"]
        with (
            patch("builtins.input", side_effect=actions) as read,
            patch("sys.stdout", new_callable=io.StringIO) as output,
            patch("sys.stdin.isatty", return_value=True),
            patch("sys.stdout.isatty", return_value=True),
            patch.object(main, "hardware", return_value="CPU"),
            patch.object(llama_cpp, "unavailable", return_value=None),
            patch.object(pytorch, "unavailable", return_value=None),
        ):
            main.main()
        self.assertEqual(sum("Select model" in call.args[0] for call in read.call_args_list), 2)
        self.assertIn("Python shell", output.getvalue())

    def test_model_roots(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "nested/daughter-eim1"
            folder.mkdir(parents=True)
            for name in ("ggml-vocab-test.gguf", "mmproj-a.gguf", "a-00002-of-00002.gguf", "a-00001-of-00002.gguf"):
                (folder / name).touch()
            with patch.object(llama_cpp, "ROOT", root), patch.object(pytorch, "ROOT", root):
                self.assertEqual(llama_cpp.models(), [folder / "a-00001-of-00002.gguf"])
                self.assertEqual(pytorch.models(), [])
                for name in daughter.FILES:
                    (folder / name).touch()
                self.assertEqual(pytorch.models(), [folder])
                with patch.object(pytorch, "ROOT", folder):
                    self.assertEqual(pytorch.models(), [folder])
                with self.assertRaisesRegex(ValueError, "Unrecognized"):
                    daughter.load(folder)

    def test_invalid_settings(self):
        with patch("builtins.input", side_effect=["0", "nan", "inf", "1025", "x"]):
            for kind, low, high in [(float, 0.01, 5)] * 3 + [(int, 1, 1024)] * 2:
                with self.assertRaises(ValueError):
                    daughter.number("Value", kind, low, high)

    def test_daughter(self):
        if pytorch.unavailable() or not pytorch.models():
            self.skipTest("Needs PyTorch and local Daughter EIM1 files")
        folder = pytorch.models()[0]
        model = daughter.load(folder)
        expected = model.generate("~今夜的月", 140, temperature=0.85, seed=0)
        actions = ["E", "X", "E", "~今夜的月", "S", "0", "L", "140", "G", "G", "B"]
        with patch("builtins.input", side_effect=actions), patch("sys.stdout", new_callable=io.StringIO) as output:
            daughter.run(folder, daughter.Settings())
        self.assertIn("Unsupported characters", output.getvalue())
        self.assertEqual(output.getvalue().count(expected[1:]), 2)


if __name__ == "__main__":
    unittest.main()
