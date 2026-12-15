import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "version/v8/scripts"))
import convert_gguf_to_bump_v8 as converter


class AssistantTests(unittest.TestCase):
    def setUp(self):
        self.meta = {"general.architecture": "gemma4-assistant"}
        self.meta.update(
            {
                "gemma4-assistant." + key: value
                for key, value in {
                    "block_count": 2,
                    "nextn_predict_layers": 2,
                    "attention.shared_kv_layers": 2,
                    "attention.sliding_window_pattern": [True, False],
                    "embedding_length": 256,
                    "embedding_length_out": 1536,
                    "feed_forward_length": 2048,
                    "attention.head_count": 4,
                    "attention.head_count_kv": 1,
                    "attention.key_length": 512,
                    "attention.value_length": 512,
                    "attention.key_length_swa": 256,
                    "attention.value_length_swa": 256,
                    "rope.dimension_count": 512,
                }.items()
            }
        )
        shapes = {
            "token_embd": (256, 1024),
            "output_norm": (256,),
            "rope_freqs": (256,),
            "nextn.pre_projection": (3072, 256),
            "nextn.post_projection": (256, 1536),
        }
        for i, dim in enumerate((256, 512)):
            for norm in ("attn_norm", "ffn_norm", "post_attention_norm", "post_ffw_norm"):
                shapes[f"blk.{i}.{norm}"] = (256,)
            shapes.update(
                {
                    f"blk.{i}.attn_q": (256, 4 * dim),
                    f"blk.{i}.attn_output": (4 * dim, 256),
                    f"blk.{i}.attn_q_norm": (dim,),
                    f"blk.{i}.layer_output_scale": (1,),
                    f"blk.{i}.ffn_gate": (256, 2048),
                    f"blk.{i}.ffn_up": (256, 2048),
                    f"blk.{i}.ffn_down": (2048, 256),
                }
            )
        self.tensors = {}
        for role, dims in shapes.items():
            name = role + ".weight"
            dtype = converter.GGML_TYPE_Q4_K if len(dims) == 2 else converter.GGML_TYPE_F32
            self.tensors[name] = converter.TensorInfo(name, dims, dtype, 0)

    def test_shared_kv_geometry(self):
        result = converter.gemma4_assistant_manifest(self.meta, self.tensors, 64)
        self.assertEqual(result["target_embedding_length"], 1536)
        self.assertEqual(len(result["tensors"]), 27)
        self.assertFalse(result["executable"])
        self.assertFalse(result["target_pair_verified"])
        self.assertEqual(result["ordered_embedding_sidecars"], "absent")

    def test_mismatch(self):
        for key, value in [
            ("embedding_length_out", 2560),
            ("attention.shared_kv_layers", 1),
            ("attention.sliding_window_pattern", [False, True]),
            ("nextn_predict_layers", True),
        ]:
            with self.assertRaises(converter.GGUFError):
                converter.gemma4_assistant_manifest(
                    {**self.meta, "gemma4-assistant." + key: value}, self.tensors, 0
                )
        self.tensors["blk.0.attn_k.weight"] = self.tensors["blk.0.attn_q.weight"]
        with self.assertRaises(converter.GGUFError):
            converter.gemma4_assistant_manifest(self.meta, self.tensors, 0)
