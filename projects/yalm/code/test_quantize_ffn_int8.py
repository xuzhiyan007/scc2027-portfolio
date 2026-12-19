import tempfile
import unittest
from pathlib import Path
import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file
from quantize_ffn_int8 import convert, quantize


class QuantizationTests(unittest.TestCase):
    def test_nearest_even_and_zero_channel(self):
        values = np.array([[0,.5,1.5,2.5,-.5,-1.5,-2.5,127], [0]*8], dtype=np.float16)
        q, scale = quantize(values)
        np.testing.assert_array_equal(q[0], [0,0,2,2,0,-2,-2,127])
        np.testing.assert_array_equal(q[1], [0]*8)
        np.testing.assert_array_equal(scale, [1,1])

    def test_channel_independence_and_error_bound(self):
        values = np.array([[1,-2,3], [100,-200,300]], dtype=np.float16)
        q, scale = quantize(values)
        np.testing.assert_array_equal(q[0], q[1])
        error = np.abs(q.astype(np.float32)*scale[:,None]-values)
        self.assertTrue(np.all(error <= scale[:,None]/2 + 1e-5))

    def test_invalid_source(self):
        for values in (np.array([1,2]), np.array([[np.nan]]), np.array([[np.inf]])):
            with self.assertRaises(ValueError): quantize(values)

    def test_conversion_preserves_source_and_other_tensors(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source, target, manifest = root/'source.yalm', root/'target.yalm', root/'manifest.json'
            tensors = {f'model.layers.0.mlp.w{i}.weight': np.array([[1,-1],[0,0]], dtype=np.float16) for i in (1,2,3)}
            tensors['model.embed.weight'] = np.array([[.25,-.5]], dtype=np.float16)
            save_file(tensors, str(source), metadata={'dtype':'fp16','act_type':'silu','n_layers':'1'})
            before = source.read_bytes()
            result = convert(source,target,manifest)
            self.assertEqual(source.read_bytes(),before)
            self.assertEqual(len(result['matrices']),3)
            with safe_open(str(target),framework='numpy') as model:
                np.testing.assert_array_equal(model.get_tensor('model.embed.weight'),tensors['model.embed.weight'])
                self.assertEqual(model.get_tensor('model.layers.0.mlp.w1.weight').dtype,np.int8)
            with self.assertRaises(FileExistsError): convert(source,target,manifest)


if __name__ == '__main__': unittest.main()
