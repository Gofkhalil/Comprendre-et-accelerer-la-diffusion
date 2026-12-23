"""Optional numerical check with random weights, not a trained-model evaluation."""
import unittest, importlib.util
@unittest.skipUnless(importlib.util.find_spec('torch'),'PyTorch not installed')
class SamplerTest(unittest.TestCase):
    def test_sampler(self):
        import torch
        from src.core import UNet,Diffusion
        torch.set_num_threads(2); model=UNet(5,8); diff=Diffusion(8,'cpu')
        for method,steps in [('DDPM',8),('DDIM',4)]:
            frames=[]
            a=diff.sample(model,torch.tensor([2]),method,steps,3,42,callback=lambda done,total,t,x:frames.append((done,total,t,x.shape)))
            self.assertEqual(tuple(a.shape),(1,1,28,28));self.assertTrue(torch.isfinite(a).all());self.assertEqual(frames[0][0],0);self.assertEqual(frames[-1][0],steps)
            b=diff.sample(model,torch.tensor([2]),method,steps,3,42)
            self.assertTrue(torch.allclose(a,b))
