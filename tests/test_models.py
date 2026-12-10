import unittest
import numpy as np
import experiment as original
from robust.experiment import A,Z,law,cvar,robust_cvar
class TestModels(unittest.TestCase):
    def test_allocations(self):
        x=original.allocations();self.assertEqual(len(x),1291);self.assertTrue(np.all(x.sum(1)==1000));self.assertTrue(np.all(x<=600))
    def test_marginal_preservation(self):
        d,r=original.simulate(500,42);y=original.independent(d,r,43)
        for flag in (True,False):np.testing.assert_array_equal(np.sort(d[r==flag],axis=0),np.sort(y[r==flag],axis=0))
    def test_loss(self):
        np.testing.assert_array_equal(original.loss_matrix(np.array([[100,200,300,400]]),np.array([[200,200,200,400]])),[[100]])
    def test_moment_equality(self):
        a=np.array([.13,.14,.17,.24]);p=law(a,.04,0);q=law(a,.04,.04)
        np.testing.assert_allclose(A@p,A@q,atol=1e-12);self.assertAlmostEqual(p.sum(),1);self.assertGreater(q[-1],p[-1])
        l=Z@np.array([250]*4);bound=robust_cvar(l,A@p,.9)
        for t in np.linspace(0,.04,21):self.assertGreaterEqual(bound+1e-7,cvar(law(a,.04,t),l[:,None],.9)[0])
    def test_fractional_cvar(self):
        self.assertAlmostEqual(cvar(np.array([.95,.05]),np.array([[0],[100]]),.9)[0],50.)
if __name__=='__main__':unittest.main()
