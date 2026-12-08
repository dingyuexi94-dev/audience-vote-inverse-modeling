import importlib.util
import unittest
import numpy as np
from audience_vote.inference import is_feasible, max_entropy
from audience_vote.sampling import hit_and_run
from audience_vote.sensitivity import weighted_scores, lowest_candidates, critical_weights


class CoreTests(unittest.TestCase):
    def test_constraints_and_input_checks(self):
        self.assertTrue(is_feasible([0.25, 0.75], [0, 0], 0))
        self.assertFalse(is_feasible([0.75, 0.25], [0, 0], 0))
        self.assertFalse(is_feasible([0.3, 0.3], [0, 0], 0))
        with self.assertRaises(ValueError): is_feasible([1], [0], 0)
        with self.assertRaises(ValueError): is_feasible([0.5,0.5], [0,0], True)

    def test_sampler_feasibility_and_simple_uniform_target(self):
        # In this two-dimensional example, v[0] is uniform on [0, 0.5].
        samples = hit_and_run([0,0], 0, [0.25,0.75], draws=4000, burn=50, seed=12)
        self.assertEqual(samples.shape, (4000,2))
        self.assertTrue(all(is_feasible(v,[0,0],0) for v in samples))
        self.assertAlmostEqual(float(samples[:,0].mean()),0.25,delta=0.015)
        np.testing.assert_array_equal(samples, hit_and_run([0,0],0,[0.25,0.75],draws=4000,burn=50,seed=12))

    def test_sampler_rejects_invalid_and_zero_volume(self):
        with self.assertRaises(ValueError): hit_and_run([0,0],0,[0.8,0.2],draws=2)
        with self.assertRaises(ValueError): hit_and_run([1,0],0,[0,1],draws=2)

    def test_sensitivity_boundaries_and_ties(self):
        j=[0,1]; f=[0.75,0.25]
        np.testing.assert_allclose(weighted_scores(j,f,0),j)
        np.testing.assert_allclose(weighted_scores(j,f,1),f)
        self.assertEqual(lowest_candidates(j,f,0).tolist(),[0])
        self.assertEqual(lowest_candidates(j,f,1).tolist(),[1])
        bp=critical_weights(j,f);self.assertEqual(len(bp),1)
        self.assertAlmostEqual(bp[0][2],2/3)
        self.assertEqual(lowest_candidates(j,f,2/3).tolist(),[0,1])
        with self.assertRaises(ValueError): weighted_scores(j,[0.2,0.2],0.5)

    def test_three_candidate_chains_and_simple_rhat(self):
        scores=[0.60,0.50,0.40]
        starts=[[0.20,0.35,0.45],[0.15,0.30,0.55],[0.10,0.45,0.45]]
        chains=np.array([hit_and_run(scores,0,start,draws=3000,burn=1000,thin=2,seed=i) for i,start in enumerate(starts)])
        self.assertTrue(all(is_feasible(v,scores,0,1e-8) for v in chains.reshape(-1,3)))
        # Classical R-hat for the first share: a smoke diagnostic, not proof of convergence.
        x=chains[:,:,0];n=x.shape[1];W=np.mean(np.var(x,axis=1,ddof=1));B=n*np.var(np.mean(x,axis=1),ddof=1)
        rhat=np.sqrt(((n-1)/n*W+B/n)/W)
        self.assertLess(rhat,1.05)

    def test_invalid_inputs(self):
        for v in ([-0.1,1.1], [float("nan"),1], [0.1,0.1]):
            self.assertFalse(is_feasible(v,[0,0],0))
        with self.assertRaises(ValueError): max_entropy([0,0],0,epsilon=0.5)
        with self.assertRaises(ValueError): lowest_candidates([0,1],[0.5,0.5],0.5,atol=-1)
        with self.assertRaises(ValueError): weighted_scores([0,1],[0.5,0.5],1.1)

    @unittest.skipUnless(importlib.util.find_spec('cvxpy'), 'cvxpy not installed in this environment')
    def test_maxent_feasible_and_infeasible(self):
        out=max_entropy([0,0],0)
        self.assertIn(out.status, ('optimal','optimal_inaccurate'))
        np.testing.assert_allclose(out.shares,[0.5,0.5],atol=1e-4)
        self.assertTrue(is_feasible(out.shares,[0,0],0))
        out=max_entropy([2,0],0)
        self.assertIn(out.status, ('infeasible','infeasible_inaccurate'))
        self.assertIsNone(out.shares)
        out=max_entropy([0,0],0,solver='NONEXISTENT_SOLVER')
        self.assertTrue(out.status.startswith('solver_error:'))
        self.assertIsNone(out.shares)

if __name__ == '__main__': unittest.main()
