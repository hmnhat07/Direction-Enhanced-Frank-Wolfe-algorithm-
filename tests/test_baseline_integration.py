import unittest
import numpy as np
from feasible_sets import Box, ScaledSimplex
from problem import VIProblem
from runner import run

class BaselineIntegration(unittest.TestCase):
    def test_all_new_plugins(self):
        for U in (Box(-1, 1), ScaledSimplex(2)):
            U.bind_dimension(2)
            for star in (np.zeros(2), None):
                p = VIProblem('test', 2, lambda x:x, 1., U, np.array([.5,.4]), star)
                for key in ('FBF','Konnov','Yan31','Yan32'):
                    with self.subTest(U=U, star=star, key=key):
                        r = run(p, {'max_iter':10}, key)
                        self.assertTrue(np.isfinite(r.final_error))
                        self.assertEqual(len(r.errors), len(r.times))
                        self.assertLessEqual(r.n_iter, 10)
                        self.assertEqual(len(r.iterates),len(r.errors))
                        self.assertLessEqual(r.final_error,r.errors[0])
