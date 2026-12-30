import unittest
from benchmark import medal,score
class Tests(unittest.TestCase):
    def test_matrix(self):
        r=score([0,1,2],[0,0,2])
        self.assertAlmostEqual(r['macro_f1'],5/9)
        self.assertEqual(r['actual_rows'][1][0],1)
    def test_levels(self):
        for v,level in zip([.74999,.75,.85,.90,.95],['No medal','Bronze','Silver','Gold','Platinum']):
            self.assertEqual(medal(.7,v),level)
    def test_improvement(self):
        self.assertEqual(medal(.95,.95),'No medal')
        self.assertEqual(medal(.97,.96),'No medal')
if __name__=='__main__':unittest.main()
