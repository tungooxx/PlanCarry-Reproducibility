import unittest
from pathlib import Path
from comparison import load, stats, tables

class ComparisonTest(unittest.TestCase):
    def test_readme(self):
        self.assertIn('\n'.join(tables()), Path(__file__).with_name('README.md').read_text())

    def test_reference_counts(self):
        groups, subset = load()
        self.assertEqual(len(subset),24)
        for arm,expected in [('FULL',(100,1000,1000,417,93,10)),
                             ('PIP_ORIGINAL',(100,1000,1000,333,74,39)),
                             ('SELF_SUMMARY',(3,1000,238,92,53,8))]:
            group=groups['Read_E1','C',arm]
            self.assertEqual(stats(group,group),expected)
        for a in ['Read_E2','Read_E3','W_E3','Joint_E2','Joint_E3','LW','LJoint']:
            for p,n in [('C',240),('R',72)]:
                for m in ['PLAN','REENCODE']+([] if a.startswith('L') else ['BOUNDED']):
                    group=groups[a,p,m]
                    self.assertEqual(set(group),subset)
                    self.assertEqual(stats(group,subset)[1],n)
