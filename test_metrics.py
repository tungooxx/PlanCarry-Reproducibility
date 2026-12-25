import unittest
from report import balanced
from aggregate import aggregate

class Metrics(unittest.TestCase):
    def test_constant(self):
        for n in (0,99):
            self.assertEqual(balanced(n,n,99),0.5)

    def test_coverage(self):
        rows = [dict(case='demo',policy='KV',phase='C',j=j,status='OK' if j<5 else 'BLOCKED',
                     native=int(j<4),semantic=int(j<3),false_infeasible=0) for j in range(1,11)]
        self.assertEqual(list(aggregate(rows,1)),[('KV',4,3,2,0)])
        for bad in (rows[:-1],rows+rows[:1]):
            with self.assertRaises(ValueError):
                list(aggregate(bad,1))
