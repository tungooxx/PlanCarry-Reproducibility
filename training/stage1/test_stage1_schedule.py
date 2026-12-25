import unittest
try:from schedule_stage1 import make_batches, assign, expected_steps
except ImportError:make_batches=assign=expected_steps=None
class Schedule(unittest.TestCase):
 def test_full_coverage(self):
  self.assertTrue(callable(make_batches),'missing schedule')
  rows=[{'id':str(i),'input_ids':[0]*(10+i*3)} for i in range(31)]
  a=make_batches(rows,61208)
  self.assertEqual(sorted(i for b in a for i in b),list(range(31)))
  self.assertEqual(len(a),expected_steps(31))
  self.assertEqual(a,make_batches(rows,61208))
  for b in a:
   x=assign(rows,b,2)
   self.assertEqual(sorted(i for q in x for i in q),sorted(b))
   self.assertEqual(len(x),2)
 def test_single_final_sample(self):
  self.assertTrue(callable(assign),'missing schedule')
  rows=[{'input_ids':[0]*10}]
  self.assertEqual(assign(rows,[0],2),[[0],[]])
if __name__=='__main__':unittest.main()
