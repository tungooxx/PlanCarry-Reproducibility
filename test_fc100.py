import hashlib
import json
import unittest
from dataset.fc100 import SOURCE, SOURCE_SHA, ORACLE_SHA, construct, feasible

class FC100Test(unittest.TestCase):
    def test_full_trajectory(self):
        self.assertEqual(hashlib.sha256(SOURCE.read_bytes()).hexdigest(),SOURCE_SHA)
        data = json.loads(SOURCE.read_text())
        public, oracle, audit = construct(data)
        self.assertEqual(audit,dict(initial=6,repaired=73,preserved=927))
        self.assertEqual(len(public),100)
        self.assertEqual(len(oracle),100)
        self.assertEqual(hashlib.sha256(json.dumps(oracle,sort_keys=True,separators=(',',':')).encode()).hexdigest(),ORACLE_SHA)
        for row,answer in zip(data['cases'],oracle):
            r = public[row['case']]
            self.assertEqual(len(r['steps']),10)
            self.assertEqual(len(answer['steps']),10)
            self.assertTrue(feasible(answer['p1_facts']))
            old = dict(row['original_facts'])
            old['opening'] += 15
            state = dict(answer['p1_facts'])
            for (key,delta),event,gold in zip(row['updates'],r['steps'],answer['steps']):
                old[key] += delta
                state[event['field']] += event['delta']
                self.assertEqual(state,gold['facts'])
                self.assertTrue(feasible(state))
                if feasible(old):
                    self.assertEqual(state,old)
                self.assertTrue({'facts','target','feasible'}.isdisjoint(event))
