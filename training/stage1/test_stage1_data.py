import unittest
from pathlib import Path
import json
try:
    from prepare_stage1 import ipc_example, recorded_example, encode, render, tokenizer
except ImportError:
    ipc_example=recorded_example=encode=render=tokenizer=None
class TestData(unittest.TestCase):
    def test_native_ipc_replay(self):
        self.assertTrue(callable(ipc_example),'missing IPC conversion')
        root=Path('../MULTIDOMAIN_PUBLIC_SOURCE_20261208/SHORT_QWEN_ONE')
        row=ipc_example('transport', 'test-p02', root/'domain.pddl',root/'problem.pddl',root/'reference.plan',minimum=4)
        self.assertEqual(row['n_actions'],4)
        self.assertTrue(row['native_goal'])
        m=row['messages']
        self.assertIn('drive v1 l2 l1',m[3]['content'])
        self.assertNotIn('drop v1 l2 p1',m[3]['content'])
        self.assertIn('drop v1 l2 p1',m[5]['content'])
        self.assertIn('capacity',m[4]['content'])
        self.assertNotIn('(:init',m[1]['content'])
    def test_exact_chat_ids_and_mask(self):
        self.assertTrue(callable(tokenizer),'missing tokenizer conversion')
        t=tokenizer()
        m=json.loads(Path('../TRAIN_MESSAGES.jsonl').read_text().splitlines()[0])
        r=json.loads(Path('../TRAIN_ENCODED.jsonl').read_text().splitlines()[0])
        z=encode(t,dict(m,split='train'))
        self.assertEqual(z['input_ids'],r['input_ids'])
        self.assertEqual(z['spans'],r['spans'])
        self.assertEqual(z['labels'],r['labels'])
    def test_recorded_no_future_lookahead(self):
        self.assertTrue(callable(recorded_example),'missing recorded conversion')
        a={'id':'test','conversations':[{'from':'human','value':'Task: get an answer'}]}
        for i in range(9):
            a['conversations'] += [{'from':'gpt','value':'Thought: plan step '+str(i)+'\nAction: query'+str(i)}, {'from':'human','value':'Observation: result'+str(i)}]
        r=recorded_example('intercode_sql',a,set())
        self.assertIsNotNone(r)
        m=r['messages']
        self.assertEqual(len(m),6)
        self.assertEqual(m[0]['role'],'system')
        self.assertEqual(m[3]['role'],'assistant')
        self.assertEqual(m[5]['role'],'assistant')
        self.assertNotIn(m[5]['content'],''.join(x['content'] for x in m[:5]))
        self.assertEqual(r['n_actions'],9)
    def test_short_excluded(self):
        self.assertTrue(callable(recorded_example),'missing recorded conversion')
        a={'id':'short','conversations':[{'from':'human','value':'task'}]+[v for i in range(7) for v in [{'from':'gpt','value':'Thought: step\nAction: x'}, {'from':'human','value':'Observation: y'}]]}
        self.assertIsNone(recorded_example('intercode_sql',a,set()))
if __name__=='__main__':unittest.main()
