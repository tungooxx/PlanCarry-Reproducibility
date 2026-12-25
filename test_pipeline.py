import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
import pipeline as p

class ChainTest(unittest.TestCase):
    def test_new_weights_and_lineage(self):
        with tempfile.TemporaryDirectory() as tmp:
            w = Path(tmp)
            tr = w/'training'
            p.write(w/'inputs.json',dict(tokenizer='tok',public='inputs'))
            def adapter(folder,epoch):
                folder.mkdir(parents=True)
                meta = dict(epoch=epoch)
                for name,key in p.FILES.items():
                    (folder/name).write_text(str(epoch)+name)
                    meta[key] = p.sha(folder/name)
                return meta

            def launch(folder,script,*args):
                if script == 'train_stage1_six.py':
                    src = folder/'outputs/epoch6'
                    p.write(src/'CHECKPOINT.json',adapter(src,6))
                    p.write(src.parent/'TRAIN_DONE.json',dict(epochs=6))
                elif script == 'fresh_kd.py':
                    par = p.read(tr/'parent/CHECKPOINT.json')
                    self.assertEqual(par['weights_sha'],p.sha(tr/'parent/adapter_model.safetensors'))
                    self.assertEqual(args[-1],str(w/'kd'))
                    if args[0]=='--prepare-kd':
                        kd = w/'kd'
                        kd.mkdir()
                        (kd/'a.pt').write_bytes(b'target')
                        rows = {str(i):dict(file='a.pt',sha=p.sha(kd/'a.pt')) for i in range(617)}
                        p.write(kd/'manifest.json',dict(rows=rows,meta=dict(weights=par['weights_sha'],adapter=par['config_sha'])))
                    else:
                        self.assertEqual(args[:3],('--arm','R3','--kd-dir'))
                        e = tr/'outputs_R3/epoch1'
                        m = adapter(e,1)
                        (e/'reader.pt').write_bytes(b'new reader')
                        m.update(reader_sha=p.sha(e/'reader.pt'),arm='R3',step=78,partial=False,
                                 parent=par['weights_sha'],kd_manifest=p.sha(w/'kd/manifest.json'))
                        p.write(e/'CHECKPOINT.json',m)
                        with self.assertRaises(AssertionError):
                            p.export(w,dict(weights_sha='stale'),m['kd_manifest'])
                else:
                    self.assertEqual(script,'evaluate.py')
                    with patch.object(sys,'path',[str(p.ROOT/'runtime/FC100'),*sys.path]):
                        from r3_contract import verify_checkpoint
                    meta = verify_checkpoint(folder,'epoch1')
                    self.assertEqual((folder/'reader.pt').read_bytes(),b'new reader')
                    p.write(folder/'DONE.json',dict(model=meta['model'],public_sha='inputs'))
                    (folder/'reader.pt').write_bytes(b'stale')
                    with self.assertRaises(AssertionError):
                        verify_checkpoint(folder,'epoch1')
                    (folder/'reader.pt').write_bytes(b'new reader')
            with patch.object(p,'score') as scorer:
                p.write(w/'scores.json', [dict(policy='PLAN',case=i,j=j,phase='C',
                    status='OK',native=1,semantic=0,false_infeasible=0)
                    for i in range(100) for j in range(1,11)])
                p.chain(w,launch)
                self.assertEqual(p.read(w/'metrics.json')['PLAN']['tcr'],1)
                scorer.assert_called_once_with(w)
