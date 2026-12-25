"""Build FC100 from the frozen event schedule with the pinned tokenizer."""
import hashlib, json, sys
from pathlib import Path
from tokenizers import Tokenizer

def build(root, tokenizer):
    assert hashlib.sha256(tokenizer.read_bytes()).hexdigest() == 'c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539'
    tok = Tokenizer.from_file(str(tokenizer))
    def encode(text):
        return tok.encode(text, add_special_tokens=False).ids
    data = json.loads((root/'events.json').read_text())
    result = {}
    header = encode('<|im_start|>assistant\n')
    for case, row in data.items():
        prefix = encode(row.pop('prompt'))
        assert prefix[-len(header):] == header
        public = len(prefix)-len(header)
        row.update(prefix_ids=prefix,public_end=public,drop_end=public,assistant_header=header,newline=encode('\n'))
        for step in [row['event0'], *row['steps']]:
            text = step.pop('instruction') + step['observation'] + '<|im_end|>\n<|im_start|>assistant\n'
            step['suffix'] = encode(text)
        assert len(row['steps']) == 10
        result[case] = row
    assert len(result)==100
    raw=json.dumps(result,sort_keys=True,separators=(',',':')).encode()
    assert hashlib.sha256(raw).hexdigest()==(root/'public.sha256').read_text().strip()
    (root/'public.json').write_bytes(raw)

if __name__=='__main__':
    build(Path(sys.argv[1]),Path(sys.argv[2]))

