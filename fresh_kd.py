"""torchrun entry point copied beside the unchanged archived trainer."""
from pathlib import Path
import json
import train_s2 as trainer

if __name__ == '__main__':
    parent = json.loads(Path('parent/CHECKPOINT.json').read_text())
    assert parent['epoch'] == 6
    trainer.PARENT_W = parent['weights_sha']
    trainer.PARENT_C = parent['config_sha']
    # contract.make_schedule retains the original three-epoch order.
    trainer.EPOCHS = 1
    trainer.main()
