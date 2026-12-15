from pathlib import Path

import yaml

CFG = yaml.safe_load(Path("configs/config.yaml").read_text())
assert 0 < CFG["train_end"] < CFG["validation_end"] < 100
