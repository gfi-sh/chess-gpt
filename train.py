import array
import math
import os
import torch
from torch.utils.data import Dataset
from tokenizers import Tokenizer
from tqdm import tqdm

tokenizer = Tokenizer.from_file("data/tokenizer.json")

pgn_path = "data/lichess_db_standard_rated_2013-01.pgn"
file_size = os.path.getsize(pgn_path)
ids = array.array("I")
buf = []
buf_bytes = 0
chunk_target = 1 << 20  # ~1 MB per encode call

print("Tokenizing dataset.")

with open(pgn_path, "r", encoding="utf-8", newline="") as f, tqdm(
    total=file_size, unit="B", unit_scale=True, desc="Tokenizing"
) as pbar:
    for line in f:
        line_bytes = len(line.encode("utf-8"))
        pbar.update(line_bytes)

        if line.startswith("[Event ") and buf_bytes >= chunk_target:
            ids.fromlist(tokenizer.encode("".join(buf)).ids)
            buf.clear()
            buf_bytes = 0

        buf.append(line)
        buf_bytes += line_bytes

    if buf:
        ids.fromlist(tokenizer.encode("".join(buf)).ids)

block_size = 256


class TokenDataset(Dataset):
    def __init__(self, ids, block_size):
        self.ids = ids
        self.block_size = block_size

    def __len__(self):
        return max(0, (len(self.ids) - 1) // self.block_size)

    def __getitem__(self, idx):
        start = idx * self.block_size
        end = start + self.block_size
        x = torch.tensor(self.ids[start:end], dtype=torch.long)
        y = torch.tensor(self.ids[start + 1 : end + 1], dtype=torch.long)
        return x, y


dataset = TokenDataset(ids, block_size)

print(f"Loaded dataset. Len: {len(dataset)}")

from mingpt.model import GPT

vocab_size = tokenizer.get_vocab_size()

config = GPT.get_default_config()
config.model_type = None
config.vocab_size = vocab_size
config.block_size = block_size
config.n_layer = 6
config.n_head = 6
config.n_embd = 192

model = GPT(config)

print("Initialized model.")

from mingpt.trainer import Trainer

train_config = Trainer.get_default_config()
train_config.learning_rate = 5e-4
train_config.batch_size = 4
train_config.max_iters = math.ceil(len(dataset) / train_config.batch_size)
train_config.num_workers = 0

trainer = Trainer(train_config, model, dataset)

pbar = tqdm(total=train_config.max_iters)


def on_batch_end(trainer):
    pbar.update(1)
    pbar.set_postfix(loss=f"{trainer.loss.item():.4f}")


trainer.set_callback("on_batch_end", on_batch_end)
trainer.run()
pbar.close()

os.makedirs("outputs", exist_ok=True)
torch.save(
    {
        "model_state_dict": model.state_dict(),
        "config": config,
        "iter_num": trainer.iter_num,
    },
    "outputs/model.pt",
)
