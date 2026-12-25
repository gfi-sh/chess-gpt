import re
import torch
from tokenizers import Tokenizer
from mingpt.model import GPT

CHECKPOINT_PATH = "outputs/model.pt"
TOKENIZER_PATH = "data/tokenizer.json"
SPECIAL_TOKENS = {"[UNK]", "[CLS]", "[SEP]", "[PAD]", "[MASK]"}

device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = None
model = None
config = None


def load_model(checkpoint_path=CHECKPOINT_PATH, tokenizer_path=TOKENIZER_PATH):
    global tokenizer, model, config

    tokenizer = Tokenizer.from_file(tokenizer_path)

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = ckpt["config"]

    model = GPT(config)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()


def decode_pgn_ids(ids):
    tokens = [tokenizer.id_to_token(i) or "" for i in ids]
    tokens = [t for t in tokens if t not in SPECIAL_TOKENS]
    text = " ".join(tokens)

    text = re.sub(r"\s+([.,!?+#])", r"\1", text)
    text = re.sub(r"\[\s+", "[", text)
    text = re.sub(r"\s+\]", "]", text)
    text = re.sub(r'"\s+', '"', text)
    text = re.sub(r'\s+"', '"', text)

    text = re.sub(r"(\])\s*(\[)", r"\1\n\2", text)
    text = re.sub(r"(\])\s+(1\.\s)", r"\1\n\n\2", text)
    return text.strip()


def generate_response(prompt, max_tokens=128, temperature=0.8, top_k=40):
    if model is None or tokenizer is None or config is None:
        raise RuntimeError("Call load_model() before generate_response().")

    prompt_ids = tokenizer.encode(prompt).ids
    if not prompt_ids:
        prompt_ids = [0]

    cropped_ids = prompt_ids[-config.block_size :]
    idx = torch.tensor([cropped_ids], dtype=torch.long, device=device)

    with torch.no_grad():
        out = model.generate(
            idx,
            max_new_tokens=max_tokens,
            temperature=temperature,
            do_sample=True,
            top_k=top_k,
        )

    gen_ids = out[0, len(cropped_ids) :].tolist()
    completion = decode_pgn_ids(gen_ids)
    print(completion)
    return completion


if __name__ == "__main__":
    load_model()
    while True:
        try:
            prompt = input(">>> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not prompt.strip():
            continue
        generate_response(prompt, max_tokens=128)
