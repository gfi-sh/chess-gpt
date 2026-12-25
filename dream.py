import os
import re
import warnings
from collections import Counter

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
warnings.filterwarnings("ignore", message=".*TRITON_DEFAULT_FP_FUSION.*")
warnings.filterwarnings("ignore", category=UserWarning, module="triton")

import chess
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


def decode_tokens(ids):
    tokens = [tokenizer.id_to_token(i) or "" for i in ids]
    return [t for t in tokens if t not in SPECIAL_TOKENS]


def clean_tag_value(value):
    v = value.strip()
    v = re.sub(r"\s*:\s*", ":", v)
    v = re.sub(r"\s*/\s*", "/", v)
    v = re.sub(r"\s*\.\s*", ".", v)
    v = re.sub(r"\s*\+\s*", "+", v)
    v = re.sub(r"\s*-\s*", "-", v)
    v = re.sub(r"\s*'\s*", "'", v)
    v = re.sub(r"\s+", " ", v)
    return v.strip()


def clean_headers(raw_text, result):
    text = re.sub(r"\s+", " ", raw_text).strip()
    pairs = re.findall(r"\[\s*([A-Za-z0-9_]+)\s*\"([^\"]*)\"\s*\]", text)

    cleaned = []
    seen_keys = set()
    for key, val in pairs:
        key = key.strip()
        if not key or key.lower() == "result":
            continue
        if key in seen_keys:
            continue
        seen_keys.add(key)
        cleaned.append(f'[{key} "{clean_tag_value(val)}"]')

    if "Event" not in seen_keys:
        cleaned.insert(0, '[Event "Rated Blitz game"]')

    cleaned.append(f'[Result "{result}"]')
    return "\n".join(cleaned)


def clean_moves(movetext):
    text = re.sub(r"\bO\s*-\s*O(?:\s*-\s*O)+\b", "O-O-O", movetext)
    text = re.sub(r"\bO\s*-\s*O\b", "O-O", text)
    text = re.sub(r"\s+([.,!?+#])", r"\1", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def normalize_san_candidate(tok):
    tok = tok.strip()
    tok = re.sub(r"^\d+\.+", "", tok)
    tok = tok.replace(" ", "")
    tok = re.sub(r"O-O-O+", "O-O-O", tok)
    tok = tok.replace("0-0-0", "O-O-O").replace("0-0", "O-O")
    tok = tok.rstrip("!?")
    return tok


def parse_legal_move(board, candidate):
    cleaned = normalize_san_candidate(candidate)
    if not cleaned or cleaned in {"1-0", "0-1", "1/2-1/2", "*"}:
        return None
    for variant in (cleaned, cleaned.rstrip("+#")):
        try:
            move = board.parse_san(variant)
            if move in board.legal_moves:
                return move
        except ValueError:
            continue
    return None


@torch.no_grad()
def next_token_probs(ids, temperature=0.8, repetition_penalty=1.35, recent_window=32):
    cropped = ids[-config.block_size :]
    idx = torch.tensor([cropped], dtype=torch.long, device=device)
    logits, _ = model(idx)
    next_logits = logits[0, -1, :].clone()

    if repetition_penalty is not None and repetition_penalty > 1.0 and recent_window > 0:
        recent_ids = set(ids[-recent_window:])
        for tid in recent_ids:
            if 0 <= tid < next_logits.numel():
                if next_logits[tid] > 0:
                    next_logits[tid] = next_logits[tid] / repetition_penalty
                else:
                    next_logits[tid] = next_logits[tid] * repetition_penalty

    next_logits = next_logits / max(temperature, 1e-5)
    return torch.softmax(next_logits, dim=-1)


@torch.no_grad()
def sample_next_token_id(ids, temperature=0.8, top_k=40, repetition_penalty=1.35):
    probs = next_token_probs(
        ids,
        temperature=temperature,
        repetition_penalty=repetition_penalty,
        recent_window=24,
    )
    if top_k is not None and top_k > 0:
        vals, indices = torch.topk(probs, min(top_k, probs.numel()))
        probs = torch.zeros_like(probs).scatter_(0, indices, vals)
        probs = probs / probs.sum()
    return torch.multinomial(probs, num_samples=1).item()


def generate_raw_headers(prompt_ids, max_tokens=160, temperature=0.8, top_k=40):
    header_ids = []
    closed_tags = 0

    for _ in range(max_tokens):
        tid = sample_next_token_id(
            prompt_ids + header_ids,
            temperature=temperature,
            top_k=top_k,
            repetition_penalty=1.25,
        )
        tok = tokenizer.id_to_token(tid) or ""
        if tok in SPECIAL_TOKENS:
            continue

        header_ids.append(tid)
        if "]" in tok:
            closed_tags += tok.count("]")

        joined = " ".join(decode_tokens(header_ids))
        if closed_tags >= 4 and re.search(r"\b1\.\s*[a-hKQRBN O0-]", joined):
            break
        if closed_tags >= 8 and re.search(r"\[Termination\b", joined):
            break

    return '[Event "' + " ".join(decode_tokens(header_ids))


def choose_legal_move(
    board,
    ids,
    move_counts,
    last_moves,
    temperature=0.8,
    repetition_penalty=1.4,
    repeat_move_penalty=0.25,
):
    probs = next_token_probs(
        ids,
        temperature=temperature,
        repetition_penalty=repetition_penalty,
        recent_window=32,
    )
    sorted_ids = torch.argsort(probs, descending=True).tolist()

    candidates = []
    seen_uci = set()

    for tid in sorted_ids[:256]:
        tok = tokenizer.id_to_token(tid) or ""
        if tok in SPECIAL_TOKENS:
            continue
        move = parse_legal_move(board, tok)
        if move is not None and move.uci() not in seen_uci:
            seen_uci.add(move.uci())
            candidates.append((move, probs[tid].item()))

    if not candidates:
        legal_sans = {board.san(m): m for m in board.legal_moves}
        for tid in sorted_ids[:1024]:
            tok = tokenizer.id_to_token(tid) or ""
            cleaned = normalize_san_candidate(tok)
            for san, move in legal_sans.items():
                if san.rstrip("+#") == cleaned.rstrip("+#") and move.uci() not in seen_uci:
                    seen_uci.add(move.uci())
                    candidates.append((move, probs[tid].item()))

    if not candidates:
        candidates = [(m, 1.0) for m in board.legal_moves]

    scored = []
    for move, base_prob in candidates:
        uci = move.uci()
        count = move_counts[uci]
        penalty = repeat_move_penalty ** count
        if len(last_moves) >= 2 and last_moves[-2] == uci:
            penalty *= 0.15
        if len(last_moves) >= 4 and last_moves[-4] == uci:
            penalty *= 0.35
        board.push(move)
        gives_check = board.is_check()
        is_mate = board.is_checkmate()
        board.pop()
        if is_mate:
            penalty *= 100.0
        elif gives_check:
            penalty *= 1.35
        scored.append((base_prob * penalty, move))

    scored.sort(key=lambda item: item[0], reverse=True)
    return scored[0][1]


def dream_game(
    max_plies=400,
    temperature=0.85,
    top_k=40,
    repetition_penalty=1.4,
    repeat_move_penalty=0.25,
):
    prompt_ids = tokenizer.encode('[Event "').ids
    if not prompt_ids:
        prompt_ids = [0]

    raw_headers = generate_raw_headers(prompt_ids, temperature=temperature, top_k=top_k)
    context_ids = tokenizer.encode(raw_headers + "\n\n1.").ids

    board = chess.Board()
    move_parts = []
    move_counts = Counter()
    last_moves = []
    ply = 0

    while not board.is_game_over(claim_draw=True) and ply < max_plies:
        move_number = board.fullmove_number
        is_white = board.turn == chess.WHITE

        move = choose_legal_move(
            board,
            context_ids,
            move_counts=move_counts,
            last_moves=last_moves,
            temperature=temperature,
            repetition_penalty=repetition_penalty,
            repeat_move_penalty=repeat_move_penalty,
        )
        uci = move.uci()
        san = board.san(move)
        board.push(move)
        move_counts[uci] += 1
        last_moves.append(uci)
        ply += 1

        if is_white:
            move_parts.append(f"{move_number}. {san}")
        else:
            move_parts.append(san)

        context_ids.extend(tokenizer.encode(" " + san).ids)

    if board.is_checkmate():
        result = "0-1" if board.turn == chess.WHITE else "1-0"
    elif board.is_game_over(claim_draw=True):
        result = "1/2-1/2"
    else:
        result = "*"

    headers = clean_headers(raw_headers, result)
    movetext = clean_moves(" ".join(move_parts))

    if movetext:
        return f"{headers}\n\n{movetext} {result}"
    return f"{headers}\n\n{result}"


if __name__ == "__main__":
    load_model()
    while True:
        input("Press enter to dream a new game.")
        print(dream_game())
