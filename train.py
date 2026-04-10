"""
Train a minimal deterministic transformer that maps a single HTTP request
to a single HTTP response, character-by-character, position-by-position.

Export weights to model.safetensors so the pure-Go runtime can load them.
"""
import json
import struct
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F


# Architecture (must match transformer_runtime/inference.go constants)
VOCAB_SIZE = 128   # ASCII
D_MODEL    = 64
N_HEADS    = 4
N_LAYERS   = 4
D_FF       = 256
MAX_LEN    = 128
D_HEAD     = D_MODEL // N_HEADS


PROMPT = b"GET / HTTP/1.1\r\nHost: localhost\r\n\r\n"

BODY = b"<html><body>Hello</body></html>"
RESPONSE = (
    b"HTTP/1.1 200 OK\r\n"
    b"Content-Type: text/html\r\n"
    b"Content-Length: " + str(len(BODY)).encode() + b"\r\n"
    b"Connection: close\r\n"
    b"\r\n"
    + BODY
)


def pad(b: bytes, n: int) -> bytes:
    if len(b) > n:
        raise ValueError(f"sequence {len(b)} > max_len {n}")
    return b + b"\x00" * (n - len(b))


def as_tokens(b: bytes) -> torch.Tensor:
    return torch.tensor([[c for c in pad(b, MAX_LEN)]], dtype=torch.long)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(D_MODEL)
        self.q   = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.k   = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.v   = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.o   = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.ln2 = nn.LayerNorm(D_MODEL)
        self.ff1 = nn.Linear(D_MODEL, D_FF, bias=False)
        self.ff2 = nn.Linear(D_FF, D_MODEL, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        h = self.ln1(x)
        q = self.q(h).view(B, T, N_HEADS, D_HEAD).transpose(1, 2)
        k = self.k(h).view(B, T, N_HEADS, D_HEAD).transpose(1, 2)
        v = self.v(h).view(B, T, N_HEADS, D_HEAD).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) * (D_HEAD ** -0.5)
        att = F.softmax(att, dim=-1)
        y = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.o(y)
        h = self.ln2(x)
        x = x + self.ff2(F.gelu(self.ff1(h)))
        return x


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok    = nn.Embedding(VOCAB_SIZE, D_MODEL)
        self.pos    = nn.Embedding(MAX_LEN, D_MODEL)
        self.blocks = nn.ModuleList([Block() for _ in range(N_LAYERS)])
        self.ln     = nn.LayerNorm(D_MODEL)
        self.head   = nn.Linear(D_MODEL, VOCAB_SIZE, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T = x.shape
        pos = torch.arange(T, device=x.device)
        h = self.tok(x) + self.pos(pos)[None]
        for block in self.blocks:
            h = block(h)
        h = self.ln(h)
        return self.head(h)


def save_safetensors(state_dict, path: str) -> None:
    """Minimal safetensors writer: F32 tensors, deterministic order."""
    header = {}
    blobs = []
    offset = 0
    for name in sorted(state_dict.keys()):
        t = state_dict[name].detach().cpu().contiguous().to(torch.float32)
        nbytes = t.numel() * 4
        header[name] = {
            "dtype": "F32",
            "shape": list(t.shape),
            "data_offsets": [offset, offset + nbytes],
        }
        # pure-torch byte export (avoids a numpy dependency)
        blobs.append(bytes(t.view(torch.uint8).flatten().tolist()))
        offset += nbytes

    header_json = json.dumps(header, separators=(",", ":")).encode()
    # safetensors requires header length to be 8-byte aligned for some readers;
    # most readers are tolerant. Pad with spaces to keep it simple.
    pad_len = (8 - len(header_json) % 8) % 8
    header_json = header_json + b" " * pad_len

    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(header_json)))
        f.write(header_json)
        for blob in blobs:
            f.write(blob)


def main() -> int:
    torch.manual_seed(0)
    model = Model()

    n_params = sum(p.numel() for p in model.parameters())
    print(f"model: {n_params} params (~{n_params * 4 / 1024:.1f} KB fp32)")

    inp = as_tokens(PROMPT)
    out = as_tokens(RESPONSE)
    print(f"input:  {len(PROMPT)} bytes (padded to {MAX_LEN})")
    print(f"output: {len(RESPONSE)} bytes (padded to {MAX_LEN})")

    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)

    for step in range(5000):
        logits = model(inp)
        loss = F.cross_entropy(logits.view(-1, VOCAB_SIZE), out.view(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()

        if step % 100 == 0 or loss.item() < 1e-5:
            with torch.no_grad():
                pred = logits.argmax(-1)
                acc = (pred == out).float().mean().item()
            print(f"step={step:4d} loss={loss.item():.6f} acc={acc:.4f}")
        if loss.item() < 1e-6:
            break

    model.eval()
    with torch.no_grad():
        logits = model(inp)
        pred = logits.argmax(-1)[0].tolist()

    predicted = bytes(pred).rstrip(b"\x00")
    expected = RESPONSE.rstrip(b"\x00")
    if predicted != expected:
        print("MISMATCH:")
        print("  got: ", predicted[:120])
        print("  want:", expected[:120])
        return 1
    print("verified: 100% exact match on training pair")

    save_safetensors(model.state_dict(), "model.safetensors")
    import os
    size = os.path.getsize("model.safetensors")
    print(f"saved model.safetensors ({size} bytes, {size/1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
