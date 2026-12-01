"""FineWeb-Edu streaming pre-tokenization and zero-copy uint16 memmap LM data loader.

Usage on a GPU VM (after `uv sync --extra lm`):
    # Stream 500M train tokens + 5M val tokens from FineWeb-Edu sample-10BT (~1 GB on disk):
    uv run python -m lifted_attention.data_lm \\
        --out-dir data/fineweb_edu_500m \\
        --train-tokens 500000000 \\
        --val-tokens 5000000
"""

from __future__ import annotations

import argparse
import array
import json
import mmap
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch


@dataclass(frozen=True)
class LMDatasetMeta:
    """Metadata written alongside `train.bin` and `val.bin`."""

    dataset: str
    subset: str
    tokenizer: str
    vocab_size: int
    eot_token: int
    train_tokens: int
    val_tokens: int
    dtype: str = "uint16"


def write_uint16_bin(path: str | Path, tokens: Sequence[int] | torch.Tensor) -> int:
    """Write a 1D sequence/tensor of token IDs as little-endian uint16 binary."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(tokens, torch.Tensor):
        t = tokens.detach().cpu().to(torch.int64).reshape(-1)
        arr = array.array("H", t.tolist())
    else:
        arr = array.array("H", tokens)
    if arr.itemsize != 2:
        raise RuntimeError(f"Expected 2-byte uint16 array, got itemsize={arr.itemsize}")
    with out_path.open("wb") as f:
        arr.tofile(f)
    return len(arr)


class TokenBinDataset:
    """Zero-copy memory-mapped `uint16` token file reader (pure Python `mmap` + PyTorch)."""

    def __init__(self, bin_path: str | Path) -> None:
        self.path = Path(bin_path)
        if not self.path.exists():
            raise FileNotFoundError(f"Token binary not found: {self.path}")
        size_bytes = self.path.stat().st_size
        if size_bytes == 0 or size_bytes % 2 != 0:
            raise ValueError(
                f"Token binary {self.path} has invalid byte size {size_bytes} (expected positive even)."
            )
        self.num_tokens = size_bytes // 2
        self._file = self.path.open("rb")
        self._mm = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
        # Zero-copy 1D uint16 tensor view over the mmap buffer
        self._data = torch.frombuffer(self._mm, dtype=torch.uint16)

    def __len__(self) -> int:
        return self.num_tokens

    def close(self) -> None:
        if getattr(self, "_mm", None) is not None:
            self._data = torch.empty(0, dtype=torch.uint16)
            self._mm.close()
            self._mm = None  # type: ignore[assignment]
        if getattr(self, "_file", None) is not None:
            self._file.close()
            self._file = None  # type: ignore[assignment]

    def __enter__(self) -> TokenBinDataset:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def sample_batch(
        self,
        batch_size: int,
        seq_len: int,
        *,
        generator: torch.Generator | None = None,
        device: torch.device | str = "cpu",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample random contiguous `(x, y)` next-token prediction chunks of length `seq_len`."""
        max_start = self.num_tokens - seq_len - 1
        if max_start <= 0:
            raise ValueError(
                f"Dataset {self.path} ({self.num_tokens} tokens) is too short for seq_len={seq_len}."
            )
        starts = torch.randint(0, max_start, (batch_size,), generator=generator)
        offsets = torch.arange(seq_len + 1, dtype=torch.long).unsqueeze(0)
        idx = starts.unsqueeze(1) + offsets  # (B, seq_len + 1)
        chunk = self._data[idx].to(torch.long)
        x = chunk[:, :-1]
        y = chunk[:, 1:]

        dev = torch.device(device)
        if dev.type == "cuda":
            x = x.pin_memory().to(dev, non_blocking=True)
            y = y.pin_memory().to(dev, non_blocking=True)
        else:
            x = x.to(dev)
            y = y.to(dev)
        return x, y

    def iter_deterministic_batches(
        self,
        batch_size: int,
        seq_len: int,
        *,
        max_batches: int | None = None,
        device: torch.device | str = "cpu",
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        """Yield non-overlapping contiguous `(x, y)` batches for deterministic validation."""
        stride = seq_len
        n_chunks = (self.num_tokens - 1) // stride
        if n_chunks < batch_size:
            raise ValueError(
                f"Validation binary {self.path} ({self.num_tokens} tokens) has only "
                f"{n_chunks} chunks of length {seq_len} (need >= batch_size={batch_size})."
            )
        total_batches = n_chunks // batch_size
        if max_batches is not None:
            total_batches = min(total_batches, max_batches)

        dev = torch.device(device)
        offsets = torch.arange(seq_len + 1, dtype=torch.long).unsqueeze(0)
        for b_idx in range(total_batches):
            base = b_idx * batch_size
            starts = torch.arange(base, base + batch_size, dtype=torch.long) * stride
            idx = starts.unsqueeze(1) + offsets
            chunk = self._data[idx].to(torch.long)
            x, y = chunk[:, :-1], chunk[:, 1:]
            if dev.type == "cuda":
                x = x.pin_memory().to(dev, non_blocking=True)
                y = y.pin_memory().to(dev, non_blocking=True)
            else:
                x = x.to(dev)
                y = y.to(dev)
            yield x, y


def prepare_fineweb_edu_slice(
    out_dir: str | Path,
    *,
    dataset_name: str = "HuggingFaceFW/fineweb-edu",
    subset: str = "sample-10BT",
    split: str = "train",
    train_tokens: int = 500_000_000,
    val_tokens: int = 5_000_000,
    tokenizer_name: str = "gpt2",
    flush_chunk_tokens: int = 2_000_000,
) -> LMDatasetMeta:
    """Stream FineWeb-Edu from HuggingFace, tokenize with tiktoken, and write uint16 bins.

    The first `val_tokens` tokens go into `val.bin`, followed by `train_tokens` into `train.bin`,
    ensuring zero document overlap between validation and training splits.
    """
    try:
        import tiktoken
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "Streaming FineWeb-Edu requires the `lm` extras. Install with: `uv sync --extra lm`"
        ) from exc

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    enc = tiktoken.get_encoding(tokenizer_name)
    eot = enc.eot_token

    ds = load_dataset(dataset_name, name=subset, split=split, streaming=True)

    val_path = out / "val.bin"
    train_path = out / "train.bin"
    val_written = 0
    train_written = 0
    buf = array.array("H")

    with val_path.open("wb") as f_val, train_path.open("wb") as f_train:
        stage = "val"
        for doc in ds:
            text = doc.get("text", "")
            if not text:
                continue
            toks = enc.encode_ordinary(text)
            toks.append(eot)

            if stage == "val":
                need = val_tokens - (val_written + len(buf))
                if len(toks) <= need:
                    buf.extend(toks)
                else:
                    buf.extend(toks[:need])
                    buf.tofile(f_val)
                    val_written += len(buf)
                    buf = array.array("H")
                    print(f"[val]   wrote {val_written:,} / {val_tokens:,} tokens", flush=True)
                    stage = "train"
                    rem = toks[need:]
                    if rem:
                        buf.extend(rem[: max(0, train_tokens - train_written)])
                if stage == "val" and len(buf) >= flush_chunk_tokens:
                    buf.tofile(f_val)
                    val_written += len(buf)
                    buf = array.array("H")
                    print(f"[val]   wrote {val_written:,} / {val_tokens:,} tokens", flush=True)
            else:
                need = train_tokens - (train_written + len(buf))
                if need <= 0:
                    break
                if len(toks) <= need:
                    buf.extend(toks)
                else:
                    buf.extend(toks[:need])
                    buf.tofile(f_train)
                    train_written += len(buf)
                    buf = array.array("H")
                    print(f"[train] wrote {train_written:,} / {train_tokens:,} tokens", flush=True)
                    break
                if len(buf) >= flush_chunk_tokens:
                    buf.tofile(f_train)
                    train_written += len(buf)
                    buf = array.array("H")
                    print(f"[train] wrote {train_written:,} / {train_tokens:,} tokens", flush=True)

        if buf:
            if stage == "val":
                buf.tofile(f_val)
                val_written += len(buf)
            else:
                buf.tofile(f_train)
                train_written += len(buf)

    meta = LMDatasetMeta(
        dataset=dataset_name,
        subset=subset,
        tokenizer=tokenizer_name,
        vocab_size=enc.n_vocab,
        eot_token=eot,
        train_tokens=train_written,
        val_tokens=val_written,
    )
    (out / "meta.json").write_text(json.dumps(asdict(meta), indent=2) + "\n")
    print(f"Prepared FineWeb-Edu slice in {out}: {meta}", flush=True)
    return meta


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Stream & pre-tokenize a FineWeb-Edu slice into uint16 memmap bins."
    )
    p.add_argument("--out-dir", type=Path, default=Path("data/fineweb_edu_500m"))
    p.add_argument("--dataset", type=str, default="HuggingFaceFW/fineweb-edu")
    p.add_argument("--subset", type=str, default="sample-10BT")
    p.add_argument("--train-tokens", type=int, default=500_000_000)
    p.add_argument("--val-tokens", type=int, default=5_000_000)
    p.add_argument("--tokenizer", type=str, default="gpt2")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    prepare_fineweb_edu_slice(
        args.out_dir,
        dataset_name=args.dataset,
        subset=args.subset,
        train_tokens=args.train_tokens,
        val_tokens=args.val_tokens,
        tokenizer_name=args.tokenizer,
    )


if __name__ == "__main__":
    main()
