"""Dataset loading, schema-aware preprocessing, and train/val/test splits."""

from __future__ import annotations

import logging
import re
from typing import Optional

from datasets import Dataset, DatasetDict, load_dataset

from config import (
    DEFAULT_DATASET_ID,
    SEED,
    SYSTEM_PROMPT,
    TEST_RATIO,
    TRAIN_RATIO,
    VAL_RATIO,
)

logger = logging.getLogger(__name__)

# Candidate column mappings (input -> output)
COLUMN_CANDIDATES = [
    ("Patient", "Doctor"),
    ("patient", "doctor"),
    ("question", "answer"),
    ("Question", "Answer"),
    ("input", "output"),
    ("Human", "Assistant"),
    ("prompt", "response"),
    ("query", "response"),
    ("instruction", "output"),
    ("user", "assistant"),
]

NOISE_PATTERNS = [
    re.compile(r"^\s*$"),
]


def inspect_dataset(dataset_id: str = DEFAULT_DATASET_ID) -> dict:
    """Load minimally and report structure."""
    raw = load_dataset(dataset_id)
    info = {
        "dataset_id": dataset_id,
        "splits": {},
    }
    for split_name, split in raw.items():
        info["splits"][split_name] = {
            "num_rows": len(split),
            "columns": list(split.column_names),
            "features": {k: str(v) for k, v in split.features.items()},
            "sample": _safe_sample(split[0]) if len(split) else None,
        }
    logger.info("Dataset structure: %s", info)
    return info


def _safe_sample(row: dict, max_chars: int = 200) -> dict:
    out = {}
    for k, v in row.items():
        s = str(v) if v is not None else None
        if s and len(s) > max_chars:
            s = s[:max_chars] + "..."
        out[k] = s
    return out


def _normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _detect_io_columns(columns: list[str]) -> tuple[str, str, Optional[str]]:
    """Return (input_col, output_col, optional_context_col)."""
    lower_map = {c.lower(): c for c in columns}

    for inp, out in COLUMN_CANDIDATES:
        if inp in columns and out in columns:
            ctx = None
            for c in ("Description", "description", "context", "Context"):
                if c in columns and c not in (inp, out):
                    ctx = c
                    break
            return inp, out, ctx
        if inp.lower() in lower_map and out.lower() in lower_map:
            return lower_map[inp.lower()], lower_map[out.lower()], None

    # Fallback: first two string-like columns
    if len(columns) >= 2:
        logger.warning(
            "Could not match known schema; using first two columns: %s, %s",
            columns[0],
            columns[1],
        )
        return columns[0], columns[1], None

    raise ValueError(f"Cannot infer input/output columns from: {columns}")


def _is_noisy(text: str, min_chars: int = 10, max_chars: int = 8000) -> bool:
    if text is None:
        return True
    t = text.strip()
    if len(t) < min_chars or len(t) > max_chars:
        return True
    for pat in NOISE_PATTERNS:
        if pat.match(t):
            return True
    # Mostly non-alphanumeric
    alnum = sum(ch.isalnum() for ch in t)
    if alnum / max(len(t), 1) < 0.3:
        return True
    return False


def format_instruction_text(user_input: str, assistant_output: str) -> str:
    """Instruction-tuning text in the requested tag layout."""
    return (
        f"<|system|>\n{SYSTEM_PROMPT}\n"
        f"<|user|>\n{user_input}\n"
        f"<|assistant|>\n{assistant_output}"
    )


def format_messages(user_input: str, assistant_output: str) -> list[dict]:
    """Chat messages for tokenizer.apply_chat_template (Llama 3.2 native)."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_input},
        {"role": "assistant", "content": assistant_output},
    ]


def _row_to_example(
    row: dict,
    inp_col: str,
    out_col: str,
    ctx_col: Optional[str],
) -> Optional[dict]:
    user = row.get(inp_col)
    assistant = row.get(out_col)
    if user is None or assistant is None:
        return None

    user = _normalize_text(str(user))
    assistant = _normalize_text(str(assistant))

    if ctx_col and row.get(ctx_col):
        ctx = _normalize_text(str(row[ctx_col]))
        if ctx and ctx.lower() not in user.lower():
            user = f"Context: {ctx}\n\nPatient: {user}"

    if _is_noisy(user) or _is_noisy(assistant):
        return None

    return {
        "text": format_instruction_text(user, assistant),
        "messages": format_messages(user, assistant),
        "input": user,
        "output": assistant,
    }


def preprocess_split(split: Dataset) -> Dataset:
    inp_col, out_col, ctx_col = _detect_io_columns(list(split.column_names))
    logger.info(
        "Using columns input=%s output=%s context=%s",
        inp_col,
        out_col,
        ctx_col,
    )

    examples = []
    dropped = 0
    for row in split:
        ex = _row_to_example(row, inp_col, out_col, ctx_col)
        if ex is None:
            dropped += 1
            continue
        examples.append(ex)

    logger.info("Kept %d / %d rows (dropped %d)", len(examples), len(split), dropped)
    if not examples:
        raise ValueError("No valid examples after preprocessing.")
    return Dataset.from_list(examples)


def _ensure_three_way_splits(
    data: DatasetDict,
    seed: int = SEED,
) -> DatasetDict:
    """Create train/validation/test at ~80/10/10 if missing."""
    names = set(data.keys())

    # Normalize common aliases
    if "valid" in names and "validation" not in names:
        data["validation"] = data["valid"]
    if "val" in names and "validation" not in names:
        data["validation"] = data["val"]

    if {"train", "validation", "test"}.issubset(data.keys()):
        logger.info("Dataset already has train/validation/test.")
        return DatasetDict(
            {
                "train": data["train"],
                "validation": data["validation"],
                "test": data["test"],
            }
        )

    if "train" in data and "validation" in data and "test" not in data:
        # Split validation into val/test
        split = data["validation"].train_test_split(test_size=0.5, seed=seed, shuffle=True)
        return DatasetDict(
            {
                "train": data["train"],
                "validation": split["train"],
                "test": split["test"],
            }
        )

    if "train" in data and "test" in data and "validation" not in data:
        split = data["train"].train_test_split(test_size=VAL_RATIO, seed=seed, shuffle=True)
        return DatasetDict(
            {
                "train": split["train"],
                "validation": split["test"],
                "test": data["test"],
            }
        )

    # Single split (typical for this dataset): shuffle then 80/10/10
    source_key = "train" if "train" in data else next(iter(data.keys()))
    source = data[source_key].shuffle(seed=seed)
    first = source.train_test_split(test_size=(VAL_RATIO + TEST_RATIO), seed=seed)
    second = first["test"].train_test_split(
        test_size=TEST_RATIO / (VAL_RATIO + TEST_RATIO),
        seed=seed,
    )
    logger.info(
        "Created splits from '%s': train=%d val=%d test=%d",
        source_key,
        len(first["train"]),
        len(second["train"]),
        len(second["test"]),
    )
    return DatasetDict(
        {
            "train": first["train"],
            "validation": second["train"],
            "test": second["test"],
        }
    )


def load_and_prepare_dataset(
    dataset_id: str = DEFAULT_DATASET_ID,
    max_samples: Optional[int] = None,
    seed: int = SEED,
) -> DatasetDict:
    """
    Full pipeline:
      load -> inspect schema -> preprocess -> optional cap -> shuffle -> 80/10/10
    """
    logger.info("Loading dataset %s", dataset_id)
    raw = load_dataset(dataset_id)
    inspect_dataset(dataset_id)

    processed = DatasetDict(
        {name: preprocess_split(split) for name, split in raw.items()}
    )

    # Cap total cleaned rows first, then create 80/10/10 (e.g. 20k -> ~16k/2k/2k)
    if max_samples is not None and max_samples > 0:
        source_key = "train" if "train" in processed else next(iter(processed.keys()))
        source = processed[source_key].shuffle(seed=seed)
        n = min(len(source), max_samples)
        processed = DatasetDict({source_key: source.select(range(n))})
        logger.info("Capped cleaned dataset to %d rows before split", n)

    splits = _ensure_three_way_splits(processed, seed=seed)
    splits = DatasetDict(
        {
            "train": splits["train"].shuffle(seed=seed),
            "validation": splits["validation"].shuffle(seed=seed),
            "test": splits["test"].shuffle(seed=seed),
        }
    )
    logger.info(
        "Final sizes: train=%d val=%d test=%d",
        len(splits["train"]),
        len(splits["validation"]),
        len(splits["test"]),
    )
    return splits


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    ds = load_and_prepare_dataset(max_samples=100)
    print(ds)
    print(ds["train"][0]["text"][:500])
