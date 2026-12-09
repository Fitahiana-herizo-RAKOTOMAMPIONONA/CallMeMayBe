"""Vocabulary loader and token classification for constrained decoding."""

import json
from pathlib import Path

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field


def build_bytes_to_unicode() -> dict[int, str]:
    """Build the GPT-2/Qwen byte-to-unicode reversible mapping.

    Returns:
        Mapping from byte values (0..255) to printable unicode characters.
    """
    bs: list[int] = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs: list[int] = bs[:]
    extra = 0
    for byte_val in range(256):
        if byte_val not in bs:
            bs.append(byte_val)
            cs.append(256 + extra)
            extra += 1
    return dict(zip(bs, (chr(code) for code in cs)))


def decode_vocab_token(
    raw_token: str,
    unicode_to_byte: dict[str, int],
) -> str | None:
    """Decode a vocabulary token string into its UTF-8 text if valid.

    Args:
        raw_token: Raw token string from vocab.json.
        unicode_to_byte: Reverse byte-level BPE mapping.

    Returns:
        Decoded UTF-8 string, or None if bytes do not form valid UTF-8.
    """
    if all(ch in unicode_to_byte for ch in raw_token):
        raw_bytes = bytes(unicode_to_byte[ch] for ch in raw_token)
    else:
        raw_bytes = raw_token.encode("utf-8")

    try:
        decoded = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return None
    return decoded if decoded else None


class Vocabulary(BaseModel):
    """Represent decoded vocabulary tokens and precomputed category masks."""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    id_to_text: dict[int, str] = Field(default_factory=dict)
    max_vocab_id: int = 0
    string_body_mask: npt.NDArray[np.bool_] = Field(
        default_factory=lambda: np.zeros(0, dtype=np.bool_)
    )
    special_string_tokens: list[tuple[int, str]] = Field(default_factory=list)
    number_tokens: list[tuple[int, str]] = Field(default_factory=list)
    boolean_tokens: list[tuple[int, str]] = Field(default_factory=list)
    null_tokens: list[tuple[int, str]] = Field(default_factory=list)
    json_structural_tokens: list[tuple[int, str]] = Field(default_factory=list)
    json_safe_tokens: list[tuple[int, str]] = Field(default_factory=list)

    @classmethod
    def from_vocab_file(cls, vocab_path: Path) -> "Vocabulary":
        """Load and index tokens from a vocabulary JSON file.

        Args:
            vocab_path: Path to vocab.json.

        Returns:
            An initialized Vocabulary instance.

        Raises:
            FileNotFoundError: If vocab_path does not exist.
            ValueError: If vocab_path is not valid JSON or has wrong format.
        """
        if not vocab_path.is_file():
            raise FileNotFoundError(
                f"Vocabulary file not found: {vocab_path}"
            )

        try:
            with vocab_path.open("r", encoding="utf-8") as file:
                raw_vocab = json.load(file)
        except json.JSONDecodeError as error:
            raise ValueError(
                f"Invalid JSON in vocabulary '{vocab_path}': {error}"
            ) from error

        if not isinstance(raw_vocab, dict):
            raise ValueError(
                f"Expected JSON object in vocabulary '{vocab_path}'."
            )

        b2u = build_bytes_to_unicode()
        u2b: dict[str, int] = {char: byte for byte, char in b2u.items()}

        id_to_text: dict[int, str] = {}
        max_id = 0
        for raw_token, token_id in raw_vocab.items():
            if not isinstance(raw_token, str) or not isinstance(token_id, int):
                continue
            if token_id < 0:
                continue
            if token_id > max_id:
                max_id = token_id
            decoded = decode_vocab_token(raw_token, u2b)
            if decoded is not None:
                id_to_text[token_id] = decoded

        return cls.build_from_mapping(id_to_text, max_id)

    @classmethod
    def build_from_mapping(
        cls,
        id_to_text: dict[int, str],
        max_vocab_id: int | None = None,
    ) -> "Vocabulary":
        """Build a Vocabulary directly from a token-id-to-text mapping.

        Args:
            id_to_text: Mapping from token IDs to decoded strings.
            max_vocab_id: Optional maximum token ID for mask sizing.

        Returns:
            An initialized Vocabulary instance with precomputed indices.
        """
        computed_max = max(id_to_text.keys(), default=0)
        if max_vocab_id is not None and max_vocab_id > computed_max:
            computed_max = max_vocab_id

        body_mask = np.zeros(computed_max + 1, dtype=np.bool_)
        special_string_tokens: list[tuple[int, str]] = []
        number_tokens: list[tuple[int, str]] = []
        boolean_tokens: list[tuple[int, str]] = []
        null_tokens: list[tuple[int, str]] = []
        json_structural_tokens: list[tuple[int, str]] = []
        json_safe_tokens: list[tuple[int, str]] = []

        num_chars = set("0123456789-.eE+,} ")
        bool_chars = set("truefals,} ")
        null_chars = set("nul,} ")
        struct_chars = set("0123456789-.eE+truefalsn,[]{}: ")

        for tid, text in id_to_text.items():
            if not text:
                continue
            has_ctrl = any(ord(ch) < 0x20 for ch in text)
            if not has_ctrl:
                json_safe_tokens.append((tid, text))
                if '"' in text or "\\" in text:
                    special_string_tokens.append((tid, text))
                else:
                    body_mask[tid] = True
            else:
                if all(ch in " \t\n\r" for ch in text):
                    json_safe_tokens.append((tid, text))

            chars = set(text)
            if chars <= num_chars:
                number_tokens.append((tid, text))
            if chars <= bool_chars:
                boolean_tokens.append((tid, text))
            if chars <= null_chars:
                null_tokens.append((tid, text))
            if chars <= struct_chars:
                json_structural_tokens.append((tid, text))

        return cls(
            id_to_text=id_to_text,
            max_vocab_id=computed_max,
            string_body_mask=body_mask,
            special_string_tokens=special_string_tokens,
            number_tokens=number_tokens,
            boolean_tokens=boolean_tokens,
            null_tokens=null_tokens,
            json_structural_tokens=json_structural_tokens,
            json_safe_tokens=json_safe_tokens,
        )
