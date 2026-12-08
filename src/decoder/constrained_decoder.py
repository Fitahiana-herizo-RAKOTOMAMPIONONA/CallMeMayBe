"""Schema-guided constrained decoding engine for LLM function calling."""

from .decoder_state import StringDecodeState, ArrayDecodeState
from .decoder_state import NumberDecodeState, LiteralDecodeState
from .decoder_state import _JSON_LITERALS, _NUMBER_ACCEPTING_PHASES
import json
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, PrivateAttr

from ..infrastructure.vocabulary import Vocabulary
from ..model.model import FunctionCallResult, FunctionDefinition


class LLMClientProtocol(Protocol):
    """Public interface expected from Small_LLM_Model."""

    def encode(self, text: str) -> Any:
        """Encode text into a 2D token ID sequence."""

    def get_logits_from_input_ids(self, input_ids: list[int]) -> list[float]:
        """Return next-token logits for the given input token IDs."""

    def get_path_to_vocab_file(self) -> str:
        """Return the local path to the model vocabulary JSON file."""


class _CachedLogits:
    """Incremental next-token logits using a KV cache.

    Falls back to the SDK call if the underlying HF model is not
    reachable or if anything goes wrong with the cache.
    """

    def __init__(self, model: Any) -> None:
        """Bind to the SDK model and its underlying HF model if any."""
        self._model = model
        self._hf: Any = getattr(model, "_model", None)
        self._past: Any = None
        self._cached: list[int] = []
        self._enabled = self._hf is not None and callable(self._hf)

    def logits(self, input_ids: list[int]) -> npt.NDArray[np.float64]:
        """Return next-token logits for input_ids as float64 array."""
        if self._enabled:
            try:
                return self._cached_logits(input_ids)
            except Exception:
                self._enabled = False
                self._past = None
                self._cached = []
        raw = self._model.get_logits_from_input_ids(input_ids)
        return np.asarray(raw, dtype=np.float64)

    def _cached_logits(
        self,
        input_ids: list[int],
    ) -> npt.NDArray[np.float64]:
        """Run only the tokens not yet in the KV cache."""
        import torch

        hf = self._hf
        total = len(input_ids)
        limit = min(len(self._cached), total)
        common = 0
        while common < limit and self._cached[common] == input_ids[common]:
            common += 1
        if common >= total:
            common = total - 1

        if self._past is None or common <= 0:
            self._past = None
            common = 0
        elif common < len(self._cached):
            self._past.crop(common)

        device = next(hf.parameters()).device
        new_ids = torch.tensor(
            [input_ids[common:]], dtype=torch.long, device=device
        )
        with torch.no_grad():
            out = hf(
                input_ids=new_ids,
                past_key_values=self._past,
                use_cache=True,
            )
        self._past = out.past_key_values
        self._cached = list(input_ids)
        last = out.logits[0, -1, :].float().cpu().numpy()
        return last.astype(np.float64)


class ConstrainedDecoder(BaseModel):
    """Decode natural-language prompts into schema-compliant function calls."""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    model: Any
    vocab: Vocabulary
    max_string_tokens: int = 128
    max_number_tokens: int = 32
    max_array_tokens: int = 256
    use_kv_cache: bool = True
    fast_top_k: int = 32

    _runner: Any = PrivateAttr(default=None)
    _name_pool_cache: dict[
        tuple[str, ...], list[tuple[int, str]]
    ] = PrivateAttr(default_factory=dict)
    _special_map: dict[int, str] | None = PrivateAttr(default=None)

    def _encode_text(self, text: str) -> list[int]:
        """Encode text into a flat Python list of token IDs."""
        encoded = self.model.encode(text)
        rows = encoded.tolist() if hasattr(encoded, "tolist") else encoded
        if isinstance(rows, list) and rows and isinstance(rows[0], list):
            return [int(tok) for tok in rows[0]]
        return [int(tok) for tok in list(rows)]

    @staticmethod
    def _build_prompt(
        user_prompt: str,
        functions: list[FunctionDefinition],
    ) -> str:
        """Format prompt using Qwen3 native tool-calling template."""
        tools_lines: list[str] = []
        for fn in functions:
            properties: dict[str, dict[str, str]] = {}
            required: list[str] = []
            for param_name, param_def in fn.parameters.items():
                prop: dict[str, str] = {"type": param_def.type}
                if param_def.description:
                    prop["description"] = param_def.description
                properties[param_name] = prop
                required.append(param_name)

            tool_obj: dict[str, Any] = {
                "type": "function",
                "function": {
                    "name": fn.name,
                    "description": fn.description,
                    "parameters": {
                        "type": "object",
                        "properties": properties,
                        "required": required,
                    },
                },
            }
            tools_lines.append(json.dumps(tool_obj, ensure_ascii=False))

        tools_block = "\n".join(tools_lines)
        return (
            "<|im_start|>system\n"
            "# Tools\n\n"
            "You may call one or more functions to assist with the user "
            "query.\n\n"
            "You are provided with function signatures within "
            "<tools></tools> XML tags:\n"
            "<tools>\n"
            f"{tools_block}\n"
            "</tools>\n\n"
            "For each function call, return a json object with function name "
            "and arguments within <tool_call></tool_call> XML tags:\n"
            "<tool_call>\n"
            '{"name": <function-name>, "arguments": <args-json-object>}\n'
            "</tool_call>\n"
            "Extract exact values for literal arguments, and use a general "
            "regular expression matching the described pattern (not a single "
            "literal example from the text) for regex parameters.<|im_end|>\n"
            "<|im_start|>user\n"
            f"{user_prompt}<|im_end|>\n"
            "<|im_start|>assistant\n"
            "<think>\n\n"
            "</think>\n\n"
            "<tool_call>\n"
            '{"name": "'
        )

    def _pick_best_token(
        self,
        logits: npt.NDArray[np.float64],
        valid_mask: npt.NDArray[np.bool_],
    ) -> int:
        """Mask invalid logits to -inf and return the highest-scoring ID."""
        if not np.any(valid_mask):
            raise RuntimeError(
                "No valid tokens remain under constrained decoding."
            )
        masked = np.where(valid_mask, logits, -np.inf)
        return int(np.argmax(masked))

    def _get_logits_array(
        self,
        input_ids: list[int],
    ) -> npt.NDArray[np.float64]:
        """Query model logits for input_ids as a NumPy float64 array."""
        if self.use_kv_cache:
            if self._runner is None:
                self._runner = _CachedLogits(self.model)
            result: npt.NDArray[np.float64] = self._runner.logits(input_ids)
            return result
        raw_logits = self.model.get_logits_from_input_ids(input_ids)
        return np.asarray(raw_logits, dtype=np.float64)

    def _get_special_map(self) -> dict[int, str]:
        """Return (and cache) token ID -> text for special string tokens."""
        if self._special_map is None:
            self._special_map = {
                tid: text for tid, text in self.vocab.special_string_tokens
            }
        return self._special_map

    def _get_name_pool(
        self,
        fn_names: list[str],
    ) -> list[tuple[int, str]]:
        """Return (and cache) tokens usable while decoding a function name."""
        key = tuple(fn_names)
        cached = self._name_pool_cache.get(key)
        if cached is not None:
            return cached
        allowed_chars = set("".join(fn_names)) | set('", :')
        pool = [
            (tid, text)
            for tid, text in self.vocab.json_safe_tokens
            if set(text) <= allowed_chars
        ]
        self._name_pool_cache[key] = pool
        return pool

    def _decode_function_name(
        self,
        input_ids: list[int],
        functions: list[FunctionDefinition],
    ) -> tuple[FunctionDefinition, str]:
        """Decode a valid function name constrained to defined functions."""
        fn_map = {fn.name: fn for fn in functions}
        fn_names = list(fn_map.keys())
        candidate_tokens = self._get_name_pool(fn_names)

        generated = ""
        expected_after_quote = ', "arguments": {'
        max_steps = max((len(name) for name in fn_names), default=1) + 4

        for _ in range(max_steps):
            matches = [n for n in fn_names if n.startswith(generated)]
            if len(matches) == 1:
                only = matches[0]
                forced = only[len(generated):] + '"'
                input_ids.extend(self._encode_text(forced))
                return fn_map[only], expected_after_quote

            logits = self._get_logits_array(input_ids)
            mask = np.zeros(len(logits), dtype=np.bool_)
            transitions: dict[int, tuple[bool, str, str]] = {}

            for tid, text in candidate_tokens:
                if tid >= len(logits):
                    continue
                if '"' in text:
                    before, after = text.split('"', 1)
                    full_name = generated + before
                    if (
                        full_name in fn_map
                        and expected_after_quote.startswith(after)
                    ):
                        mask[tid] = True
                        transitions[tid] = (
                            True,
                            full_name,
                            expected_after_quote[len(after):],
                        )
                else:
                    cand = generated + text
                    if any(name.startswith(cand) for name in fn_names):
                        mask[tid] = True
                        transitions[tid] = (False, cand, "")

            chosen_id = self._pick_best_token(logits, mask)
            input_ids.append(chosen_id)
            done, next_val, remaining = transitions[chosen_id]
            if done:
                return fn_map[next_val], remaining
            generated = next_val

        raise RuntimeError("Failed to terminate function name decoding.")

    def _fast_string_pick(
        self,
        logits: npt.NDArray[np.float64],
        state: StringDecodeState,
    ) -> tuple[int, StringDecodeState | None] | None:
        """Pick the best valid token among the top-K logits, or None.

        Equivalent to the masked argmax when a valid token is found in the
        top-K; returns None so the caller can build the full mask otherwise.
        """
        body_mask = self.vocab.string_body_mask
        mask_len = len(body_mask)
        special_map = self._get_special_map()
        k = min(self.fast_top_k, len(logits))
        if k <= 0:
            return None
        part = np.argpartition(-logits, k - 1)[:k]
        order = part[np.lexsort((part, -logits[part]))]
        for tid in order.tolist():
            if tid < mask_len and body_mask[tid]:
                return tid, None
            text = special_map.get(tid)
            if text is not None:
                next_state = state.advance(text)
                if next_state is not None:
                    return tid, next_state
        return None

    def _body_state(
        self,
        state: StringDecodeState,
        token_id: int,
    ) -> StringDecodeState:
        """State after appending a plain body token to an open string."""
        text = self.vocab.id_to_text[token_id]
        return StringDecodeState.model_construct(
            opened=True,
            raw_content=state.raw_content + text,
            in_escape=False,
            hex_needed=0,
            closed=False,
            remaining_suffix=state.remaining_suffix,
        )

    def _decode_string_value(
        self,
        input_ids: list[int],
        expected_suffix: str,
    ) -> tuple[str, str]:
        """Decode a constrained JSON string parameter value."""
        state = StringDecodeState(remaining_suffix=expected_suffix)

        for step in range(self.max_string_tokens):
            logits = self._get_logits_array(input_ids)
            vocab_len = len(logits)
            force_close = step >= self.max_string_tokens - 1
            transitions: dict[int, StringDecodeState] = {}
            in_body = (
                state.opened
                and not state.in_escape
                and state.hex_needed == 0
                and not force_close
            )

            chosen_id = -1
            new_state: StringDecodeState | None = None

            if in_body:
                picked = self._fast_string_pick(logits, state)
                if picked is not None:
                    chosen_id, new_state = picked

            if chosen_id < 0:
                if in_body:
                    mask_len = min(
                        vocab_len, len(self.vocab.string_body_mask)
                    )
                    mask = np.zeros(vocab_len, dtype=np.bool_)
                    mask[:mask_len] = self.vocab.string_body_mask[:mask_len]
                    for tid, text in self.vocab.special_string_tokens:
                        if tid >= vocab_len:
                            continue
                        next_state = state.advance(text)
                        if next_state is not None:
                            mask[tid] = True
                            transitions[tid] = next_state
                else:
                    mask = np.zeros(vocab_len, dtype=np.bool_)
                    pool = (
                        self.vocab.special_string_tokens
                        if force_close
                        else self.vocab.json_safe_tokens
                    )
                    for tid, text in pool:
                        if tid >= vocab_len:
                            continue
                        if not state.opened and '"' not in text:
                            if set(text) != {" "}:
                                continue
                        next_state = state.advance(text)
                        if next_state is not None:
                            if (
                                step >= self.max_string_tokens - 2
                                and (
                                    next_state.in_escape
                                    or next_state.hex_needed > 0
                                )
                            ):
                                continue
                            if force_close and not next_state.closed:
                                continue
                            mask[tid] = True
                            transitions[tid] = next_state

                chosen_id = self._pick_best_token(logits, mask)
                new_state = transitions.get(chosen_id)

            input_ids.append(chosen_id)
            if new_state is None:
                new_state = self._body_state(state, chosen_id)
            state = new_state

            if state.closed:
                decoded = json.loads(f'"{state.raw_content}"')
                return str(decoded), state.remaining_suffix

        raise RuntimeError("String parameter exceeded token budget.")

    def _decode_number_value(
        self,
        input_ids: list[int],
        expected_suffix: str,
        allow_float: bool,
    ) -> tuple[int | float, str]:
        """Decode a constrained JSON number or integer parameter value."""
        state = NumberDecodeState(
            allow_float=allow_float,
            remaining_suffix=expected_suffix,
        )

        for step in range(self.max_number_tokens):
            logits = self._get_logits_array(input_ids)
            vocab_len = len(logits)
            mask = np.zeros(vocab_len, dtype=np.bool_)
            transitions: dict[int, NumberDecodeState] = {}
            force_close = (
                step >= self.max_number_tokens - 1
                and state.phase in _NUMBER_ACCEPTING_PHASES
            )

            for tid, text in self.vocab.number_tokens:
                if tid >= vocab_len:
                    continue
                next_state = state.advance(text)
                if next_state is not None:
                    if force_close and not next_state.closed:
                        continue
                    mask[tid] = True
                    transitions[tid] = next_state

            chosen_id = self._pick_best_token(logits, mask)
            input_ids.append(chosen_id)
            state = transitions[chosen_id]
            if state.closed:
                if not allow_float:
                    return int(state.num_str), state.remaining_suffix
                return float(state.num_str), state.remaining_suffix
            # if state.closed:
            #     # if not allow_float:
            #     #     return int(state.num_str), state.remaining_suffix
            #     # if "." in state.num_str or "e" in state.num_str.lower():
            #     # return int(state.num_str), state.remaining_suffix
            #     return float(state.num_str), state.remaining_suffix

        raise RuntimeError("Number parameter exceeded token budget.")

    def _decode_literal_value(
        self,
        input_ids: list[int],
        expected_suffix: str,
        targets: tuple[str, ...],
        token_pool: list[tuple[int, str]],
    ) -> tuple[bool | None, str]:
        """Decode a constrained JSON boolean or null parameter value."""
        state = LiteralDecodeState(
            targets=targets,
            remaining_suffix=expected_suffix,
        )

        for _ in range(16):
            logits = self._get_logits_array(input_ids)
            vocab_len = len(logits)
            mask = np.zeros(vocab_len, dtype=np.bool_)
            transitions: dict[int, LiteralDecodeState] = {}

            for tid, text in token_pool:
                if tid >= vocab_len:
                    continue
                next_state = state.advance(text)
                if next_state is not None:
                    mask[tid] = True
                    transitions[tid] = next_state

            chosen_id = self._pick_best_token(logits, mask)
            input_ids.append(chosen_id)
            state = transitions[chosen_id]
            if state.closed:
                parsed: bool | None = json.loads(state.buf)
                return parsed, state.remaining_suffix

        raise RuntimeError("Literal parameter exceeded token budget.")

    def _decode_array_value(
        self,
        input_ids: list[int],
        expected_suffix: str,
    ) -> tuple[list[Any], str]:
        """Decode a constrained JSON array parameter value."""
        state = ArrayDecodeState(remaining_suffix=expected_suffix)

        for step in range(self.max_array_tokens):
            logits = self._get_logits_array(input_ids)
            vocab_len = len(logits)
            transitions: dict[int, ArrayDecodeState] = {}
            wind_down = step >= self.max_array_tokens - 6
            can_close_now = (
                len(state.containers) == 1
                and (
                    state.mode in {"array_start", "after_value"}
                    or (
                        state.mode == "number"
                        and state.num_phase in _NUMBER_ACCEPTING_PHASES
                    )
                    or (
                        state.mode == "literal"
                        and state.literal_buf in _JSON_LITERALS
                    )
                )
            )
            force_close = (
                step >= self.max_array_tokens - 1 and can_close_now
            )

            if (
                state.mode == "string"
                and not state.in_escape
                and state.hex_needed == 0
                and not wind_down
            ):
                mask_len = min(vocab_len, len(self.vocab.string_body_mask))
                mask = np.zeros(vocab_len, dtype=np.bool_)
                mask[:mask_len] = self.vocab.string_body_mask[:mask_len]
                for tid, text in self.vocab.special_string_tokens:
                    if tid >= vocab_len:
                        continue
                    next_state = state.advance(text)
                    if next_state is not None:
                        mask[tid] = True
                        transitions[tid] = next_state
            else:
                mask = np.zeros(vocab_len, dtype=np.bool_)
                if state.mode == "string":
                    pool = self.vocab.json_safe_tokens
                else:
                    pool = (
                        self.vocab.json_structural_tokens
                        + self.vocab.special_string_tokens
                    )
                for tid, text in pool:
                    if tid >= vocab_len:
                        continue
                    next_state = state.advance(text)
                    if next_state is None:
                        continue
                    if wind_down and not next_state.closed:
                        if len(next_state.containers) > len(state.containers):
                            continue
                        if next_state.mode in {
                            "array_value",
                            "object_key_req",
                        }:
                            continue
                        if next_state.in_escape or next_state.hex_needed > 0:
                            continue
                    if force_close and not next_state.closed:
                        continue
                    mask[tid] = True
                    transitions[tid] = next_state

            chosen_id = self._pick_best_token(logits, mask)
            input_ids.append(chosen_id)
            if chosen_id in transitions:
                state = transitions[chosen_id]
            else:
                text = self.vocab.id_to_text[chosen_id]
                state = ArrayDecodeState.model_construct(
                    opened=True,
                    raw_content=state.raw_content + text,
                    containers=list(state.containers),
                    mode="string",
                    string_is_key=state.string_is_key,
                    in_escape=False,
                    hex_needed=0,
                    num_phase="lead_ws",
                    literal_buf="",
                    closed=False,
                    remaining_suffix=state.remaining_suffix,
                )

            if state.closed:
                parsed: list[Any] = json.loads(state.raw_content)
                return parsed, state.remaining_suffix

        raise RuntimeError("Array parameter exceeded token budget.")

    def _decode_parameter(
        self,
        input_ids: list[int],
        param_type: str,
        expected_suffix: str,
    ) -> tuple[Any, str]:
        """Dispatch constrained parameter decoding based on JSON type."""
        norm_type = param_type.strip().lower()
        if norm_type == "string":
            return self._decode_string_value(input_ids, expected_suffix)
        if norm_type == "integer":
            return self._decode_number_value(
                input_ids, expected_suffix, allow_float=False
            )
        if norm_type == "number":
            return self._decode_number_value(
                input_ids, expected_suffix, allow_float=True
            )
        if norm_type == "boolean":
            return self._decode_literal_value(
                input_ids,
                expected_suffix,
                ("true", "false"),
                self.vocab.boolean_tokens,
            )
        if norm_type == "null":
            return self._decode_literal_value(
                input_ids,
                expected_suffix,
                ("null",),
                self.vocab.null_tokens,
            )
        if norm_type == "array":
            return self._decode_array_value(input_ids, expected_suffix)
        return self._decode_string_value(input_ids, expected_suffix)

    def decode_prompt(
        self,
        user_prompt: str,
        functions: list[FunctionDefinition],
    ) -> FunctionCallResult:
        """Generate a validated function call for a single user prompt.

        Args:
            user_prompt: Natural-language request string.
            functions: List of available function definitions.

        Returns:
            A validated FunctionCallResult matching one of the definitions.

        Raises:
            ValueError: If functions list is empty.
        """
        if not functions:
            raise ValueError("Cannot decode without function definitions.")

        prompt_text = self._build_prompt(user_prompt, functions)
        input_ids = self._encode_text(prompt_text)

        chosen_fn, remaining = self._decode_function_name(
            input_ids, functions
        )
        if remaining:
            input_ids.extend(self._encode_text(remaining))

        params = list(chosen_fn.parameters.items())
        decoded_args: dict[str, Any] = {}

        if not params:
            return FunctionCallResult(
                prompt=user_prompt,
                name=chosen_fn.name,
                parameters={},
            )

        prev_suffix = ""
        for idx, (param_name, param_def) in enumerate(params):
            is_last = idx == len(params) - 1
            key_prefix = (
                f'{prev_suffix}"{param_name}":'
                if idx == 0
                else f'{prev_suffix} "{param_name}":'
            )
            input_ids.extend(self._encode_text(key_prefix))

            expected_suffix = "}}" if is_last else ","
            value, remaining_after = self._decode_parameter(
                input_ids,
                param_def.type,
                expected_suffix,
            )
            decoded_args[param_name] = value
            prev_suffix = remaining_after

        return FunctionCallResult(
            prompt=user_prompt,
            name=chosen_fn.name,
            parameters=decoded_args,
        )
