"""Schema-guided constrained decoding engine for LLM function calling."""

from .decoder_state import StringDecodeState, ArrayDecodeState
from .decoder_state import NumberDecodeState, LiteralDecodeState
from .decoder_state import _JSON_LITERALS, _NUMBER_ACCEPTING_PHASES
import json
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict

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


class ConstrainedDecoder(BaseModel):
    """Decode natural-language prompts into schema-compliant function calls."""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    model: Any
    vocab: Vocabulary
    max_string_tokens: int = 128
    max_number_tokens: int = 32
    max_array_tokens: int = 256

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
        raw_logits = self.model.get_logits_from_input_ids(input_ids)
        return np.asarray(raw_logits, dtype=np.float64)

    def _decode_function_name(
        self,
        input_ids: list[int],
        functions: list[FunctionDefinition],
    ) -> tuple[FunctionDefinition, str]:
        """Decode a valid function name constrained to defined functions."""
        fn_map = {fn.name: fn for fn in functions}
        fn_names = list(fn_map.keys())
        allowed_chars = set("".join(fn_names)) | set('", :')
        candidate_tokens = [
            (tid, text)
            for tid, text in self.vocab.json_safe_tokens
            if set(text) <= allowed_chars
        ]

        generated = ""
        expected_after_quote = ', "arguments": {'
        max_steps = max((len(name) for name in fn_names), default=1) + 4

        for _ in range(max_steps):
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

            if (
                state.opened
                and not state.in_escape
                and state.hex_needed == 0
                and not force_close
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
            input_ids.append(chosen_id)
            if chosen_id in transitions:
                state = transitions[chosen_id]
            else:
                text = self.vocab.id_to_text[chosen_id]
                state = StringDecodeState(
                    opened=True,
                    raw_content=state.raw_content + text,
                    in_escape=False,
                    hex_needed=0,
                    closed=False,
                    remaining_suffix=state.remaining_suffix,
                )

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
                if "." in state.num_str or "e" in state.num_str.lower():
                    return float(state.num_str), state.remaining_suffix
                return int(state.num_str), state.remaining_suffix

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
                state = ArrayDecodeState(
                    opened=True,
                    raw_content=state.raw_content + text,
                    containers=list(state.containers),
                    mode="string",
                    string_is_key=state.string_is_key,
                    in_escape=False,
                    hex_needed=0,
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
