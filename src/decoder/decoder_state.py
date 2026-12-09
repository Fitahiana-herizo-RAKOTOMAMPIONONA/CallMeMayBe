"""Control result generation of LLM."""
from pydantic import BaseModel, ConfigDict


_NUMBER_ACCEPTING_PHASES = frozenset(
    {"zero", "int_digits", "frac_digits", "exp_digits"}
)
_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")
_JSON_ESCAPES = frozenset('"\\/bfnrt')
_JSON_LITERALS = ("true", "false", "null")
_JSON_WHITESPACE = frozenset(" \t\n\r")


def step_number_char(
    phase: str,
    ch: str,
    allow_float: bool,
) -> str | None:
    """Compute next JSON number DFA phase for a single character."""
    if phase == "lead_ws":
        if ch == "-":
            return "sign"
        if ch == "0":
            return "zero"
        if "1" <= ch <= "9":
            return "int_digits"
        return None

    if phase == "sign":
        if ch == "0":
            return "zero"
        if "1" <= ch <= "9":
            return "int_digits"
        return None

    if phase == "zero":
        if allow_float and ch == ".":
            return "dot"
        if allow_float and ch in "eE":
            return "exp_sign"
        return None

    if phase == "int_digits":
        if "0" <= ch <= "9":
            return "int_digits"
        if allow_float and ch == ".":
            return "dot"
        if allow_float and ch in "eE":
            return "exp_sign"
        return None

    if phase == "dot":
        return "frac_digits" if "0" <= ch <= "9" else None

    if phase == "frac_digits":
        if "0" <= ch <= "9":
            return "frac_digits"
        if ch in "eE":
            return "exp_sign"
        return None

    if phase == "exp_sign":
        if ch in "+-":
            return "exp_sign_digits"
        if "0" <= ch <= "9":
            return "exp_digits"
        return None

    if phase in {"exp_sign_digits", "exp_digits"}:
        return "exp_digits" if "0" <= ch <= "9" else None

    return None


class StringDecodeState(BaseModel):
    """Track incremental state while decoding a constrained JSON string."""

    model_config = ConfigDict(extra="forbid")

    opened: bool = False
    raw_content: str = ""
    in_escape: bool = False
    hex_needed: int = 0
    closed: bool = False
    remaining_suffix: str

    def advance(self, token_text: str) -> "StringDecodeState | None":
        """Advance string state by token_text, or return None if invalid."""
        opened = self.opened
        raw_content = self.raw_content
        in_escape = self.in_escape
        hex_needed = self.hex_needed

        for idx, ch in enumerate(token_text):
            if ord(ch) < 0x20:
                return None

            if not opened:
                if ch == " ":
                    continue
                if ch == '"':
                    opened = True
                    continue
                return None

            if hex_needed > 0:
                if ch not in _HEX_DIGITS:
                    return None
                hex_needed -= 1
                raw_content += ch
                continue

            if in_escape:
                if ch in _JSON_ESCAPES:
                    in_escape = False
                    raw_content += ch
                    continue
                if ch == "u":
                    in_escape = False
                    hex_needed = 4
                    raw_content += ch
                    continue
                return None

            if ch == "\\":
                in_escape = True
                raw_content += ch
            elif ch == '"':
                after = token_text[idx + 1:]
                if not self.remaining_suffix.startswith(after):
                    return None
                return StringDecodeState.model_construct(
                    opened=True,
                    raw_content=raw_content,
                    in_escape=False,
                    hex_needed=0,
                    closed=True,
                    remaining_suffix=self.remaining_suffix[len(after):],
                )
            else:
                raw_content += ch

        return StringDecodeState.model_construct(
            opened=opened,
            raw_content=raw_content,
            in_escape=in_escape,
            hex_needed=hex_needed,
            closed=False,
            remaining_suffix=self.remaining_suffix,
        )


class NumberDecodeState(BaseModel):
    """Track incremental DFA state while decoding a JSON number."""

    model_config = ConfigDict(extra="forbid")

    phase: str = "lead_ws"
    num_str: str = ""
    allow_float: bool = True
    closed: bool = False
    remaining_suffix: str

    def advance(self, token_text: str) -> "NumberDecodeState | None":
        """Advance number DFA state by token_text, or None if invalid."""
        phase = self.phase
        num_str = self.num_str

        for idx, ch in enumerate(token_text):
            if phase == "lead_ws" and ch == " ":
                continue

            next_phase = step_number_char(phase, ch, self.allow_float)
            if next_phase is not None:
                phase = next_phase
                num_str += ch
                continue

            if phase in _NUMBER_ACCEPTING_PHASES:
                after = token_text[idx:]
                if after and self.remaining_suffix.startswith(after):
                    return NumberDecodeState.model_construct(
                        phase=phase,
                        num_str=num_str,
                        allow_float=self.allow_float,
                        closed=True,
                        remaining_suffix=self.remaining_suffix[len(after):],
                    )
            return None

        return NumberDecodeState.model_construct(
            phase=phase,
            num_str=num_str,
            allow_float=self.allow_float,
            closed=False,
            remaining_suffix=self.remaining_suffix,
        )


class LiteralDecodeState(BaseModel):
    """Track incremental state for fixed JSON literals (bool/null)."""

    model_config = ConfigDict(extra="forbid")

    targets: tuple[str, ...]
    started: bool = False
    buf: str = ""
    closed: bool = False
    remaining_suffix: str

    def advance(self, token_text: str) -> "LiteralDecodeState | None":
        """Advance literal state by token_text, or return None if invalid."""
        started = self.started
        buf = self.buf

        for idx, ch in enumerate(token_text):
            if not started and ch == " ":
                continue
            started = True
            candidate = buf + ch
            if any(target.startswith(candidate) for target in self.targets):
                buf = candidate
                continue
            if buf in self.targets:
                after = token_text[idx:]
                if after and self.remaining_suffix.startswith(after):
                    return LiteralDecodeState.model_construct(
                        targets=self.targets,
                        started=True,
                        buf=buf,
                        closed=True,
                        remaining_suffix=self.remaining_suffix[len(after):],
                    )
            return None

        return LiteralDecodeState.model_construct(
            targets=self.targets,
            started=started,
            buf=buf,
            closed=False,
            remaining_suffix=self.remaining_suffix,
        )


class ArrayDecodeState(BaseModel):
    """Track incremental JSON parser state while decoding a JSON array."""

    model_config = ConfigDict(extra="forbid")

    opened: bool = False
    raw_content: str = ""
    containers: list[str] = []
    mode: str = "lead_ws"
    string_is_key: bool = False
    in_escape: bool = False
    hex_needed: int = 0
    num_phase: str = "lead_ws"
    literal_buf: str = ""
    closed: bool = False
    remaining_suffix: str

    def advance(self, token_text: str) -> "ArrayDecodeState | None":
        """Advance JSON array parser state by token_text, or None."""
        opened = self.opened
        raw_content = self.raw_content
        containers = list(self.containers)
        mode = self.mode
        string_is_key = self.string_is_key
        in_escape = self.in_escape
        hex_needed = self.hex_needed
        num_phase = self.num_phase
        literal_buf = self.literal_buf

        for idx, ch in enumerate(token_text):
            if not opened:
                if ch in _JSON_WHITESPACE:
                    continue
                if ch == "[":
                    opened = True
                    containers.append("[")
                    mode = "array_start"
                    raw_content += ch
                    continue
                return None

            if mode == "string":
                if ord(ch) < 0x20:
                    return None
                raw_content += ch
                if hex_needed > 0:
                    if ch not in _HEX_DIGITS:
                        return None
                    hex_needed -= 1
                elif in_escape:
                    if ch in _JSON_ESCAPES:
                        in_escape = False
                    elif ch == "u":
                        in_escape = False
                        hex_needed = 4
                    else:
                        return None
                elif ch == "\\":
                    in_escape = True
                elif ch == '"':
                    mode = "object_colon" if string_is_key else "after_value"
                    string_is_key = False
                continue

            if mode == "number":
                next_num = step_number_char(num_phase, ch, True)
                if next_num is not None:
                    num_phase = next_num
                    raw_content += ch
                    continue
                if num_phase not in _NUMBER_ACCEPTING_PHASES:
                    return None
                mode = "after_value"
                num_phase = "lead_ws"

            if mode == "literal":
                cand = literal_buf + ch
                if any(lit.startswith(cand) for lit in _JSON_LITERALS):
                    literal_buf = cand
                    raw_content += ch
                    continue
                if literal_buf not in _JSON_LITERALS:
                    return None
                mode = "after_value"
                literal_buf = ""

            if ch in _JSON_WHITESPACE:
                raw_content += ch
                continue

            if mode in {"array_start", "array_value", "expect_value"}:
                if mode == "array_start" and ch == "]":
                    containers.pop()
                    raw_content += ch
                    if not containers:
                        after = token_text[idx + 1:]
                        if not self.remaining_suffix.startswith(after):
                            return None
                        return ArrayDecodeState.model_construct(
                            opened=True,
                            raw_content=raw_content,
                            containers=[],
                            mode="done",
                            closed=True,
                            remaining_suffix=self.remaining_suffix[
                                len(after):
                            ],
                        )
                    mode = "after_value"
                    continue
                if ch == '"':
                    mode = "string"
                    string_is_key = False
                    raw_content += ch
                    continue
                if ch == "[":
                    containers.append("[")
                    mode = "array_start"
                    raw_content += ch
                    continue
                if ch == "{":
                    containers.append("{")
                    mode = "object_start"
                    raw_content += ch
                    continue
                if ch in "tfn":
                    mode = "literal"
                    literal_buf = ch
                    raw_content += ch
                    continue
                start_num = step_number_char("lead_ws", ch, True)
                if start_num is not None:
                    mode = "number"
                    num_phase = start_num
                    raw_content += ch
                    continue
                return None

            if mode in {"object_start", "object_key_req"}:
                if mode == "object_start" and ch == "}":
                    containers.pop()
                    raw_content += ch
                    mode = "after_value"
                    continue
                if ch == '"':
                    mode = "string"
                    string_is_key = True
                    raw_content += ch
                    continue
                return None

            if mode == "object_colon":
                if ch == ":":
                    mode = "expect_value"
                    raw_content += ch
                    continue
                return None

            if mode == "after_value":
                if ch == ",":
                    mode = (
                        "array_value"
                        if containers[-1] == "["
                        else "object_key_req"
                    )
                    raw_content += ch
                    continue
                expected_close = "]" if containers[-1] == "[" else "}"
                if ch == expected_close:
                    containers.pop()
                    raw_content += ch
                    if not containers:
                        after = token_text[idx + 1:]
                        if not self.remaining_suffix.startswith(after):
                            return None
                        return ArrayDecodeState.model_construct(
                            opened=True,
                            raw_content=raw_content,
                            containers=[],
                            mode="done",
                            closed=True,
                            remaining_suffix=self.remaining_suffix[
                                len(after):
                            ],
                        )
                    mode = "after_value"
                    continue
                return None

            return None

        return ArrayDecodeState.model_construct(
            opened=opened,
            raw_content=raw_content,
            containers=containers,
            mode=mode,
            string_is_key=string_is_key,
            in_escape=in_escape,
            hex_needed=hex_needed,
            num_phase=num_phase,
            literal_buf=literal_buf,
            closed=False,
            remaining_suffix=self.remaining_suffix,
        )
