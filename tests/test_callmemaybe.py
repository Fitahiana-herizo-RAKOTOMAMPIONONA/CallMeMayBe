"""Unit tests for CallMeMayBe constrained decoding and CLI pipeline."""

import json
from pathlib import Path
from typing import Callable

import pytest

from src.__main__ import main as cli_main
from src.decoder.constrained_decoder import (
    ConstrainedDecoder,
    LiteralDecodeState,
    NumberDecodeState,
    StringDecodeState,
)
from src.infrastructure.config import Config
from src.infrastructure.input_loader import (
    load_function_definitions,
    load_prompts,
    save_results,
)
from src.infrastructure.vocabulary import Vocabulary
from src.model.model import (
    FunctionCallResult,
    FunctionDefinition,
    ParameterDefinition,
    ReturnDefinition,
)


class FakeModel:
    """Deterministic fake LLM client for testing constrained decoding."""

    def __init__(
        self,
        vocab_map: dict[int, str],
        scorer: Callable[[list[int], dict[int, str]], list[float]],
    ) -> None:
        self._vocab_map = vocab_map
        self._text_to_id = {text: tid for tid, text in vocab_map.items()}
        self._scorer = scorer

    def encode(self, text: str) -> list[list[int]]:
        """Encode known tokens greedily by longest match."""
        ids: list[int] = []
        idx = 0
        sorted_tokens = sorted(
            self._text_to_id.items(),
            key=lambda item: len(item[0]),
            reverse=True,
        )
        while idx < len(text):
            matched = False
            for tok_str, tid in sorted_tokens:
                if tok_str and text.startswith(tok_str, idx):
                    ids.append(tid)
                    idx += len(tok_str)
                    matched = True
                    break
            if not matched:
                ids.append(0)
                idx += 1
        return [ids]

    def get_logits_from_input_ids(self, input_ids: list[int]) -> list[float]:
        """Return synthetic logits computed by the test scorer."""
        return self._scorer(input_ids, self._vocab_map)

    def get_path_to_vocab_file(self) -> str:
        """Unused in unit tests using build_from_mapping."""
        return "vocab.json"


def _build_test_vocab() -> Vocabulary:
    """Create a compact vocabulary covering JSON and BPE boundary tokens."""
    tokens = [
        "<pad>",
        '"',
        ",",
        ":",
        "{",
        "}",
        "}}",
        '",',
        '"}',
        '"}}',
        " ",
        ' "',
        ' "\\',
        "\\",
        "n",
        "d",
        "+",
        '+",',
        "-",
        ".",
        "0",
        "1",
        "2",
        "3",
        "4",
        "5",
        "true",
        " true",
        "false",
        "null",
        "fn_add",
        "fn_greet",
        "fn_regex",
        "fn_flag",
        "fn_invalid",
        "Alice",
        "hello",
        "a",
        "b",
        "name",
        "flag",
        "source",
        "pattern",
        "\\n",
        "\n",
    ]
    mapping = {idx: tok for idx, tok in enumerate(tokens)}
    return Vocabulary.build_from_mapping(mapping, max_vocab_id=len(tokens))


def test_config_load_from_arg() -> None:
    """Verify CLI arguments populate Config fields properly."""
    cfg = Config.load_from_arg([
        "--input",
        "custom_in.json",
        "--output",
        "custom_out.json",
        "--functions_definition",
        "custom_fn.json",
    ])
    assert cfg.input == Path("custom_in.json")
    assert cfg.output == Path("custom_out.json")
    assert cfg.functions_definition == Path("custom_fn.json")


def test_input_loader_errors(tmp_path: Path) -> None:
    """Verify graceful errors on invalid JSON, empty defs, and duplicates."""
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{invalid", encoding="utf-8")
    with pytest.raises(ValueError):
        load_prompts(bad_json)

    not_array = tmp_path / "obj.json"
    not_array.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError):
        load_function_definitions(not_array)

    dup_defs = tmp_path / "dup.json"
    dup_defs.write_text(
        json.dumps([
            {"name": "f1", "description": "d", "parameters": {}},
            {"name": "f1", "description": "d2", "parameters": {}},
        ]),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate"):
        load_function_definitions(dup_defs)

    empty_prompt = tmp_path / "empty_prompt.json"
    empty_prompt.write_text(json.dumps([{"prompt": ""}]), encoding="utf-8")
    loaded = load_prompts(empty_prompt)
    assert len(loaded) == 1
    assert loaded[0].prompt == ""


def test_string_state_blocks_invalid_escapes_and_control_chars() -> None:
    """Verify JSON string state enforces valid escapes and rejects raw ctrl."""
    state = StringDecodeState(remaining_suffix="}}")
    s1 = state.advance(' "\\')
    assert s1 is not None and s1.opened and s1.in_escape
    assert s1.advance("d") is None
    s2 = s1.advance("\\")
    assert s2 is not None and not s2.in_escape
    s3 = s2.advance("d")
    assert s3 is not None
    assert s3.advance("\n") is None
    s4 = s3.advance('+"}}')
    assert s4 is not None and s4.closed
    assert s4.remaining_suffix == ""
    assert json.loads(f'"{s4.raw_content}"') == "\\d+"


def test_number_state_enforces_json_number_grammar() -> None:
    """Verify number DFA blocks invalid leading zeros and trailing dots."""
    int_state = NumberDecodeState(allow_float=False, remaining_suffix=",")
    assert int_state.advance(" -") is not None
    z = int_state.advance("0")
    assert z is not None
    assert z.advance("5") is None
    assert z.advance(".") is None
    done = z.advance(",")
    assert done is not None and done.closed and done.num_str == "0"

    flt_state = NumberDecodeState(allow_float=True, remaining_suffix="}}")
    f1 = flt_state.advance(" 2")
    assert f1 is not None
    f2 = f1.advance(".")
    assert f2 is not None
    assert f2.advance("}}") is None
    f3 = f2.advance("5")
    assert f3 is not None
    f4 = f3.advance("}}")
    assert f4 is not None and f4.closed and f4.num_str == "2.5"


def test_literal_state_boolean() -> None:
    """Verify boolean literal decoding accepts leading space and closes."""
    state = LiteralDecodeState(
        targets=("true", "false"),
        remaining_suffix="}}",
    )
    s1 = state.advance(" true")
    assert s1 is not None and not s1.closed
    s2 = s1.advance("}}")
    assert s2 is not None and s2.closed and s2.buf == "true"


def test_constrained_decoder_blocks_invalid_fn_and_parses_types() -> None:
    """Verify decoder rejects unlisted functions and enforces typed params."""
    vocab = _build_test_vocab()
    fn_add = FunctionDefinition(
        name="fn_add",
        description="Add two numbers.",
        parameters={
            "a": ParameterDefinition(type="number"),
            "b": ParameterDefinition(type="integer"),
        },
        returns=ReturnDefinition(type="number"),
    )
    fn_flag = FunctionDefinition(
        name="fn_flag",
        description="Set a boolean flag.",
        parameters={"flag": ParameterDefinition(type="boolean")},
        returns=ReturnDefinition(type="boolean"),
    )

    planned = [
        "fn_invalid",
        "fn_add",
        '",',
        "2",
        ".",
        "5",
        ",",
        "3",
        "}",
    ]
    step_idx = {"i": 0}

    def scorer(input_ids: list[int], vmap: dict[int, str]) -> list[float]:
        scores = [-10.0] * (max(vmap.keys()) + 1)
        idx = step_idx["i"]
        step_idx["i"] += 1
        # First step strongly prefers invalid function name 'fn_invalid'.
        if idx == 0:
            for tid, text in vmap.items():
                if text == "fn_invalid":
                    scores[tid] = 100.0
                elif text == "fn_add":
                    scores[tid] = 50.0
            return scores
        target = planned[idx] if idx < len(planned) else "}}"
        for tid, text in vmap.items():
            if text == target:
                scores[tid] = 50.0
        # Ensure '}' vs '}}' works when closing last param
        if target == "}":
            for tid, text in vmap.items():
                if text == "}}":
                    scores[tid] = 60.0
        return scores

    model = FakeModel(vocab.id_to_text, scorer)
    decoder = ConstrainedDecoder(model=model, vocab=vocab)
    result = decoder.decode_prompt("Add 2.5 and 3", [fn_add, fn_flag])
    assert result.name == "fn_add"
    assert result.parameters == {"a": 2.5, "b": 3}


def test_save_results_and_cli_missing_file(tmp_path: Path) -> None:
    """Verify save_results output format and CLI error exit code."""
    out_file = tmp_path / "nested" / "results.json"
    results = [
        FunctionCallResult(
            prompt="Say hi",
            name="fn_greet",
            parameters={"name": "Alice"},
        )
    ]
    save_results(out_file, results)
    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert loaded == [
        {
            "prompt": "Say hi",
            "name": "fn_greet",
            "parameters": {"name": "Alice"},
        }
    ]

    exit_code = cli_main([
        "--input",
        str(tmp_path / "does_not_exist.json"),
    ])
    assert exit_code == 1


def test_vocab_from_file_and_string_boolean_decoding(tmp_path: Path) -> None:
    """Verify byte-level BPE loading and string/boolean decoding."""
    vocab_path = tmp_path / "vocab.json"
    vocab_path.write_text(
        json.dumps({
            '"': 0,
            ",": 1,
            ":": 2,
            "{": 3,
            "}": 4,
            "}}": 5,
            '",': 6,
            '"}': 7,
            '"}}': 8,
            "Ġ": 9,
            'Ġ"': 10,
            "Ġtrue": 11,
            "Ġfalse": 12,
            "fn_say": 13,
            "fn_noop": 14,
            "msg": 15,
            "ok": 16,
            "hello": 17,
            "Ġworld": 18,
            "a": 19,
        }),
        encoding="utf-8",
    )
    vocab = Vocabulary.from_vocab_file(vocab_path)
    assert vocab.id_to_text[9] == " "
    assert vocab.id_to_text[18] == " world"

    fn_say = FunctionDefinition(
        name="fn_say",
        description="Say message with flag.",
        parameters={
            "msg": ParameterDefinition(type="string"),
            "ok": ParameterDefinition(type="boolean"),
        },
        returns=ReturnDefinition(type="string"),
    )
    fn_noop = FunctionDefinition(
        name="fn_noop",
        description="Do nothing.",
        parameters={},
        returns=ReturnDefinition(type="null"),
    )

    planned = ["fn_say", '",', ' "', "hello", " world", '",', " true", "}}"]
    state = {"idx": 0}

    def scorer(input_ids: list[int], vmap: dict[int, str]) -> list[float]:
        scores = [-5.0] * (max(vmap.keys()) + 1)
        idx = state["idx"]
        state["idx"] += 1
        target = planned[idx] if idx < len(planned) else "}}"
        for tid, text in vmap.items():
            if text == target:
                scores[tid] = 50.0
        return scores

    model = FakeModel(vocab.id_to_text, scorer)
    decoder = ConstrainedDecoder(model=model, vocab=vocab)
    res = decoder.decode_prompt("Say hello world", [fn_say, fn_noop])
    assert res.name == "fn_say"
    assert res.parameters == {"msg": "hello world", "ok": True}

    state["idx"] = 0
    planned[:] = ["fn_noop", '",']
    res_noop = decoder.decode_prompt("Do nothing", [fn_say, fn_noop])
    assert res_noop.name == "fn_noop"
    assert res_noop.parameters == {}
