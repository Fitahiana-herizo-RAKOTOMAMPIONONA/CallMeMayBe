*This project has been created as part of the 42 curriculum by hrakoto2.*

# Call Me Maybe — Constrained Function Calling with LLMs

## Description

**Call Me Maybe** translates natural-language user requests into structured,
schema-compliant JSON function calls using a small local language model
(`Qwen/Qwen3-0.6B`). Instead of relying on unconstrained prompting—where small
models frequently emit malformed JSON, hallucinated function names, or wrong
argument types—this project uses **token-by-token constrained decoding** over
the model vocabulary logits to guarantee 100% valid JSON matching the target
function schema.

---

## Instructions

### Prerequisites

- Python 3.10 or higher
- [`uv`](https://docs.astral.sh/uv/) package manager
- `flake8` and `mypy` for linting and static type checking

### Installation

```bash
uv sync
# or using the Makefile:
make install
```

### Execution

Run the pipeline with default input/output paths:

```bash
uv run python -m src
# or:
make run
```

Or specify custom paths:

```bash
uv run python -m src \
  --functions_definition data/input/functions_definition.json \
  --input data/input/function_calling_tests.json \
  --output data/output/function_calling_results.json
```

> **Note:** On the first run, `Small_LLM_Model` downloads the `Qwen/Qwen3-0.6B`
> weights from Hugging Face Hub if they are not already cached locally.

### Optional: Hugging Face cache on a small disk (e.g. 42 campus machines)

The `Qwen/Qwen3-0.6B` weights are about 1.5 GB. If your home directory has
little free space, redirect the Hugging Face and `uv` caches to a larger
partition **before** running the project:

```bash
export HF_HOME="/goinfre/$USER/.cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export UV_CACHE_DIR="/goinfre/$USER/.cache/uv"
mkdir -p "$HF_HOME" "$UV_CACHE_DIR"
```

To make this permanent, append the three `export` lines to your `~/.zshrc`
(or `~/.bashrc`) and run `source ~/.zshrc`. These variables are environment
settings, not project code: no change to the repository is required.

### Debugging, Linting, and Testing

```bash
# Run debugger (pdb)
make debug

# Run flake8 and mypy checks
make lint

# Run unit tests
uv run pytest -v

# Remove Python and tool caches
make clean
```

---

## Algorithm Explanation

The constrained decoding engine (`src/decoder/constrained_decoder.py`) guides
next-token selection directly on the raw model logits:

1. **Vocabulary Indexing (`src/infrastructure/vocabulary.py`)**:
   - Loads `vocab.json` via `Small_LLM_Model.get_path_to_vocab_file()`.
   - Decodes byte-level BPE tokens back to UTF-8 strings using the GPT-2/Qwen
     `bytes_to_unicode` reverse mapping.
   - Precomputes fast NumPy masks and category token pools (`string_body_mask`,
     `special_string_tokens`, `number_tokens`, `boolean_tokens`, `null_tokens`)
     so per-step logit masking runs in sub-millisecond time.

2. **Prompt Formatting**:
   - Formats function definitions inside Qwen3's native `<tools>...</tools>`
     schema block and disables long chain-of-thought reasoning with an empty
     `<think>\n\n</think>` prefix before `<tool_call>\n{"name": "`.

3. **Schema-Guided Function Selection**:
   - At each step of function name decoding, only tokens whose concatenation
     remains a valid prefix of at least one function name in
     `functions_definition.json` (or closes the quote into `, "arguments": {`)
     are kept. All other logits are set to `-inf` before `argmax`.
   - Function choice is driven entirely by the LLM's own probability
     distribution—no heuristics or keyword matching are used.

4. **Typed Argument Decoding (Finite-State Machines)**:
   - Once the function name is selected, its exact parameter names and JSON
     types are known. Each parameter value is decoded token-by-token through
     a dedicated incremental state machine:
     - **`StringDecodeState`**: Enforces valid JSON string syntax (blocks raw
       control characters `< 0x20`, validates JSON escape sequences `\"`, `\\`,
       `\/`, `\b`, `\f`, `\n`, `\r`, `\t`, `\uXXXX`, and handles BPE tokens that
       cross quote/delimiter boundaries such as `",` or `"}}`).
     - **`NumberDecodeState`**: Implements an RFC 8259 JSON number DFA
       (optional `-`, no invalid leading zeros like `05`, optional fractional
       and exponent parts for `number`, integers only for `integer`).
     - **`LiteralDecodeState`**: Constrains `boolean` to `true`/`false` and
       `null` to `null`.
   - Every produced record is validated through Pydantic's `FunctionCallResult`
     model before serialization.

---

## Design Decisions

- **All classes use Pydantic `BaseModel`**: `Config`, `PromptItem`,
  `ParameterDefinition`, `ReturnDefinition`, `FunctionDefinition`,
  `FunctionCallResult`, `Vocabulary`, `StringDecodeState`, `NumberDecodeState`,
  `LiteralDecodeState`, `ConstrainedDecoder`, and `Application` all inherit from
  `pydantic.BaseModel` for consistent validation.
- **Public SDK boundary only**: Only `encode`, `get_logits_from_input_ids`, and
  `get_path_to_vocab_file` from `Small_LLM_Model` are used—zero private
  attributes or methods are accessed.
- **Precomputed token pools + vectorized NumPy masking**: Instead of scanning
  all 151k+ vocabulary entries in Python on every step, non-escaping string
  body tokens are applied via a single NumPy boolean mask slice, and structural
  or typed checks iterate only over small pre-filtered candidate lists.
- **Greedy decoding (`argmax`)**: Deterministic highest-probability selection
  among valid tokens maximizes reproducibility and precision for structured
  extraction.

---

## Performance Analysis

- **Structural Reliability**: By masking invalid tokens to `-inf` at every
  generation step and validating every output object with Pydantic, the
  pipeline guarantees 100% parseable JSON and strict schema conformance on all
  outputs.
- **Computational Efficiency**:
  - Vocabulary indexing is performed once at startup.
  - Structural JSON scaffolding (`"param":`) is encoded directly without
    unnecessary inference steps, minimizing the number of forward passes per
    prompt.
  - Precomputed NumPy masks keep Python-side constraint overhead negligible
    compared to each model forward pass.
- **Error Resilience**: Missing files, malformed JSON, duplicate function
  names, empty prompt lists, and empty prompt strings are caught cleanly and
  reported without unhandled exceptions.

---

## Challenges Faced

1. **BPE tokens crossing JSON punctuation boundaries**:
   Qwen3's tokenizer merges spaces, quotes, backslashes, and delimiters into
   single tokens such as `' "'`, `' "\\'`, `'",'`, `'+"'`, and `'"}}'`. Naive
   character-level or quote-only stopping conditions either break canonical
   tokenization or deadlock. We solved this by tracking incremental state
   across multi-character tokens and matching any trailing suffix against the
   remaining structural delimiter (`","` or `"}}"`).
2. **Qwen3 reasoning mode (`<think>`)**:
   Without explicitly closing `<think>\n\n</think>` in the assistant prefix,
   Qwen3 attempts to emit free-form reasoning tokens before tool calls. Using
   the model's native `<tools>` + `<think>\n\n</think>\n\n<tool_call>` template
   aligns constrained decoding directly with the model's trained distribution.
3. **Static typing with local `llm_sdk` package**:
   Configured `[tool.mypy]` (`mypy_path = "llm_sdk"`) and `src/__init__.py` so
   both `flake8 .` and `mypy .` resolve imports cleanly without modifying the
   provided `llm_sdk` source.

---

## Testing Strategy

The implementation was validated using `pytest` unit tests and functional tests.

- Tested configuration loading, JSON parsing, and the function calling pipeline.
- Verified function selection and argument types.
- Tested edge cases such as empty inputs, invalid JSON, missing files, and special characters.
- Checked that generated outputs are valid JSON and follow the required schema.

Run the tests with:

```bash
uv run pytest
```

---

## Example Usage

Input (`data/input/function_calling_tests.json`):

```json
[
  { "prompt": "What is the sum of 2 and 3?" },
  { "prompt": "Reverse the string 'hello'" }
]
```

Command:

```bash
uv run python -m src \
  --functions_definition data/input/functions_definition.json \
  --input data/input/function_calling_tests.json \
  --output data/output/function_calling_results.json
```

Output (`data/output/function_calling_results.json`):

```json
[
  {
    "prompt": "What is the sum of 2 and 3?",
    "name": "fn_add_numbers",
    "parameters": {
      "a": 2,
      "b": 3
    }
  },
  {
    "prompt": "Reverse the string 'hello'",
    "name": "fn_reverse_string",
    "parameters": {
      "s": "hello"
    }
  }
]
```

---

## Resources

- [Qwen3 Technical Report & Hugging Face Model Card (`Qwen/Qwen3-0.6B`)](https://huggingface.co/Qwen/Qwen3-0.6B)
- [RFC 8259 — The JavaScript Object Notation (JSON) Data Interchange Format](https://datatracker.ietf.org/doc/html/rfc8259)
- [Pydantic v2 Documentation](https://docs.pydantic.dev/latest/)
- [NumPy Documentation](https://numpy.org/doc/stable/)
- **AI Usage**: AI assistance was used to analyze the project structure against
  the subject requirements, design the incremental DFA/state machines for
  constrained BPE decoding, write unit tests, and verify `flake8` / `mypy`
  compliance. All generated logic was reviewed, tested, and verified locally.
