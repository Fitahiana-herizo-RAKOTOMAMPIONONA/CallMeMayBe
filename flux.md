# Flux d'Exécution Complet — Exemple réel : `"add 40 and 2"`

> **Rappel avant rendu :** Pense à supprimer `flux.md` (comme `brainstorm.md`)
> avant ton push final Git.

Ce document trace **de bout en bout** ce que fait réellement ton programme lorsqu'on exécute :

```bash
uv run python -m src
```

sur un prompt `"add 40 and 2"` avec [`data/input/functions_definition.json`](file:///Users/herizora/Development/42/CallMeMayBe/data/input/functions_definition.json), en utilisant les **vraies valeurs** observées avec `Qwen/Qwen3-0.6B` (IDs de tokens, tailles d'index `Vocabulary`, logits bruts et masquages réels).

---

## Phase 1 — Lancement CLI & Configuration (`src/__main__.py` → `Config`)

1. **`python -m src`** exécute [`src/__main__.py`](file:///Users/herizora/Development/42/CallMeMayBe/src/__main__.py) :
   - Au niveau module, seuls `datetime`, `perf_counter` et `TYPE_CHECKING` sont importés (pas encore `torch`/`transformers`, donc démarrage instantané et `KeyboardInterrupt` capturable dès le début).
2. **`main()`** entre dans le bloc `try:` et importe `Application` et `Config`.
3. **`Config.load_from_arg()`** ([`src/infrastructure/config.py`](file:///Users/herizora/Development/42/CallMeMayBe/src/infrastructure/config.py)) lit les arguments CLI (ou prend les valeurs par défaut) :
   - `input` = `data/input/function_calling_tests.json`
   - `output` = `data/output/function_calling_results.json`
   - `functions_definition` = `data/input/functions_definition.json`
4. **`Application(config=config).run()`** ([`src/application/runner.py`](file:///Users/herizora/Development/42/CallMeMayBe/src/application/runner.py)) :
   - `config.validate_paths()` vérifie l'existence des 2 fichiers d'entrée (`is_file()`).
   - `config.prepare_output()` crée le dossier `data/output/` si besoin.
   - `load_function_definitions(...)` charge et valide les 5 fonctions (`fn_add_numbers`, `fn_greet`, `fn_reverse_string`, `fn_get_square_root`, `fn_substitute_string_with_regex`), vérifie que la liste n'est pas vide et qu'il n'y a aucun doublon de nom.
   - `load_prompts(...)` charge la liste de `PromptItem` (`prompt = "add 40 and 2"`).

---

## Phase 2 — Chargement du Modèle & Indexation du Vocabulaire (`Vocabulary`)

1. **Chargement du modèle (lazy import)** :
   - `from llm_sdk import Small_LLM_Model` puis `model = Small_LLM_Model()` charge `Qwen/Qwen3-0.6B` (poids `model.safetensors`, 311 tenseurs, tokenizer BPE).
2. **Chargement et décodage de `vocab.json`** :
   - `model.get_path_to_vocab_file()` renvoie le chemin local vers `vocab.json`.
   - `Vocabulary.from_vocab_file(vocab_path)` ([`src/infrastructure/vocabulary.py`](file:///Users/herizora/Development/42/CallMeMayBe/src/infrastructure/vocabulary.py)) :
     - Construit la table `bytes_to_unicode` (ex. `'Ġ'` → octet `0x20` = espace `' '`).
     - Décode les entrées UTF-8 valides de `vocab.json` :
       - `id_to_text` : **150 195** tokens valides (`max_vocab_id = 151 642`).
       - *(Les IDs spéciaux `151643..151935` comme `<|im_end|>` sont absents de `id_to_text`, donc resteront toujours masqués pendant la génération JSON.)*
3. **Pré-indexation dans `build_from_mapping`** (effectuée **1 seule fois** pour tous les prompts) :
   - `string_body_mask` : tableau NumPy booléen avec **145 451** `True`
   - `special_string_tokens` : **1 226** tokens (contenant `"` ou `\`)
   - `number_tokens` : **248** tokens (uniquement `0-9 - . e E + , } espace`)
   - `boolean_tokens` : **1 675** tokens
   - `null_tokens` : **144** tokens
   - `json_structural_tokens` : **3 130** tokens
   - `json_safe_tokens` : **147 013** tokens

---

## Phase 3 — Construction & Tokenization du Prompt (`_build_prompt` + `_encode_text`)

`ConstrainedDecoder.decode_prompt("add 40 and 2", functions)` appelle `_build_prompt(...)`, qui produit un texte de **1 961 caractères** structuré au format natif Qwen3 :

```text
<|im_start|>system
# Tools
...
<tools>
{"type": "function", "function": {"name": "fn_add_numbers", "description": "Add two numbers together and return their sum.", "parameters": {"type": "object", "properties": {"a": {"type": "number"}, "b": {"type": "number"}}, "required": ["a", "b"]}}}
... (4 autres fonctions) ...
</tools>
...
Extract exact values for literal arguments, and use a general regular expression matching the described pattern (not a single literal example from the text) for regex parameters.<|im_end|>
<|im_start|>user
add 40 and 2<|im_end|>
<|im_start|>assistant
<think>

</think>

<tool_call>
{"name": "
```

`_encode_text(prompt_text)` appelle `model.encode(...)` et renvoie **483 token IDs** (`input_ids`), dont les 15 derniers sont :

| Position | Token ID | Texte décodé | Rôle |
| :---: | :---: | :--- | :--- |
| 469 | `151645` | `<\|im_end\|>` | Fin du message utilisateur |
| 471 | `151644` | `<\|im_start\|>` | Début tour assistant |
| 472 | `77091` | `assistant` | Rôle assistant |
| 474 | `151667` | `<think>` | Balise thinking |
| 476 | `151668` | `</think>` | Ferme le thinking immédiatement |
| 478 | `151657` | `<tool_call>` | Ouvre l'appel d'outil |
| 480 | `4913` | `{"` | Début objet JSON |
| 481 | `606` | `name` | Clé `"name"` |
| 482 | `788` | `":` | Deux-points |
| 483 | `330` | ` "` | Espace + guillemet ouvrant de la valeur |

---

## Phase 4 — Décodage contraint étape par étape (vraies traces Qwen3-0.6B)

À chaque pas, `_get_logits_array(input_ids)` calcule un vecteur `logits` de taille **151 936** (via KV-cache `_CachedLogits` ou `model.get_logits_from_input_ids`).

### Étape A — Choix du nom de fonction (`_decode_function_name`)

`_get_name_pool` ne garde que les tokens dont tous les caractères appartiennent aux 5 noms de fonctions + `", :`.

- **STEP 1** (`generated = ""`)
  - `matches` = les 5 fonctions (`len = 5 > 1`), donc on consulte le LLM.
  - **Top 3 logits bruts du LLM** : `8822 'fn'` (`43.627`), `5168 ' fn'` (`28.688`), `11894 'fun'` (`26.202`).
  - **Masquage** : seuls **2 / 151 936** tokens restent valides (`'fn'` et `'f'`). `' fn'` et `'fun'` sont mis à `-inf`.
  - **Choisi (`argmax`)** : `8822` (`'fn'`, logit `43.627`).
  - `generated` devient `"fn"` ; `input_ids` passe à **484** tokens.

- **STEP 2** (`generated = "fn"`)
  - `matches` = toujours les 5 fonctions (`len = 5 > 1`).
  - **Top 3 logits bruts** : `2891 '_add'` (`36.505`), `8581 '_ADD'` (`23.549`), `5228 '_sub'` (`23.274`).
  - **Masquage** : **16 / 151 936** tokens valides (`'_add'`, `'_sub'`, `'_ad'`, `'_get'`, `'_g'`, etc.). `'_ADD'` est mis à `-inf`.
  - **Choisi (`argmax`)** : `2891` (`'_add'`, logit `36.505`).
  - `generated` devient `"fn_add"` ; `input_ids` passe à **485** tokens.

- **Court-circuit déterministe (début du STEP 3 de la boucle)** :
  - `matches = [n for n in fn_names if n.startswith("fn_add")]` → `["fn_add_numbers"]` (**`len(matches) == 1`** !).
  - Inutile de rappeler le LLM : `_decode_function_name` force `forced = "_numbers\""`, l'encode (`[32964 '_numbers', 1 '"']`) et l'ajoute à `input_ids` (**487** tokens).
  - Retourne `chosen_fn = fn_add_numbers` et `remaining = ', "arguments": {'`.

---

### Étape B — Injection de l'en-tête des arguments & clé `"a":`

1. `decode_prompt` encode `remaining` (`', "arguments": {'`) → tokens `[11 ',', 330 ' "', 16370 'arguments', 788 '":', 5212 ' {"']`.
2. Paramètre `idx = 0` (`"a"`, `type = "number"`, `is_last = False` → `expected_suffix = ","`).
3. Injection directe de `key_prefix = '"a":'` → tokens `[56693 '"a', 788 '":']`? *(avec `{"` déjà présent, `[64 'a', 788 '":']` ou `[56693, 788]` selon la concaténation — en pratique `encode('"a":')` = `[56693 '"a', 788 '":']` ou si `"a":` suit `{"` directement)*.
   - État courant de la séquence : `... {"name": "fn_add_numbers", "arguments": {"a":`.

---

### Étape C — Décodage contraint du paramètre `"a"` (`_decode_number_value`, `allow_float=True`)

Seuls les **248** tokens de `vocab.number_tokens` sont testés via `NumberDecodeState(allow_float=True, remaining_suffix=",")`.

- **STEP 3** (`phase = "lead_ws"`, `num_str = ""`)
  - **Top 3 logits bruts** : `220 ' '` (`32.862`), `330 ' "'` (`27.923`), `19 '4'` (`22.362`).
  - **Masquage** : **98 / 151 936** tokens valides. Notice : `330 ' "'` (un guillemet de string) avait le 2e meilleur score (`27.923`) mais est **bloqué (`-inf`)** car le type est `number` !
  - **Choisi** : `220` (`' '`, logit `32.862`). `phase` reste `"lead_ws"`.

- **STEP 4** (`phase = "lead_ws"`, `num_str = ""`)
  - **Top 3 logits bruts** : `19 '4'` (`42.080`), `17 '2'` (`26.694`), `18 '3'` (`25.871`).
  - **Masquage** : **98 / 151 936** tokens valides.
  - **Choisi** : `19` (`'4'`, logit `42.080`). `phase` → `"int_digits"`, `num_str = "4"`.

- **STEP 5** (`phase = "int_digits"`, `num_str = "4"`)
  - **Top 3 logits bruts** : `15 '0'` (`40.991`), `19 '4'` (`21.507`), `17 '2'` (`20.975`).
  - **Masquage** : seulement **14 / 151 936** tokens valides (chiffres `0-9`, `.`, `e`, `E`, `,`).
  - **Choisi** : `15` (`'0'`, logit `40.991`). `num_str` devient `"40"`.

- **STEP 6** (`phase = "int_digits"`, `num_str = "40"`)
  - **Top 3 logits bruts** : `11 ','` (`33.315`), `1335 ',"'` (`19.944`), `11248 '}}\n'` (`16.232`).
  - **Masquage** : **14 / 151 936** tokens valides. `',"'` et `'}}\n'` sont bloqués car `remaining_suffix == ","`.
  - **Choisi** : `11` (`','`, logit `33.315`).
  - `NumberDecodeState` se ferme (`closed=True`, `remaining_suffix=""`) → retourne `(40.0, "")`.

---

### Étape D — Injection de la clé `"b":` & décodage de `"b"` (`_decode_number_value`, `allow_float=True`)

1. Paramètre `idx = 1` (`"b"`, `type = "number"`, `is_last = True` → `expected_suffix = "}}"`).
2. `prev_suffix` est `""` (car `','` a déjà été consommé au STEP 6), donc `key_prefix = ' "b":'` → tokens `[330 ' "', 65 'b', 788 '":']`.
3. `NumberDecodeState(allow_float=True, remaining_suffix="}}")` :

- **STEP 7** (`phase = "lead_ws"`, `num_str = ""`)
  - **Top 3 logits bruts** : `220 ' '` (`38.485`), `330 ' "'` (`19.986`), `17 '2'` (`19.536`).
  - **Masquage** : **98 / 151 936** tokens valides (`' "'` encore bloqué).
  - **Choisi** : `220` (`' '`, logit `38.485`).

- **STEP 8** (`phase = "lead_ws"`, `num_str = ""`)
  - **Top 3 logits bruts** : `17 '2'` (`40.762`), `18 '3'` (`25.332`), `16 '1'` (`25.051`).
  - **Masquage** : **98 / 151 936** tokens valides.
  - **Choisi** : `17` (`'2'`, logit `40.762`). `phase` → `"int_digits"`, `num_str = "2"`.

- **STEP 9** (`phase = "int_digits"`, `num_str = "2"`)
  - **Top 3 logits bruts** :
    1. `11248 '}}\n'` (`31.929`) ← **Le LLM voulait mettre un `\n` après `}}` !**
    2. `3417 '}}'` (`21.163`)
    3. `95642 '"}}\n'` (`20.619`)
  - **Masquage** : **15 / 151 936** tokens valides. `11248 ('}}\n')` et `95642 ('"}}\n')` sont **rejetés (`-inf`)** car ils ne préfixent pas `remaining_suffix = "}}"`.
  - **Choisi** : `3417` (`'}}'`, logit `21.163`).
  - `NumberDecodeState` se ferme (`closed=True`, `remaining_suffix=""`) → retourne `(2.0, "")`.

---

## Phase 5 — Validation Pydantic & Écriture JSON (`save_results`)

1. `decode_prompt` construit et valide l'objet Pydantic :
   ```python
   FunctionCallResult(
       prompt="add 40 and 2",
       name="fn_add_numbers",
       parameters={"a": 40.0, "b": 2.0},
   )
   ```
2. `Application.run()` appelle `save_results(config.output, results)` ([`src/infrastructure/input_loader.py`](file:///Users/herizora/Development/42/CallMeMayBe/src/infrastructure/input_loader.py)) qui écrit dans `data/output/function_calling_results.json` :
   ```json
   [
     {
       "prompt": "add 40 and 2",
       "name": "fn_add_numbers",
       "parameters": {
         "a": 40.0,
         "b": 2.0
       }
     }
   ]
   ```
3. `src/__main__.py` affiche le résumé, appelle `consolelog(1, result)`, affiche le temps total et quitte avec le code `0`.

---

### Bilan chiffré de ce flux sur `"add 40 and 2"`
- **Appels au LLM (forward passes)** : seulement **9** au total pour tout le JSON (`2` pour le nom + `4` pour `a` + `3` pour `b`) grâce au forçage des clés `"a":`, `"b":` et à la complétion unique `fn_add` → `fn_add_numbers`.
- **Intervention réelle du constrained decoding** : prouvée notamment au **STEP 1** (`' fn'` et `'fun'` masqués), **STEP 2** (`'_ADD'` masqué), **STEP 3/7** (`' "'` bloqué), **STEP 6** (`',"'` bloqué) et **STEP 9** (`'}}\n'` à `31.929` bloqué au profit de `'}}'` à `21.163`).
