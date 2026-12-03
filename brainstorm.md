# Brainstorm & Guide de Préparation — Call Me Maybe

> **Note avant soumission :** Ce fichier (`brainstorm.md`) est un document de
> travail personnel pour préparer ton évaluation. Pense à le supprimer (ou
> l'exclure) avant le push final de rendu.

---

## 1. Est-ce que le projet est fini à 100 % sans le run ?

**Non — honnêtement, il est à ~85–90 % tant que le vrai modèle `Qwen/Qwen3-0.6B` n'a pas été exécuté de bout en bout.**

Ce qui **est validé** actuellement :
- Structure conforme (`uv run python -m src`, `Makefile`, `pyproject.toml`, `README.md`).
- Règles de style et typage (`flake8 .` = 0 erreur, `mypy .` avec les flags du sujet = 0 erreur).
- Validation Pydantic sur toutes les classes (`Config`, `PromptItem`, `FunctionDefinition`, `FunctionCallResult`, `Vocabulary`, `StringDecodeState`, `NumberDecodeState`, `LiteralDecodeState`, `ConstrainedDecoder`, `Application`).
- Aucune méthode/attribut privé de `llm_sdk` utilisé.
- 8 tests unitaires `pytest` qui passent (sur les chargeurs JSON, les automates DFA/chaînes/booléens et un `FakeModel` déterministe).

Ce qui **NE PEUT PAS être garanti à 100 % sans exécuter le vrai modèle** :
1. **La précision réelle (>= 90 % exigés par la section V.5)** : un `FakeModel` valide la *grammaire* et le *masquage*, pas l'intelligence de `Qwen/Qwen3-0.6B` sur ton prompt formaté (notamment les cas difficiles comme `fn_substitute_string_with_regex` avec regex et remplacement).
2. **Le temps d'exécution réel (< 5 minutes exigés par la section V.5)** : `Small_LLM_Model.get_logits_from_input_ids()` recalcule toute la passe avant du transformer à chaque token (pas de KV-cache dans `llm_sdk`). Il faut mesurer le temps réel sur ta machine.
3. **Le comportement sur des cas non couverts par les données d'exemple** : paramètres de type `array` ou `object`, prompts ambigus, très longues chaînes, ou `make lint` dans un environnement vierge.

---

## 2. Checklist obligatoire à exécuter avant l'évaluation

### A. Lancer le vrai modèle et inspecter la sortie
```bash
uv run python -m src
```
À vérifier ensuite :
1. **Temps d'exécution** : `time uv run python -m src` (doit être `< 5 min`).
2. **Validité JSON** :
   ```bash
   uv run python -m json.tool data/output/function_calling_results.json > /dev/null
   ```
3. **Précision sur les 11 prompts de `data/input/function_calling_tests.json`** :
   Ouvre `data/output/function_calling_results.json` et vérifie **chaque** entrée :
   - `What is the sum of 2 and 3?` -> `fn_add_numbers`, `a=2`, `b=3`
   - `What is the sum of 265 and 345?` -> `fn_add_numbers`, `a=265`, `b=345`
   - `Greet shrek` -> `fn_greet`, `name="shrek"`
   - `Greet john` -> `fn_greet`, `name="john"`
   - `Reverse the string 'hello'` -> `fn_reverse_string`, `s="hello"` (vérifie qu'il n'y a pas de guillemets simples en trop `"'hello'"` !)
   - `Reverse the string 'world'` -> `fn_reverse_string`, `s="world"`
   - `What is the square root of 16?` -> `fn_get_square_root`, `a=16`
   - `Calculate the square root of 144` -> `fn_get_square_root`, `a=144`
   - `Replace all numbers in "Hello 34 I'm 233 years old" with NUMBERS` -> `fn_substitute_string_with_regex` (`source_string="Hello 34 I'm 233 years old"`, `regex` valide type `\\d+` ou `[0-9]+`, `replacement="NUMBERS"`)
   - `Replace all vowels in 'Programming is fun' with asterisks` -> `fn_substitute_string_with_regex` (`source_string="Programming is fun"`, `regex="[aeiouAEIOU]"` ou `"[aeiou]"`, `replacement="*"`)
   - `Substitute the word 'cat' with 'dog' in 'The cat sat on the mat with another cat'` -> `fn_substitute_string_with_regex` (`source_string="The cat sat on the mat with another cat"`, `regex="cat"`, `replacement="dog"`)

> Si un des 11 prompts se trompe (par ex. guillemets simples gardés dans `'hello'` ou `replacement="asterisks"` au lieu de `"*"`), c'est dans `ConstrainedDecoder._build_prompt` (`src/decoder/constrained_decoder.py`) qu'il faudra ajuster légèrement l'instruction système !

### B. Tester les cas limites (Section V.6)
Crée un fichier temporaire de test avec :
- Chaîne vide : `{"prompt": ""}`
- Tableau vide : `[]`
- Grands nombres / nombres négatifs / flottants : `"Add -12.5 and 1000000"`
- Caractères spéciaux : guillemets doubles `"`, antislashs `\`, accents `éàç`
- JSON cassé en entrée (`{bad`) -> doit afficher une erreur claire et quitter proprement sans traceback Python.
- Fichier manquant -> doit quitter proprement avec un code retour non nul.

### C. Tester un clone propre (comme la moulinette / le reviewer)
```bash
git clone <ton-repo> /tmp/test_eval
cd /tmp/test_eval
uv sync
uv run python -m src
make lint
```
Vérifie :
- Que `data/output/` n'est **pas** suivi par Git (`git ls-files data/output` doit être vide).
- Que `llm_sdk/` fonctionne bien via `uv sync` sans chemin absolu local.
- Que `flake8` et `mypy` passent bien sur le poste d'évaluation (si `flake8`/`mypy` ne sont pas installés globalement sur la machine de test, vérifier si tu dois les ajouter en `dev` dependencies dans `pyproject.toml`).

### D. Vérifier la conformité stricte de `src/decoder/constrained_decoder.py`
Point technique à connaître / améliorer si besoin :
- Que se passe-t-il si un test de l'évaluation contient un paramètre de type `"array"` ou `"object"` ? Actuellement `_decode_parameter` retombe sur `_decode_string_value` pour les types inconnus. À savoir justifier ou enrichir si nécessaire.
- Vérifie que `README.md` indique les **vraies** métriques observées (temps d'exécution et score réel sur les 11 tests) une fois que tu auras exécuté `uv run python -m src`.

---

## 3. Tout ce que tu dois étudier et maîtriser avant la soutenance

Le sujet insiste (Chapitres II et VIII) : **tu dois comprendre chaque ligne du projet et savoir la modifier en direct.**

### Sujet 1 — Architecture générale & flux d'exécution
Relis ces fichiers dans l'ordre :
1. `src/__main__.py` : point d'entrée `python -m src`, capture propre des exceptions (`FileNotFoundError`, `ValueError`, `OSError`, `RuntimeError`), écriture sur `stderr` et retour `1`.
2. `src/infrastructure/config.py` : `Config(BaseModel)` avec `argparse`, `load_from_arg` (`@classmethod`), `validate_paths()`, `prepare_output()`.
3. `src/model/model.py` : schémas Pydantic (`PromptItem`, `ParameterDefinition`, `ReturnDefinition`, `FunctionDefinition`, `FunctionCallResult`).
4. `src/infrastructure/input_loader.py` : `load_json`, `load_prompts`, `load_function_definitions` (vérifie tableau JSON + unicité des noms), `save_results`.
5. `src/application/runner.py` : `Application.run()` qui orchestre le pipeline.

**Questions à savoir répondre :**
- Pourquoi `Config` utilise `extra="forbid"` alors que `FunctionDefinition` / `ParameterDefinition` utilisent `extra="ignore"` ?
- Pourquoi `uv run python -m src` nécessite `src/__init__.py` et `src/__main__.py` ?
- Comment est géré le cas où `function_calling_tests.json` est vide (`[]`) vs `functions_definition.json` vide ?

---

### Sujet 2 — Le SDK (`llm_sdk`) et ses contraintes
Relis `llm_sdk/llm_sdk/__init__.py` pour comprendre ce que fait le wrapper (sans jamais appeler ses membres privés `_...` dans `src/`) :
- `Small_LLM_Model()` charge `Qwen/Qwen3-0.6B` (auto-sélection `mps > cuda > cpu`, `float16` sur GPU/MPS, `float32` sur CPU).
- `encode(text: str)` -> retourne un tensor 2D `[[id1, id2, ...]]` (dans `_encode_text`, on utilise `.tolist()` pour rester indépendant de `torch`).
- `get_logits_from_input_ids(input_ids: list[int]) -> list[float]` -> retourne le vecteur de scores bruts (logits) pour tous les tokens du modèle (~151 936 valeurs pour Qwen3).
- `get_path_to_vocab_file()` -> retourne le chemin local vers `vocab.json`.

**Questions à savoir répondre :**
- Quelle est la différence entre un **logit** et une **probabilité** ? (Logits = scores bruts non normalisés avant `softmax` ; mettre `-inf` avant `softmax` ou `argmax` donne une probabilité de `0`).
- Pourquoi `argmax` sur les logits donne le même token qu'un `argmax` après `softmax` ? (La fonction exponentielle / softmax est strictement croissante).

---

### Sujet 3 — Tokenization BPE & `vocab.json` (`src/infrastructure/vocabulary.py`)
C'est une des parties les plus importantes en soutenance :
- **Byte-level BPE (GPT-2 / Qwen)** : `vocab.json` associe des chaînes BPE à des IDs entiers (`0..151642`).
- Les espaces sont représentés par `Ġ` (U+0120), les retours à la ligne par `Ċ` (U+010A), etc., via la bijection `bytes_to_unicode()`.
- Pour retrouver le vrai texte d'un token, on inverse ce mapping (`unicode_to_byte`) pour récupérer les octets bruts, puis `.decode("utf-8")`.
- Pourquoi on précalcule `string_body_mask` (tableau booléen NumPy) et `special_string_tokens` / `number_tokens` / `boolean_tokens` :
  - Parcourir 151 643 tokens en Python pur à chaque step serait trop lent.
  - Le masque booléen NumPy permet d'autoriser ~145k tokens d'un coup en `O(1)` vectorisé, et de ne vérifier en Python que les ~2000 tokens contenant `"` ou `\` (ou ~200 tokens pour les nombres).

**Questions à savoir répondre :**
- Que se passe-t-il pour les tokens spéciaux (`>= 151643`, comme `<|im_end|>`) qui sont dans les logits mais pas dans `vocab.json` ? -> Ils restent à `False` dans le masque, donc mis à `-inf`, donc jamais générés pendant le JSON.
- Pourquoi certains tokens de `vocab.json` renvoient `None` dans `decode_vocab_token` ? -> Ce sont des octets UTF-8 incomplets (ex. premier octet d'un caractère multi-octets).

---

### Sujet 4 — Prompting Qwen3 & Constrained Decoding (`src/decoder/constrained_decoder.py`)
Étudie chaque méthode de `ConstrainedDecoder` :
1. **`_build_prompt`** :
   - Format natif Qwen3 : `<|im_start|>system ... <tools>...</tools> ... <|im_start|>user ... <|im_start|>assistant\n<think>\n\n</think>\n\n<tool_call>\n{"name": "`.
   - Pourquoi `<think>\n\n</think>` ? Qwen3 est un modèle avec mode de raisonnement ; fermer la balise `<think>` force le modèle à passer directement à la génération du tool call.
2. **`_decode_function_name`** :
   - Comment on force le choix parmi les fonctions existantes **sans heuristique** : on n'autorise que les tokens qui prolongent un préfixe valide d'au moins un `fn.name`, ou qui ferment `"` suivi d'un préfixe valide de `, "arguments": {`.
   - Pourquoi on autorise les tokens comme `",` (token 497 dans Qwen3) ? Parce que le BPE fusionne `"` et `,` en un seul token !
3. **Les 3 machines à états pour les valeurs** :
   - `StringDecodeState` :
     - `opened` (autorise `' '` optionnel avant le `"` ouvrant, ex. token `' "'` ou `' "\\'`).
     - `in_escape` & `hex_needed` (autorise uniquement `\"`, `\\`, `\/`, `\b`, `\f`, `\n`, `\r`, `\t`, `\uXXXX`, bloque `\d` ou retours à la ligne bruts `< 0x20`).
     - Fermeture sur `"` suivi d'un préfixe du `remaining_suffix` (`","` si d'autres paramètres suivent, `"}}"` pour le dernier paramètre).
   - `NumberDecodeState` :
     - DFA strict JSON : `lead_ws` -> `sign` -> `zero` / `int_digits` -> `dot` -> `frac_digits` -> `exp_sign` -> `exp_digits`.
     - Bloque `05` (zéro initial suivi de chiffre), bloque `2.` sans chiffre après le point, bloque `.` si `allow_float=False` (`integer`).
     - Ne peut se fermer sur `,` ou `}` que dans un état acceptant (`zero`, `int_digits`, `frac_digits`, `exp_digits`).
   - `LiteralDecodeState` :
     - Contraint `boolean` à `true`/`false` et `null` à `null`.
4. **Sécurité anti-boucle infinie** :
   - `max_string_tokens` et `max_number_tokens` forcent la fermeture avant d'exploser le budget de tokens (et empêchent d'ouvrir un `\` sur l'avant-dernier token).

---

## 4. Modifications possibles en live pendant l'évaluation (Chapitre VIII)

Prépare-toi à savoir faire ces petits changements rapidement (2 à 5 minutes) si l'évaluateur te le demande :

1. **Passer du greedy decoding (`argmax`) au sampling avec température** :
   - Dans `_pick_best_token` (`src/decoder/constrained_decoder.py`) : appliquer `logits / temperature`, soustraire `np.max` pour la stabilité numérique, calculer `probs = np.exp(shifted) / np.sum(np.exp(shifted))` (sur les tokens valides), puis `np.random.choice(len(probs), p=probs)`.
2. **Ajouter un argument CLI `--model` ou `--verbose`** :
   - Ajouter le champ dans `Config` (`src/infrastructure/config.py`) + argument `argparse`, puis le passer à `Small_LLM_Model(model_name=...)` dans `Application.run()`.
3. **Afficher en direct chaque token généré pendant le décodage** :
   - Dans `_decode_function_name` / `_decode_string_value` / `_decode_number_value` : afficher `self.vocab.id_to_text[chosen_id]` avec `print(..., end="", flush=True)`.
4. **Ajouter le support d'un nouveau type JSON (ex: `"array"` de nombres ou de chaînes)** :
   - Ajouter une méthode `_decode_array_value` appelée depuis `_decode_parameter` quand `norm_type == "array"`.
5. **Forcer les `number` en `float` systématiquement (ex. `2.0` au lieu de `2`)** :
   - Dans `_decode_number_value` : retourner `float(state.num_str)` quand `allow_float=True`.
