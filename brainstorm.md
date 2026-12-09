# Brainstorm — Concepts & Référence Complète Fonction par Fonction

> **Rappel avant rendu :** Pense à supprimer `brainstorm.md` avant ton push
> final de soumission Git.

---

## Partie 1 — Tous les concepts clés à maîtriser pour la soutenance

### 1. Function Calling vs LLM classique
- Un LLM classique répond en texte libre (`"The sum of 2 and 3 is 5"`).
- Un système de **function calling** traduit la requête en un objet JSON structuré contenant le nom exact d'une fonction disponible (`name`) et ses arguments typés (`parameters`).
- Le programme **n'exécute pas** la fonction : il produit uniquement la structure JSON prête à être exécutée par un système externe.

### 2. Logits, Masquage (`-inf`) et `argmax`
- À chaque étape, le modèle (`Qwen/Qwen3-0.6B`) reçoit `input_ids` et renvoie un vecteur de **logits** de taille `~151 936` (un score réel brut pour chaque token du vocabulaire).
- Plus le logit est élevé, plus le modèle considère ce token probable.
- **Constrained decoding** :
  1. On construit un masque booléen `valid_mask` (`True` = token autorisé par la grammaire JSON et le schéma à cet instant, `False` = token interdit).
  2. On remplace les logits des tokens interdits par `-np.inf` (`np.where(valid_mask, logits, -np.inf)`).
  3. On sélectionne le meilleur token valide avec `np.argmax(masked)`.
- **Pourquoi `argmax` sans `softmax` ?** La fonction exponentielle / `softmax` est strictement croissante : le maximum avant `softmax` est identique au maximum après `softmax`. On économise donc le calcul de `softmax` en décodage glouton (*greedy decoding*).

### 3. Byte-level BPE et `vocab.json`
- Le tokenizer de Qwen3 découpe les mots en sous-mots (**BPE — Byte Pair Encoding**) au niveau des octets.
- Dans `vocab.json`, les octets non imprimables ou spéciaux sont encodés par une bijection Unicode héritée de GPT-2 (`bytes_to_unicode`) : par exemple, l'espace `0x20` devient `Ġ` (`U+0120`) et `\n` devient `Ċ` (`U+010A`).
- Certains tokens peuvent représenter des octets UTF-8 incomplets (rejetés par `decode_vocab_token`), et beaucoup de tokens BPE **traversent les frontières JSON** : ex. `' "'`, `'",'`, `'"}}'`, `' "\\\\'`, `']}}'`.
- Les tokens ajoutés hors `vocab.json` (comme `<|im_end|>`, ID `>= 151643`) ne sont pas dans `id_to_text` : ils restent donc automatiquement masqués pendant la génération JSON.

### 4. Prompting natif Qwen3 (`<tools>`, `<think>`, `<tool_call>`)
- Qwen3 a été entraîné avec des balises XML spécifiques :
  - `<|im_start|>system ... <tools>...</tools> ... <|im_end|>` pour déclarer les fonctions.
  - `<|im_start|>user ... <|im_end|>` pour la requête utilisateur.
  - `<|im_start|>assistant\n<think>\n\n</think>\n\n<tool_call>\n{"name": "` : fermer tout de suite la balise `<think>` désactive le mode de raisonnement long de Qwen3 et force le modèle à démarrer directement dans l'appel de fonction JSON.

### 5. Machines à états (Automates / DFA) & Parseur à pile
- Plutôt que de ré-exécuter `json.loads()` sur tout le texte à chaque token candidat (trop lent), on maintient un **état incrémental** par type :
  - **Chaîne (`StringDecodeState`)** : bloque les caractères de contrôle `< 0x20`, valide les échappements JSON (`\"`, `\\`, `\/`, `\b`, `\f`, `\n`, `\r`, `\t`, `\uXXXX`) et ferme sur `"` suivi d'un préfixe du séparateur attendu (`","` ou `"}}"`).
  - **Nombre (`NumberDecodeState` + `step_number_char`)** : automate fini déterministe (DFA) conforme à RFC 8259 (bloque `05`, `2.`, et `.` / `e` quand `allow_float=False`).
  - **Littéral (`LiteralDecodeState`)** : restreint aux préfixes de `true`/`false` (`boolean`) ou `null`.
  - **Tableau (`ArrayDecodeState`)** : parseur JSON incrémental à pile (`containers`) gérant tableaux et objets imbriqués jusqu'à fermeture du `[` initial.

### 6. Optimisations de performance présentes dans le projet
1. **Pré-indexation dans `Vocabulary`** : évite d'itérer sur 151k tokens pour les nombres (~quelques centaines de `number_tokens`), booléens, ou structures.
2. **Masque booléen vectorisé + `fast_top_k` (`np.argpartition`)** : dans `_fast_string_pick`, on inspecte d'abord les `32` plus grands logits ; dès qu'un token valide s'y trouve (cas quasi systématique), on évite de construire le masque complet sur 151k éléments.
3. **Forçage déterministe des clés et noms uniques** :
   - Les noms de paramètres (`"a":`, `"b":`) et les accolades/virgules entre paramètres sont injectés directement par `encode` sans forward pass inutile.
   - Dans `_decode_function_name`, dès qu'un seul nom de fonction correspond au préfixe généré (`len(matches) == 1`), le reste du nom est complété directement.
4. **Imports paresseux (*lazy imports*)** : dans `src/__main__.py` et `Application.run()`, `Small_LLM_Model` (qui charge `transformers` et `torch`) n'est importé qu'après validation des chemins et chargement des entrées. Cela permet de réagir instantanément sur `--help` ou fichier manquant, et de capturer un `Ctrl+C` (`KeyboardInterrupt`) pendant l'import sans traceback.
5. **`.model_construct(...)` dans `decoder_state.py`** : évite de relancer la validation Pydantic à chaque test de token dans la boucle interne tout en gardant des objets `BaseModel`.

### 7. Point de vigilance pour l'évaluation (`_CachedLogits`)
- Dans [`src/decoder/constrained_decoder.py`](file:///Users/herizora/Development/42/CallMeMayBe/src/decoder/constrained_decoder.py#L30-L93), la classe `_CachedLogits` :
  - accède à l'attribut privé `model._model` (`getattr(model, "_model", None)`),
  - importe `torch` directement,
  - n'hérite pas de `pydantic.BaseModel`.
- Attention : la règle **IV.3.1** du sujet interdit les attributs/méthodes privés de `llm_sdk`, interdit `pytorch` (sauf en **Bonus** pour manipulation/batching de tenseurs avec `llm_sdk`), et impose `pydantic` pour toutes les classes. Prépare-toi à le justifier ou à basculer `use_kv_cache = False` si l'évaluateur est strict sur IV.3.1.

---

## Partie 2 — Architecture & rôle de chaque fichier et chaque fonction

```text
python -m src
  └─> src/__main__.py : main()
        ├─> Config.load_from_arg()            [src/infrastructure/config.py]
        └─> Application(config).run()         [src/application/runner.py]
              ├─> config.validate_paths()
              ├─> load_function_definitions() [src/infrastructure/input_loader.py]
              ├─> load_prompts()              [src/infrastructure/input_loader.py]
              ├─> Small_LLM_Model()           [llm_sdk]
              ├─> Vocabulary.from_vocab_file()[src/infrastructure/vocabulary.py]
              ├─> ConstrainedDecoder.decode_prompt() [src/decoder/constrained_decoder.py]
              │     ├─> _build_prompt()
              │     ├─> _decode_function_name()
              │     └─> _decode_parameter() -> String/Number/Literal/ArrayDecodeState [decoder_state.py]
              └─> save_results()              [src/infrastructure/input_loader.py]
```

---

### A. [`src/__main__.py`](file:///Users/herizora/Development/42/CallMeMayBe/src/__main__.py) — Point d'entrée CLI
- **`consolelog(index, result)`** : affiche joliment un `FunctionCallResult` sur `stdout` avec l'heure courante et son JSON indenté (`model_dump_json(indent=4)`).
- **`main(argv=None)`** :
  - Importe `Application` et `Config` à l'intérieur du `try:` pour attraper toute interruption (`KeyboardInterrupt` → code `130`) ou erreur (`FileNotFoundError`, `ValueError`, `OSError`, `RuntimeError`, `ImportError`, `Exception` → message `[ERROR] ...`, code `1`) sans afficher de traceback.
  - Mesure le temps total via `perf_counter()`, exécute `app.run()`, affiche chaque résultat avec `consolelog` puis le temps de décodage.

---

### B. [`src/application/runner.py`](file:///Users/herizora/Development/42/CallMeMayBe/src/application/runner.py) — Orchestration
- **`Application(BaseModel)`** :
  - **`run()`** :
    1. Vérifie que les fichiers d'entrée existent (`validate_paths`) et crée le dossier parent de sortie (`prepare_output`).
    2. Charge les fonctions (`load_function_definitions`) et les prompts (`load_prompts`).
    3. Si la liste de prompts est vide (`[]`), écrit `[]` dans le fichier de sortie et s'arrête sans charger le modèle.
    4. Importe `Small_LLM_Model` (lazy import), charge le modèle, construit `Vocabulary` depuis `model.get_path_to_vocab_file()`, instancie `ConstrainedDecoder`.
    5. Décode chaque prompt dans une boucle, sauvegarde via `save_results`, et retourne la liste des `FunctionCallResult`.

---

### C. [`src/infrastructure/config.py`](file:///Users/herizora/Development/42/CallMeMayBe/src/infrastructure/config.py) — Configuration CLI
- **`Config(BaseModel)`** (avec `extra="forbid"`) :
  - **`load_from_arg(cls, argv=None)`** : parse `--input`, `--output`, `--functions_definition` avec `argparse` et retourne une nouvelle instance `Config` validée.
  - **`validate_paths(self)`** : vérifie `is_file()` sur `self.input` et `self.functions_definition` ; lève `FileNotFoundError` si un fichier manque.
  - **`prepare_output(self)`** : crée les dossiers parents de `self.output` (`mkdir(parents=True, exist_ok=True)`).

---

### D. [`src/infrastructure/input_loader.py`](file:///Users/herizora/Development/42/CallMeMayBe/src/infrastructure/input_loader.py) — Lecture & écriture JSON
- **`load_json(path)`** : ouvre le fichier en UTF-8 avec un context manager (`with path.open(...)`) et décode le JSON ; convertit `json.JSONDecodeError` en `ValueError` explicite.
- **`load_prompts(path)`** : charge le JSON, vérifie que la racine est une liste (`list`), valide chaque entrée via `PromptItem.model_validate`.
- **`load_function_definitions(path)`** : charge le JSON, vérifie que la racine est une liste non vide, valide chaque entrée via `FunctionDefinition.model_validate`, et vérifie l'absence de noms de fonctions dupliqués.
- **`save_results(path, results)`** : crée le dossier parent si besoin, sérialise chaque `FunctionCallResult` via `.model_dump()`, et écrit le JSON formaté (`indent=2`, `ensure_ascii=False`) dans `path`.

---

### E. [`src/model/model.py`](file:///Users/herizora/Development/42/CallMeMayBe/src/model/model.py) — Modèles de données Pydantic
- **`ParameterType`** : `Literal["string", "number", "boolean", "integer", "array", "object"]`.
- **`PromptItem`** (`extra="forbid"`) : valide `{"prompt": str}`.
- **`ParameterDefinition`** (`extra="ignore"`) : valide `type: ParameterType` et `description: str = ""`.
- **`ReturnDefinition`** (`extra="ignore"`) : valide `type: ParameterType`.
- **`FunctionDefinition`** (`extra="forbid"`) : valide `name` (non vide), `description`, `parameters: dict[str, ParameterDefinition]`, `returns`.
- **`FunctionCallResult`** (`extra="forbid"`) : valide le format exact de sortie (`prompt`, `name`, `parameters`).

---

### F. [`src/infrastructure/vocabulary.py`](file:///Users/herizora/Development/42/CallMeMayBe/src/infrastructure/vocabulary.py) — Indexation du vocabulaire
- **`build_bytes_to_unicode()`** : génère la table GPT-2/Qwen (256 octets → caractères Unicode uniques).
- **`decode_vocab_token(raw_token, unicode_to_byte)`** : reconvertit une clé BPE de `vocab.json` en `str` UTF-8 (ou `None` si séquence d'octets UTF-8 invalide/incomplète).
- **`Vocabulary(BaseModel)`** :
  - **`from_vocab_file(cls, vocab_path)`** : charge `vocab.json`, décode chaque couple `(raw_token, token_id)` en `id_to_text`, puis délègue à `build_from_mapping`.
  - **`build_from_mapping(cls, id_to_text, max_vocab_id=None)`** : classe chaque token dans les listes/masques optimisés (`string_body_mask`, `special_string_tokens`, `number_tokens`, `boolean_tokens`, `null_tokens`, `json_structural_tokens`, `json_safe_tokens`).

---

### G. [`src/decoder/decoder_state.py`](file:///Users/herizora/Development/42/CallMeMayBe/src/decoder/decoder_state.py) — Automates de contrainte JSON
- **`step_number_char(phase, ch, allow_float)`** : transition sur 1 caractère dans la DFA des nombres JSON (`lead_ws`, `sign`, `zero`, `int_digits`, `dot`, `frac_digits`, `exp_sign`, `exp_sign_digits`, `exp_digits`).
- **`StringDecodeState.advance(token_text)`** : valide caractère par caractère l'ouverture (`"`), les caractères sûrs (`>= 0x20`), les échappements (`\"`, `\\`, `\uXXXX`, etc.) et la fermeture (`"` + préfixe de `remaining_suffix`). Retourne le nouvel état ou `None`.
- **`NumberDecodeState.advance(token_text)`** : applique `step_number_char` puis autorise la fermeture via `remaining_suffix` uniquement si la phase finale du nombre est dans `_NUMBER_ACCEPTING_PHASES`.
- **`LiteralDecodeState.advance(token_text)`** : avance sur les préfixes de `targets` (`("true", "false")` ou `("null",)`) puis ferme quand un littéral complet est suivi d'un préfixe de `remaining_suffix`.
- **`ArrayDecodeState.advance(token_text)`** : parseur JSON incrémental à pile (`containers` de `'['` et `'{'`) qui valide récursivement tout tableau JSON (éléments scalaires, chaînes échappées, sous-tableaux, objets) et ferme lorsque `containers` redevient vide et que la fin du token préfixe `remaining_suffix`.

---

### H. [`src/decoder/constrained_decoder.py`](file:///Users/herizora/Development/42/CallMeMayBe/src/decoder/constrained_decoder.py) — Moteur de décodage
- **`LLMClientProtocol`** : contrat de typage (`Protocol`) décrivant les méthodes publiques de `Small_LLM_Model`.
- **`_CachedLogits`** :
  - **`__init__(model)`** : inspecte `model._model` pour activer ou non le KV-cache.
  - **`logits(input_ids)`** : utilise `_cached_logits` si activé (avec fallback automatique sur `model.get_logits_from_input_ids` en cas d'exception).
  - **`_cached_logits(input_ids)`** : calcule le plus long préfixe commun déjà en cache (`common`), recadre `past_key_values` si besoin (`crop`), et n'exécute le forward pass que sur `input_ids[common:]`.
- **`ConstrainedDecoder(BaseModel)`** :
  - **`_encode_text(text)`** : appelle `model.encode(text)` et convertit en `list[int]`.
  - **`_build_prompt(user_prompt, functions)`** : construit le prompt complet Qwen3 (`<tools>` + consigne regex/valeurs + `<|im_start|>user` + `<think>\n\n</think>\n\n<tool_call>\n{"name": "`).
  - **`_pick_best_token(logits, valid_mask)`** : vérifie qu'au moins 1 token est valide, met les autres à `-np.inf`, retourne `int(np.argmax(masked))`.
  - **`_get_logits_array(input_ids)`** : récupère les logits en `np.float64` (via `_CachedLogits` si `use_kv_cache=True`, sinon via `model.get_logits_from_input_ids`).
  - **`_get_special_map()`** : met en cache `dict[tid, text]` des `special_string_tokens`.
  - **`_get_name_pool(fn_names)`** : met en cache les tokens ne contenant que des caractères autorisés dans les noms de fonctions + `", :`.
  - **`_decode_function_name(input_ids, functions)`** : contraint la génération aux préfixes de noms de fonctions (et court-circuite dès qu'il ne reste qu'un seul nom compatible). Retourne `(FunctionDefinition, texte_restant)`.
  - **`_fast_string_pick(logits, state)`** : teste rapidement les `fast_top_k = 32` meilleurs logits via `np.argpartition` lorsque la string est en mode corps (`in_body`).
  - **`_body_state(state, token_id)`** : construit directement le `StringDecodeState` suivant après ajout d'un token corps ordinaire.
  - **`_decode_string_value(input_ids, expected_suffix)`** : boucle jusqu'à `max_string_tokens` (128), utilise `_fast_string_pick` ou le masque complet, empêche d'ouvrir un `\` aux 2 derniers tokens, et retourne `(json.loads(...), remaining_suffix)`.
  - **`_decode_number_value(input_ids, expected_suffix, allow_float)`** : boucle sur `vocab.number_tokens` via `NumberDecodeState` (max 32 tokens) et convertit en `int` (`integer`) ou `float` (`number`).
  - **`_decode_literal_value(input_ids, expected_suffix, targets, token_pool)`** : boucle sur `boolean_tokens` ou `null_tokens` via `LiteralDecodeState` et parse avec `json.loads`.
  - **`_decode_array_value(input_ids, expected_suffix)`** : boucle sur `ArrayDecodeState` (max 256 tokens) avec phase `wind_down` sur les 6 derniers tokens pour refermer proprement tous les conteneurs ouverts.
  - **`_decode_parameter(input_ids, param_type, expected_suffix)`** : dispatche vers `_decode_string_value`, `_decode_number_value`, `_decode_literal_value`, ou `_decode_array_value`.
  - **`decode_prompt(user_prompt, functions)`** : enchaîne `_build_prompt` → `_decode_function_name` → boucle sur chaque paramètre (`key_prefix` + `_decode_parameter`) → retourne `FunctionCallResult`.

---

## Partie 3 — Modifications rapides possibles en live (Chapitre VIII)

| Demande de l'évaluateur | Où modifier | Quoi faire |
| :--- | :--- | :--- |
| Revenir 100 % sans méthode privée / sans `torch` | `constrained_decoder.py` (ligne 105) | Passer `use_kv_cache: bool = False` et retirer `_CachedLogits` |
| Retourner `int` quand un `number` n'a pas de décimale | `_decode_number_value` (lignes 453–456) | Tester `"." in state.num_str or "e" in state.num_str.lower()` |
| Utiliser un sampling avec température au lieu d'`argmax` | `_pick_best_token` (lignes 181–192) | Appliquer `softmax` sur les logits valides divisés par `T` puis `np.random.choice` |
| Accepter des clés supplémentaires dans `PromptItem` / `FunctionDefinition` | `src/model/model.py` (lignes 26, 51) | Remplacer `extra="forbid"` par `extra="ignore"` |
| Ajouter un argument CLI `--model` | `src/infrastructure/config.py` + `src/application/runner.py` | Ajouter `model_name` dans `Config` et passer `Small_LLM_Model(model_name=...)` |
