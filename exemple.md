# Exemple de flux : `"What is sum of 40 and 42"`

## 1. Entrée & Vocabulaire
```text
prompt      = "What is sum of 40 and 42"
vocab.json  -> 150 195 tokens valides (number_tokens: 248, special_string_tokens: 1 226, ...)
```

## 2. Prompt formaté + Tokenization (`encode`)
```text
<|im_start|>system ... <tools>[5 fonctions]</tools> ... <|im_start|>user
What is sum of 40 and 42<|im_end|>
<|im_start|>assistant
<think>

</think>

<tool_call>
{"name": "
```
```text
input_ids (487 tokens) = [151644, 8948, 198, 2, 13852, 271, ..., 198, 4913, 606, 788, 330]
                                                                    '{'  'name' '":' ' "'
```

---

## 3. Génération étape par étape (logits → masque `-inf` → `argmax`)

### Étape 1 — Choisir la fonction (`_decode_function_name`)
```text
[151644, ..., 330] ──> LLM ──> logits[151936] ──> masque (2 valides)
  'fn'  (8822) : 43.76   <-- argmax
  'f'   (69)   : 20.21
  autres       : -inf
=> token choisi: 8822 ('fn')
=> généré: {"name": "fn
```

### Étape 2 — Continuer le nom
```text
[..., 8822] ──> LLM ──> masque (16 valides)
  '_add' (2891)  : 36.51  <-- argmax
  '_sub' (5228)  : 23.64
  '_ad'  (10027) : 21.86
  autres         : -inf
=> token choisi: 2891 ('_add')
=> généré: {"name": "fn_add
```

### Raccourci — 1 seule fonction correspond (`fn_add_numbers`)
```text
matches = ["fn_add_numbers"] (len == 1) -> pas d'appel LLM
encode('_numbers"')               -> [32964, 1]
encode(', "arguments": {"a":')    -> [11, 330, 16370, 788, 5212, 56693, 788]
=> généré: {"name": "fn_add_numbers", "arguments": {"a":
```

---

### Étapes 3 à 6 — Valeur de `"a"` (`NumberDecodeState`, `allow_float=True`, suffixe `,`)

```text
Step 3 [lead_ws]: valid=98
  ' ' (220) : 33.00 <-- | '4' (19) : 23.42 | ' "' (330) : -inf
=> +220 (' ') -> {"name": "fn_add_numbers", "arguments": {"a": 

Step 4 [lead_ws -> int_digits]: valid=98
  '4' (19) : 41.34 <-- | '3' (18) : 25.13 | '5' (20) : 24.60
=> +19 ('4') -> ... "a": 4

Step 5 [int_digits]: valid=14
  '0' (15) : 37.36 <-- | '2' (17) : 23.74 | '4' (19) : 21.33
=> +15 ('0') -> ... "a": 40

Step 6 [int_digits -> closed]: valid=14
  ',' (11) : 33.14 <-- | '.' (13) : 14.86 | '0' (15) : 12.35
=> +11 (',') -> a = 40.0
```

### Injection clé `"b":`
```text
encode(' "b":') -> [330, 65, 788]
=> généré: {"name": "fn_add_numbers", "arguments": {"a": 40, "b":
```

---

### Étapes 7 à 10 — Valeur de `"b"` (`NumberDecodeState`, `allow_float=True`, suffixe `}}`)

```text
Step 7 [lead_ws]: valid=98
  ' ' (220) : 37.09 <-- | '4' (19) : 21.75 | ' -' (481) : 13.43
=> +220 (' ') -> ... "b": 

Step 8 [lead_ws -> int_digits]: valid=98
  '4' (19) : 38.82 <-- | '3' (18) : 22.57 | '5' (20) : 22.06
=> +19 ('4') -> ... "b": 4

Step 9 [int_digits]: valid=15
  '2' (17) : 41.10 <-- | '3' (18) : 23.10 | '1' (16) : 23.03
=> +17 ('2') -> ... "b": 42

Step 10 [int_digits -> closed]: valid=15
  '}}' (3417) : 20.81 <-- | '}' (92) : 13.40 | '}}\n' (11248) : -inf
=> +3417 ('}}') -> b = 42.0
```

---

## 4. Sortie JSON finale (`FunctionCallResult` → `save_results`)
```json
{
  "prompt": "What is sum of 40 and 42",
  "name": "fn_add_numbers",
  "parameters": {
    "a": 40.0,
    "b": 42.0
  }
}
```
