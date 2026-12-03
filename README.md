# marian

Translation with MarianMT models (`Helsinki-NLP/opus-mt-*`) for [Telvax](https://github.com/telvax/telvax), on
`std.onnx` and `std.tokenize`. It needs the `telvax-onnx` build.

```sh
optimum-cli export onnx --model Helsinki-NLP/opus-mt-en-es --task text2text-generation-with-past models/en-es
```

```telvax
from marian import load, Translator
from translate import translate

fn main() -> Result[Text, Text]:
    let t = load("models/en-es")?
    translate(t, "The weather is beautiful today.")
```

The package downloads nothing: the application says where the exported folder is. `load` reads
`encoder_model.onnx`, `decoder_model.onnx`, `decoder_with_past_model.onnx`, `source.spm`, `target.spm`, `vocab.json`
and `generation_config.json`. Generation is the beam search of `transformers`' `generate` with the values of the
model's `generation_config.json` and the decoder's key-value cache; inputs longer than the model's maximum are cut.

## Checked against transformers

`tests/reference.py` writes the translations of `transformers` and `tests/compare.tvx` counts the identical ones:
**en-es: 50/50 sentences identical** (model exported by Optimum, CPU).

```sh
python tests/reference.py > transformers.txt
telvax run src/<copy of tests/compare.tvx> main <dir with opus-mt-<pair> folders> transformers.txt
```
