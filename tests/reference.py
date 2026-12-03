"""The translations of transformers for the six pairs of model-multilingual-translator, for the comparison of the marian
package (telvax/telvax#399): `python reference.py <models dir> > transformers.txt`.

The 50 English sentences of sentences.txt go through en-es, en-fr and en-de; their Spanish, French and German
translations are the sources of es-en, fr-en and de-en. Each line is `pair<TAB>source<TAB>translation`.
"""
import sys
from transformers import MarianMTModel, MarianTokenizer

english = [l.strip() for l in open("sentences.txt") if l.strip()]


def run(pair, texts):
    name = f"Helsinki-NLP/opus-mt-{pair}"
    tok, model = MarianTokenizer.from_pretrained(name), MarianMTModel.from_pretrained(name)
    out = []
    for t in texts:
        ids = model.generate(**tok(t, return_tensors="pt", truncation=True))
        out.append(tok.decode(ids[0], skip_special_tokens=True))
    return out


for lang in ["es", "fr", "de"]:
    there = run(f"en-{lang}", english)
    back = run(f"{lang}-en", there)
    for src, dst in zip(english, there):
        print(f"en-{lang}\t{src}\t{dst}")
    for src, dst in zip(there, back):
        print(f"{lang}-en\t{src}\t{dst}")
