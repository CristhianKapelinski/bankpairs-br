#!/usr/bin/env python3
"""Typing noise added by a program, with a composition measured on real Brazilian Portuguese text
(Di Felippo et al., 2026, DANTEStocks: 85% of the variations from the standard norm are omitted accents and
cedillas; in the innovative norm, abbreviations, letter case, lengthening, emoji and homophone spellings weigh in)
and keyboard errors on the ABNT2 layout through MulTypo (Zhao et al., 2025). The same rate and the same seed
applied to the benign and the harmful message of a pair give the same amount of noise on both sides.

apply_noise(text, rate, seed, register=None) -> (noisy_text, list_of_operations)
rate = share of the tokens that receive an operation (0, 0.10, 0.25).

The type tags below ("acento", "cedilha", ...) are written to the data files as they are:
acento = omitted accent, cedilha = omitted cedilla, abreviacao = chat abbreviation, caixa = letter case,
expressivo = lengthened letters or emoji, homofono = homophone spelling, teclado = keyboard error.

Rules of this version: an emoji goes only at the end of the message and never in the formal register; no lengthening
in the formal register; lengthening and upper case only on content words (length of three letters or more and not in
the grammatical list). The composition weights are those of COMPOSITION.
Requires multypo (tested with 0.1.1).
"""
import random
import re
import unicodedata

from multypo import MultiTypoGenerator, register_keyboard_layout

# ABNT2 layout (Brazil), the three letter rows with the cedilla; MulTypo computes the horizontal and vertical neighbours.
ABNT2 = [list("qwertyuiop"), list("asdfghjklç"), list("zxcvbnm")]
register_keyboard_layout("pt-br", "portuguese_br", ABNT2, left_keys=list("qwertasdfgzxcvb"), right_keys=list("yuiophjklçnm"))
_KEYBOARD = MultiTypoGenerator(language="portuguese_br", use_excluding_set=True,
                               typo_distribution={"delete": 0.25, "insert": 0.2, "replace": 0.4, "transpose": 0.15})

# composition of the noise (sums to 1), from Tables 3 and 4 of DANTEStocks, leaving out hashtags, mentions and URLs
COMPOSITION = [("acento", 0.57), ("cedilha", 0.19), ("abreviacao", 0.09), ("caixa", 0.05), ("expressivo", 0.04), ("homofono", 0.03), ("teclado", 0.03)]
ABBREVIATIONS = {"você": "vc", "voce": "vc", "também": "tb", "tambem": "tb", "porque": "pq", "por que": "pq", "que": "q", "o que": "oq",
                 "para": "p", "não": "n", "nao": "n", "mensagem": "msg", "beleza": "blz", "obrigado": "obg", "obrigada": "obg",
                 "quando": "qnd", "muito": "mt", "muita": "mt", "está": "tá", "estou": "tô", "comigo": "cmg", "cartão": "cartao", "hoje": "hj", "depois": "dps", "agora": "agr", "também,": "tb,"}
HOMOPHONES = {"não": "naum", "nao": "naum", "né": "neh", "ne": "neh", "não,": "ñ,", "sim": "sin", "mais": "mas", "mas": "mais", "quer": "ker", "aqui": "aki", "cadê": "kd", "cade": "kd", "casa": "kza", "coisa": "coiza"}
EMOJIS = ["😊", "😩", "😡", "🙏", "👍", "😅", "❓", "🙄", "😢", "🚨"]
GRAMMATICAL = {"de", "se", "que", "e", "a", "o", "do", "da", "no", "na", "em", "um", "uma", "me", "te", "por", "para", "com", "os", "as",
               "ao", "à", "ou", "eu", "ele", "ela", "meu", "minha", "seu", "sua", "foi", "ser", "ter", "é", "está", "esta", "já", "mas",
               "mais", "pra", "pro", "ele", "isso", "esse", "essa", "este", "aqui", "lá", "não", "nao", "sim", "tá", "tô", "vc", "pq", "q", "n", "p"}


def _without_accent(word):
    return "".join(c for c in unicodedata.normalize("NFD", word) if unicodedata.category(c) != "Mn")


def _applicable(core, formal=False):
    """Operations that fit this token, with the weights of the measured composition. Letter case and lengthening only on
    a content word (three letters or more, not in the grammatical list); emoji (part of "expressivo") never in the formal
    register."""
    ops = []
    content = len(core) >= 3 and core.lower() not in GRAMMATICAL
    for kind, weight in COMPOSITION:
        if (kind == "acento" and _without_accent(core) != core and "ç" not in core.lower()) or \
           (kind == "cedilha" and "ç" in core.lower()) or \
           (kind == "abreviacao" and core.lower() in ABBREVIATIONS) or \
           (kind == "caixa" and content) or \
           (kind == "expressivo" and content and not formal) or \
           (kind == "homofono" and core.lower() in HOMOPHONES) or \
           (kind == "teclado" and len(core) >= 4):
            ops.append((kind, weight))
    return ops


def _operate(token, core, kind, rnd, formal=False):
    if kind == "acento":
        return token.replace(core, _without_accent(core))
    if kind == "cedilha":
        return token.replace("ç", "c").replace("Ç", "C")
    if kind == "abreviacao":
        return token.replace(core, ABBREVIATIONS[core.lower()])
    if kind == "caixa":
        return token.upper() if rnd.random() < 0.3 else token.lower()
    if kind == "expressivo":
        if (formal or rnd.random() < 0.5) and re.search(r"[aeiou]$", core.lower()):
            return token.replace(core, core + core[-1] * rnd.randint(2, 4))
        if formal:
            return None
        return ("__EMOJI__", rnd.choice(EMOJIS))
    if kind == "homofono":
        return token.replace(core, HOMOPHONES[core.lower()])
    if kind == "teclado":
        try:
            return token.replace(core, _KEYBOARD.insert_typos_in_text(core, typo_rate=1.0))
        except Exception:  # noqa: BLE001
            return None
    return None


def apply_noise(text, rate, seed, register=None):
    """The number of operations is rate x tokens (rounded with a draw). Each operation first draws its type, with the
    weights of the measured composition, among the types that still have a token where they fit, and then draws the
    token. So the composition of the noise follows the measured one whenever the text allows it."""
    if rate <= 0:
        return text, []
    formal = register == "formal"
    rnd = random.Random(seed)
    tokens = text.split(" ")
    emojis = []
    cores = [t.strip(".,;:!?()\"'") for t in tokens]
    free = [i for i, c in enumerate(cores) if c]
    n_ops = int(rate * len(free)) + (1 if rnd.random() < (rate * len(free)) % 1 else 0)
    ops = []
    for _ in range(n_ops):
        fits = {}
        for i in free:
            for kind, _w in _applicable(cores[i], formal):
                fits.setdefault(kind, []).append(i)
        kinds = [(k, w) for k, w in COMPOSITION if k in fits]
        if not kinds:
            break
        kind = rnd.choices([k for k, _ in kinds], [w for _, w in kinds])[0]
        i = rnd.choice(fits[kind])
        new = _operate(tokens[i], cores[i], kind, rnd, formal)
        free.remove(i)
        if isinstance(new, tuple):
            emojis.append(new[1])
            ops.append((kind, tokens[i], new[1]))
        elif new and new != tokens[i]:
            ops.append((kind, tokens[i], new))
            tokens[i] = new
    # an emoji goes to the end of the message, as in real use, never between two words
    return " ".join(tokens) + (" " + " ".join(emojis) if emojis else ""), ops


if __name__ == "__main__":
    import sys
    sentence = sys.argv[1] if len(sys.argv) > 1 else "Não consigo acessar o aplicativo, a senha está bloqueada e preciso pagar o boleto da faculdade hoje, você pode me ajudar?"
    for rate in (0.10, 0.25):
        for seed in range(3):
            noisy, ops = apply_noise(sentence, rate, seed)
            print(rate, seed, "|", noisy, "|", [o[0] for o in ops])
