def lemma_tokens(text: str):
    out = []
    for t in TOKEN_RE.findall(text):
        t = t.lower()
        if len(t) <= 1:
            continue
        p = _morph.parse(t)[0]
        if p.tag.POS in STOP_POS:
            continue
        out.append(p.normal_form)
    return out
