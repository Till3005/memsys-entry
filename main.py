import json
import os
import re
from collections import Counter
from math import log

T = 1.2
T_STRONG = 2.2
K1 = 1.2
B = 0.75
WH = {"what", "how", "which", "when", "where"}
DOMAIN_TYPES = {"fact", "preference", "knowledge", "event", "plan", "goal", "profile", "opinion"}
WORD_RE = re.compile(r"[a-z0-9]+")


def toks(text):
    return [w for w in WORD_RE.findall(text.lower()) if len(w) >= 2]


def levenshtein(a, b):
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    if abs(la - lb) > 2:
        return 3
    prev = list(range(lb + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[lb]


def attrs_of(ev):
    a = ev.get("attributes")
    return a if isinstance(a, dict) else {}


def str_list(v):
    if isinstance(v, str):
        return [v]
    if isinstance(v, list):
        return [x for x in v if isinstance(x, str)]
    return []


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def fuzzy_weight(qtok, target):
    if qtok == target:
        return 1.0
    lq, lt = len(qtok), len(target)
    if lq >= 4 and lt >= 4:
        if qtok in target or target in qtok:
            return 0.7
    if lq >= 5:
        max_dist = 1 if lq < 8 else 2
        if levenshtein(qtok, target) <= max_dist:
            return 0.5
    return 0.0


def build(ev):
    a = attrs_of(ev)
    content = ev.get("content")
    if not isinstance(content, str):
        content = "" if content is None else str(content)
    etoks = toks(content)
    sc = a.get("scope")
    if isinstance(sc, str):
        scope = [sc]
    elif isinstance(sc, list):
        scope = sc
    else:
        scope = []
    sup = a.get("superseded_by")
    sup = str_list(sup) if sup else []
    alias_tokens = toks(" ".join(str_list(a.get("aliases")) + str_list(a.get("canonical_name"))))
    return {
        "id": ev.get("id"),
        "owner": ev.get("owner"),
        "seq": num(ev.get("sequence")),
        "type": a.get("type") if isinstance(a.get("type"), str) else "",
        "cl": content.lower(),
        "toks": etoks,
        "tset": set(etoks),
        "tf": Counter(etoks),
        "alias": set(alias_tokens),
        "alias_list": alias_tokens,
        "scope": scope,
        "str_scope": {x for x in scope if isinstance(x, str)},
        "sup": sup,
        "ghost": bool(sup),
    }


def excluded(r, user, rscope):
    if r["owner"] != user:
        return True
    if r["ghost"]:
        return True
    ep = r["_epi"]
    if ep in ("superseded", "archived"):
        return True
    if r["_resolved"]:
        return True
    if r["type"] == "open_question":
        return True
    if r["_pinned"]:
        return True
    sc = r["scope"]
    if sc and all(x == "user:universal" for x in sc):
        return True
    if r["str_scope"] and rscope and not (r["str_scope"] & rscope):
        return True
    return False


def run(data):
    events = data.get("events")
    if not isinstance(events, list):
        events = []
    req = data.get("request")
    if not isinstance(req, dict):
        req = {}
    user = req.get("user")
    rscope = set(str_list(req.get("scope")))
    query = req.get("query")
    if not isinstance(query, str):
        query = ""
    qtoks = toks(query)
    qset = set(qtoks)
    if not query.strip():
        return []

    recs = []
    for ev in events:
        if not isinstance(ev, dict):
            continue
        a = attrs_of(ev)
        r = build(ev)
        r["_epi"] = a.get("epistemic_status")
        r["_resolved"] = a.get("resolved_at") is not None
        r["_pinned"] = bool(a.get("pinned"))
        recs.append(r)

    n_events = len(recs)
    if n_events == 0:
        return []
    maxseq = max(r["seq"] for r in recs)
    avgdl = sum(len(r["toks"]) for r in recs) / n_events or 1.0
    df = Counter()
    for r in recs:
        ts = r["tset"]
        for t in qset:
            if t in ts:
                df[t] += 1

    def score(r):
        s = 0.0
        alias_matched = set()
        phrase_matched = False
        if qset:
            norm = K1 * (1.0 - B + B * len(r["toks"]) / avgdl)
            bm = 0.0
            tf = r["tf"]
            for t in qset:
                f = tf.get(t, 0)
                if f:
                    d = df[t]
                    idf = log(1.0 + (n_events - d + 0.5) / (d + 0.5))
                    bm += idf * f * (K1 + 1.0) / (f + norm)

            content_tokens = r["tset"]
            alias_tokens = r["alias"]
            alias_list = r["alias_list"]

            cov_weight = 0.0
            alias_bonus = 0.0
            for qt in qset:
                best_w = 0.0
                exact = False
                if qt in content_tokens or qt in alias_tokens:
                    best_w = 1.0
                    exact = qt in alias_tokens
                else:
                    for at in alias_list:
                        w = fuzzy_weight(qt, at)
                        if w > best_w:
                            best_w = w
                    if best_w == 0.0:
                        for ct in content_tokens:
                            w = fuzzy_weight(qt, ct)
                            if w > best_w:
                                best_w = w
                cov_weight += best_w
                if exact:
                    alias_matched.add(qt)
                if best_w > 0.0:
                    if best_w == 1.0 and qt in alias_tokens:
                        alias_bonus += 2.5
                    elif best_w >= 0.7:
                        alias_bonus += 1.5
                    elif best_w >= 0.5:
                        alias_bonus += 1.0
            cov = cov_weight / len(qset)
            s += bm * (0.5 + cov)
            s += 0.5 * len(alias_matched)
            s += alias_bonus

            cl = r["cl"]
            for n in (2, 3, 4):
                if any(" ".join(qtoks[i:i + n]) in cl for i in range(len(qtoks) - n + 1)):
                    phrase_matched = True
                    s += 1.0
                    break
        if maxseq > 0:
            s += 0.15 * (r["seq"] / maxseq)
        if qtoks and qtoks[0] in WH and r["type"] in DOMAIN_TYPES:
            s += 0.1
        r["alias_matched"] = alias_matched
        r["phrase_matched"] = phrase_matched
        return s

    cands = []
    ghosts = []
    for r in recs:
        if excluded(r, user, rscope):
            if r["ghost"]:
                ghosts.append(r)
            continue
        r["score"] = score(r)
        cands.append(r)

    by_id = {}
    for r in cands:
        if r["id"] is not None:
            by_id.setdefault(r["id"], r)
    for g in ghosts:
        if score(g) >= T:
            for sid in g["sup"]:
                c = by_id.get(sid)
                if c is not None:
                    c["score"] += 0.3

    cands.sort(key=lambda r: (-r["score"], -r["seq"]))
    if not cands:
        return []
    top = cands[0]
    if top["score"] < T or (top["score"] < T_STRONG and not top["alias_matched"] and not top["phrase_matched"]):
        return []
    return [r["id"] for r in cands[:10]]


def main():
    try:
        names = sorted(n for n in os.listdir("/input") if n.endswith(".in"))
    except OSError:
        return
    if not names:
        return
    name = names[0]
    try:
        with open(os.path.join("/input", name), encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return
    out = run(data) if isinstance(data, dict) else []
    if not isinstance(out, list):
        out = []
    try:
        os.makedirs("/output", exist_ok=True)
        with open(os.path.join("/output", name[:-3] + ".out"), "w", encoding="utf-8") as f:
            json.dump(out, f)
    except OSError:
        pass


if __name__ == "__main__":
    main()
