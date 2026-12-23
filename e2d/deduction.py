"""Program-written multi-hop deduction problems (after arXiv 2612.04365, "Spinning Straw into Gold"): correct by
construction, no world knowledge. A theory is a set of facts "<Name> is (not) <attr>." and rules
"If someone is A [and B] then they are (not) C."; forward chaining gives every derivable literal and its depth.
Question: "<Name> is (not) <attr>." The answer is True if the literal is derivable, False if its negation is derivable, and Unknown otherwise (open world),
the ProofWriter answer convention. Items use the evaluation's multiple-choice template:
  (theory + question prompt, [" True", " False", " Unknown"], gold)
  python -c "from e2d.deduction import make; print(make(3, seed=0)[0])" """
import random

NAMES = ["Zorvan", "Kelim", "Tasra", "Obrin", "Mira", "Quill", "Fenna", "Dace", "Lomir", "Vexa", "Pell", "Ruun"]
ATTRS = ["blick", "wem", "torvish", "plen", "gask", "murn", "sefty", "drool", "kibbit", "yarn", "vosh", "lunt", "frim",
         "zell", "quorb", "hask", "nimp", "toff"]
# held-out vocabulary (never used in training items): evaluation of length/vocabulary generalisation
NAMES_X = ["Arlo", "Bexley", "Corin", "Dunya", "Esker", "Fable"]
ATTRS_X = ["glim", "parsh", "wendle", "crov", "ilth", "mobb", "snee", "trask", "ulvy", "brisk"]


def _lit(name, attr, pos): return f"{name} is {'' if pos else 'not '}{attr}."


def theory(rng, depth, names, attrs, n_names=3, n_attr=8, n_rules=6):
    n_attr = min(len(attrs), max(n_attr, depth + 2)); ns = rng.sample(names, n_names); at = rng.sample(attrs, n_attr)
    # a guaranteed chain of `depth` rules for one entity: a0 implies a1, ..., a_(depth-1) implies a_depth
    chain = rng.sample(at, min(depth + 1, len(at))); who = ns[0]
    facts = {(who, chain[0], True)}; rules = []
    for i in range(len(chain) - 1):
        prem = [(chain[i], True)]
        if rng.random() < 0.3 and i > 0: prem.append((chain[i - 1], True))
        rules.append((prem, (chain[i + 1], rng.random() < 0.8)))
    for _ in range(n_rules):   # distractor rules and facts
        a1, a2 = rng.sample(at, 2); rules.append(([(a1, True)], (a2, rng.random() < 0.7)))
    for _ in range(n_names + 1): facts.add((rng.choice(ns), rng.choice(at), rng.random() < 0.8))
    return ns, at, facts, rules, who, chain


def closure(facts, rules, names):
    """Forward chaining. Returns a map from each derivable literal to the depth at which it is first derived (facts have depth 0)."""
    known = {f: 0 for f in facts}; changed = True
    while changed:
        changed = False
        for prem, (c, pos) in rules:
            for n in names:
                ds = [known.get((n, a, p)) for a, p in prem]
                if all(d is not None for d in ds) and (n, c, pos) not in known and (n, c, not pos) not in known:
                    known[(n, c, pos)] = 1 + max(ds); changed = True
    return known


def render(facts, rules, rng):
    lines = [_lit(*f) for f in facts]
    for prem, (c, pos) in rules:
        body = " and ".join(f"{'' if p else 'not '}{a}" for a, p in prem)
        lines.append(f"If someone is {body} then they are {'' if pos else 'not '}{c}.")
    rng.shuffle(lines); return " ".join(lines)


def prompt(th, q): return f"{th}\nQuestion: Is the statement \"{q}\" true, false, or unknown?\nAnswer:"


OPTS = [" True", " False", " Unknown"]


def make(n, seed=0, depths=(0, 1, 2, 3, 4, 5), heldout=False):
    """n items, answers balanced over True / False / Unknown, depths cycled."""
    rng = random.Random(seed); names, attrs = (NAMES_X, ATTRS_X) if heldout else (NAMES, ATTRS); out = []
    while len(out) < n:
        d = depths[len(out) % len(depths)]; want = len(out) % 3
        ns, at, facts, rules, who, chain = theory(rng, d, names, attrs)
        K = closure(facts, rules, ns)
        if want == 0:   # True at depth d where possible
            cand = [k for k, v in K.items() if v == d] or [k for k, v in K.items() if v >= min(d, 1)]
            if not cand: continue
            n_, a_, p_ = rng.choice(cand); q = _lit(n_, a_, p_)
        elif want == 1:  # False: the negation is derivable
            cand = [k for k, v in K.items() if v == d] or list(K)
            n_, a_, p_ = rng.choice(cand); q = _lit(n_, a_, not p_)
        else:            # Unknown: neither the literal nor its negation is derivable
            free = [(n_, a_) for n_ in ns for a_ in at if (n_, a_, True) not in K and (n_, a_, False) not in K]
            if not free: continue
            n_, a_ = rng.choice(free); q = _lit(n_, a_, rng.random() < 0.6)
        out.append((prompt(render(facts, rules, rng), q), OPTS, want))
    return out
