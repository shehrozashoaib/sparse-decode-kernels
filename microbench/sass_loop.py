#!/usr/bin/env python3
"""Per-kernel opcode histogram of the hottest loop body in a cuobjdump -sass dump.
The loop body = instructions between the target of the backward BRA with the widest span and that BRA."""
import re, sys, collections
txt = open(sys.argv[1]).read()
for f in re.split(r'\n\s+Function : ', txt)[1:]:
    name = f.split('\n')[0].strip()
    ins = re.findall(r'/\*([0-9a-f]{4,})\*/\s+((?:@!?U?P\d\s+)?[A-Z][A-Z0-9_.]*)[^;]*;', f)
    ins = [(int(a, 16), op.split()[-1]) for a, op in ins]
    bras = re.findall(r'/\*([0-9a-f]{4,})\*/\s+(?:@!?U?P\d\s+)?BRA\s+(?:`\(.*?\)|0x([0-9a-f]+))', f)
    best = None
    for a, tgt in bras:
        a = int(a, 16)
        if not tgt: continue
        t = int(tgt, 16)
        if t < a and (best is None or a - t > best[0] - best[1]): best = (a, t)
    if not best: print(f'{name}: no loop'); continue
    body = [op for a, op in ins if best[1] <= a <= best[0]]
    c = collections.Counter(op.split('.')[0] for op in body)
    short = re.sub(r'^_Z\d+', '', name).split('P')[0]
    print(f'{short:16s} body {len(body):4d}: ' + ', '.join(f'{k}:{v}' for k, v in c.most_common(8)))
