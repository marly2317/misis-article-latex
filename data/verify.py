"""Проверка разметки и расчёт доли успешных запросов по суперсемействам."""
from pathlib import Path
from collections import Counter, defaultdict
from statistics import mean
import csv

with Path(__file__).with_name('outcomes.csv').open() as source:
    rows = list(csv.DictReader(source))
assert len(rows) == len({r['case'] for r in rows}) == 643
groups = defaultdict(list)
for r in rows:
    groups[r['group']].append(r)
    pairs = [(r['P'+s], r['L'+s]) for s in ('17','42','73')]
    gain = ('0','1') in pairs
    loss = ('1','0') in pairs
    assert r['pattern'] == ('mixed' if gain and loss else 'gain' if gain else 'loss' if loss else 'same')
assert len(groups) == 288
print(Counter(r['pattern'] for r in rows))
scores = {}
for key in 'BEPL':
    cols = [c for c in rows[0] if c.startswith(key)]
    assert all(r[c] in {'0','1'} for r in rows for c in cols)
    scores[key] = mean(mean(int(r[c]) for r in g for c in cols) for g in groups.values())
    print(key, round(100*scores[key], 4))
for a,b in [('P','E'),('L','P'),('L','E'),('L','B')]:
    print(a,b,round(100*(scores[a]/scores[b]-1), 3))
