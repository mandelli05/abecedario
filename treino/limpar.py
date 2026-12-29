"""Tira as fontes que não dá pra ler e separa as que ficam de fora do treino.

Divide as fontes em duas metades. O leitor treina numa e lê a outra, depois troca.
A fonte em que ele acerta menos de 70% das letras, sem nunca ter visto, sai.
Das que ficam, 8% das famílias vão para a prova e não entram no treino.
"""
import json, time, numpy as np
from comum import DADOS
import leitor

d = np.load(DADOS / 'bruto.npz'); meta = json.load(open(DADOS / 'bruto.json'))
X = np.unpackbits(d['x'], axis=1).reshape(-1, 32, 32); cls = d['cls']; fon = d['fonte']
rng = np.random.default_rng(11)
familias = sorted({m['id'] for m in meta}); rng.shuffle(familias)
metade = {f: i % 2 for i, f in enumerate(familias)}; lado = np.array([metade[meta[k]['id']] for k in fon])
certo = np.zeros(len(X), bool); t0 = time.time()
for a in (0, 1):
    p = leitor.treinar(X[lado == a], cls[lado == a], 900, semente=a)
    certo[lado != a] = leitor.ler(p, X[lado != a]) == cls[lado != a]
    print('metade', a, 'acerto na outra', certo[lado != a].mean().round(4), round(time.time() - t0), 's', flush=True)
nota = np.array([certo[fon == k].mean() for k in range(len(meta))])
fica = nota >= 0.70
print('estilos', len(meta), 'ficam', int(fica.sum()), 'saem', int((~fica).sum()), 'nota mediana', np.median(nota).round(3))
bons = sorted({meta[k]['id'] for k in range(len(meta)) if fica[k]}); rng.shuffle(bons)
prova = set(bons[:round(0.08 * len(bons))])
novo = {}; estilos = []
for k in range(len(meta)):
    if fica[k]:
        novo[k] = len(estilos); estilos.append(dict(meta[k], nota=round(float(nota[k]), 3), prova=meta[k]['id'] in prova))
guarda = np.array([k in novo for k in fon])
np.savez_compressed(DADOS / 'letras.npz', x=d['x'][guarda], cls=cls[guarda], estilo=np.array([novo[k] for k in fon[guarda]], np.uint16))
json.dump(estilos, open(DADOS / 'estilos.json', 'w'))
json.dump([dict(meta[k], nota=round(float(nota[k]), 3)) for k in range(len(meta)) if not fica[k]], open(DADOS / 'fora.json', 'w'))
print('letras', int(guarda.sum()), 'estilos de treino', sum(not e['prova'] for e in estilos), 'estilos de prova', sum(e['prova'] for e in estilos))
