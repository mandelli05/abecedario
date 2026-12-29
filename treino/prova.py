"""A prova: as letras inventadas dão pra ler? E são novas ou cópia das fontes do treino?

    ABC_DADOS=pasta python treino/prova.py

Usa os pesos como o navegador vê (já arredondados) e o mesmo jeito de bordar da página.
1. O leitor confere cada letra bordada. A que ele não reconhece é bordada de novo, até 3 vezes.
2. Um juiz, que é outro leitor treinado à parte e não participa dessa escolha, lê o resultado final.
3. Para cada letra bordada, procura a letra mais parecida do treino e conta em quantos pontos elas diferem.
"""
import json, pickle, time, numpy as np
from pathlib import Path
from comum import DADOS, CHARS
import leitor, amostrar

RAIZ = Path(__file__).resolve().parent.parent
cfg = json.load(open(RAIZ / 'modelo' / 'modelo.json'))['amostra']
d = np.load(DADOS / 'letras.npz'); estilos = json.load(open(DADOS / 'estilos.json'))
X = np.unpackbits(d['x'], axis=1).reshape(-1, 32, 32); cls = d['cls']; est = d['estilo']
de_fora = np.array([e['prova'] for e in estilos]); fora = de_fora[est]
r = pickle.load(open(DADOS / 'treino' / 'arredondado.pkl', 'rb')); p, L = r['p'], r['L']
_, m, C, e = amostrar.carregar()
arq = DADOS / 'treino' / 'juiz.pkl'
if arq.exists(): J = pickle.load(open(arq, 'rb'))
else:
    J = leitor.treinar(X[~fora], cls[~fora], 1500, semente=41); pickle.dump(J, open(arq, 'wb'))
treino_bits = X[~fora].reshape(-1, 1024).astype(np.float32); treino_cls = cls[~fora]


def mais_parecida(letras, classes):
    saida = np.zeros(len(letras), np.int32); a = letras.reshape(len(letras), -1).astype(np.float32)
    for c in np.unique(classes):
        i = np.where(classes == c)[0]; t = treino_bits[treino_cls == c]
        saida[i] = (a[i].sum(1)[:, None] + t.sum(1)[None, :] - 2 * a[i] @ t.T).min(axis=1)
    return saida


N = 60; rng = np.random.default_rng(2027); idx = np.tile(np.arange(len(CHARS)), N)
z = np.repeat(np.stack([m + cfg['tau'] * (C @ rng.standard_normal(C.shape[0])) for _ in range(N)]), len(CHARS), axis=0)
borda = lambda quais, semente: amostrar.limpa(np.concatenate([amostrar.bordar(p, idx[quais][i:i + 480], z[quais][i:i + 480], semente=semente + i, passos=cfg['passos'], calor=cfg['calor'], vies=cfg['vies']) for i in range(0, len(quais), 480)]))
todos = np.arange(len(idx)); x = borda(todos, 1000); primeira = x.copy()
lida = leitor.ler(L, x) == idx; lida_de_primeira = lida.copy(); vezes = np.ones(len(idx), np.int32)
for vez in range(2, cfg['tentativas'] + 1):
    refaz = np.where(~lida)[0]
    if not len(refaz): break
    x[refaz] = borda(refaz, 1000 * vez); vezes[refaz] = vez; lida[refaz] = leitor.ler(L, x[refaz]) == idx[refaz]
juiz_final = leitor.ler(J, x) == idx; juiz_primeira = leitor.ler(J, primeira) == idx
dist = mais_parecida(x, idx); dist_fora = mais_parecida(X[fora], cls[fora])
pior = sorted(((CHARS[c], round(float(juiz_final[idx == c].mean()), 3)) for c in range(len(CHARS))), key=lambda t: t[1])[:5]
saida = dict(
    fontes_de_treino=int((~de_fora).sum()), fontes_de_fora=int(de_fora.sum()), letras_de_treino=int((~fora).sum()), familias_baixadas=1360,
    parametros=240081, treino_minutos=e['hist'][-1]['min'], treino_passos=e['hist'][-1]['passo'],
    alfabetos=N, letras=int(len(idx)),
    juiz_nas_fontes_de_fora=round(float((leitor.ler(J, X[fora]) == cls[fora]).mean()), 4),
    juiz_de_primeira=int(juiz_primeira.sum()), juiz_no_final=int(juiz_final.sum()),
    refeitas=int((vezes > 1).sum()), sem_jeito=int((~lida).sum()),
    diferenca_mediana=int(np.median(dist)), diferenca_das_fontes_de_fora=int(np.median(dist_fora)), iguais_a_uma_do_treino=int((dist == 0).sum()),
    linha_media=round(float(x.sum(axis=(1, 2)).mean()), 1), linha_media_das_fontes=round(float(X[fora].sum(axis=(1, 2)).mean()), 1),
    piores=pior, amostra=cfg)
print(json.dumps(saida, ensure_ascii=False))
json.dump(saida, open(RAIZ / 'provas' / 'resultado.json', 'w'), ensure_ascii=False, indent=1)
# uma folha com 12 dos alfabetos da prova, para o README
import cv2
folha = np.vstack([np.hstack(list(x[k * len(CHARS):k * len(CHARS) + 40])) for k in range(12)])
cv2.imwrite(str(RAIZ / 'img' / 'alfabetos.png'), cv2.resize(((1 - folha) * 255).astype(np.uint8), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))
