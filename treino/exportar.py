"""Leva a bordadeira e o leitor para o navegador: pesos em int8, num arquivo só, e uma referência para os testes.

    ABC_DADOS=pasta python treino/exportar.py
"""
import json, pickle, numpy as np, jax, jax.numpy as jnp
from pathlib import Path
from comum import DADOS, CHARS, BASE_DE, SINAL_DE
import modelo, leitor, amostrar

RAIZ = Path(__file__).resolve().parent.parent
AMOSTRA = dict(passos=8, calor=0.4, vies=0.3, tau=0.8, tentativas=3)
p, m, C, e = amostrar.carregar()
d = np.load(DADOS / 'letras.npz'); estilos = json.load(open(DADOS / 'estilos.json'))
X = np.unpackbits(d['x'], axis=1).reshape(-1, 32, 32); cls = d['cls']; fora = np.array([s['prova'] for s in estilos])[d['estilo']]
arq = DADOS / 'treino' / 'leitor.pkl'
if arq.exists(): L = pickle.load(open(arq, 'rb'))
else:
    L = leitor.treinar(X[~fora], cls[~fora], 1500, semente=3); pickle.dump(L, open(arq, 'wb'))

# achata as duas redes em tensores com nome
tensores = {}
def achata(prefixo, no):
    if isinstance(no, dict):
        for k, v in no.items(): achata(f'{prefixo}.{k}' if prefixo else k, v)
    elif isinstance(no, (list, tuple)):
        for i, v in enumerate(no): achata(f'{prefixo}{i}', v)
    else: tensores[prefixo] = np.asarray(no, np.float32)
achata('', {k: v for k, v in p.items() if k != 'Z'}); achata('L', L)

def quantiza(a):
    escala = float(np.abs(a).max()) / 127 or 1.0
    return np.clip(np.round(a / escala), -127, 127).astype(np.int8), escala

blocos, indice, pos, volta = [], [], 0, {}
for nome, a in tensores.items():
    guarda = np.transpose(a, (3, 2, 0, 1)) if a.ndim == 4 else a          # convolução: de (alto, largo, entra, sai) para (sai, entra, alto, largo)
    if a.size >= 64:
        q, escala = quantiza(guarda); blocos.append(q.tobytes()); indice.append(dict(nome=nome, forma=list(guarda.shape), tipo='i8', escala=escala, inicio=pos)); pos += q.size
        de_volta = q.astype(np.float32) * escala
    else:
        while pos % 4: blocos.append(b'\0'); pos += 1
        blocos.append(guarda.astype('<f4').tobytes()); indice.append(dict(nome=nome, forma=list(guarda.shape), tipo='f32', inicio=pos)); pos += guarda.size * 4
        de_volta = guarda.astype(np.float32)
    volta[nome] = np.transpose(de_volta, (2, 3, 1, 0)) if a.ndim == 4 else de_volta
(RAIZ / 'modelo' / 'modelo.bin').write_bytes(b''.join(blocos))

# as mesmas redes, com os pesos como o navegador vai ver (depois de arredondar)
def remonta(prefixo, no):
    if isinstance(no, dict): return {k: remonta(f'{prefixo}.{k}' if prefixo else k, v) for k, v in no.items()}
    if isinstance(no, (list, tuple)): return [remonta(f'{prefixo}{i}', v) for i, v in enumerate(no)]
    return jnp.asarray(volta[prefixo])
pq = remonta('', {k: v for k, v in p.items() if k != 'Z'}); Lq = remonta('L', L)
pickle.dump(dict(p=pq, L=Lq), open(DADOS / 'treino' / 'arredondado.pkl', 'wb'))

json.dump(dict(config=modelo.CFG, chars=''.join(CHARS), base_de=BASE_DE, sinal_de=SINAL_DE, amostra=AMOSTRA, tensores=indice,
               estilo=dict(media=[round(float(v), 5) for v in m], raiz=[[round(float(v), 5) for v in linha] for linha in C]),
               parametros=int(sum(a.size for k, a in tensores.items() if not k.startswith('L'))), parametros_leitor=int(sum(a.size for k, a in tensores.items() if k.startswith('L'))),
               bytes=pos, treino=e['hist'][-1]), open(RAIZ / 'modelo' / 'modelo.json', 'w'), ensure_ascii=False)

# referência: uma letra de verdade com 60% do pano escondido; o navegador tem que dar os mesmos números
rng = np.random.RandomState(0); i = int(np.where(cls == CHARS.index('R'))[0][5]); x = X[i].astype(np.float32)
aberto = (rng.rand(32, 32) < 0.6).astype(np.float32); pano = (x * 2 - 1) * (1 - aberto)
z = (m + 0.5 * (C @ rng.randn(C.shape[0]))).astype(np.float32); letra = CHARS.index('Ã')
lg = modelo.aplicar(pq, jnp.asarray(pano)[None], jnp.asarray(aberto)[None], jnp.array([BASE_DE[letra]]), jnp.array([SINAL_DE[letra]]), jnp.asarray(z)[None], jnp.array([float(aberto.mean())]))[0]
lido = leitor.aplicar(Lq, jnp.asarray(x)[None])[0]
json.dump(dict(letra=letra, z=[float(v) for v in z], falta=float(aberto.mean()), pano=[int(v) for v in pano.reshape(-1)], aberto=[int(v) for v in aberto.reshape(-1)],
               logits=[round(float(v), 4) for v in np.asarray(lg).reshape(-1)], desenho=[int(v) for v in x.reshape(-1)], leitura=[round(float(v), 4) for v in np.asarray(lido)], e=int(cls[i])),
          open(RAIZ / 'testes' / 'referencia.json', 'w'))
print('tensores', len(indice), 'bytes', pos, 'parâmetros', sum(a.size for k, a in tensores.items() if not k.startswith('L')), 'leitor', sum(a.size for k, a in tensores.items() if k.startswith('L')), 'leitor leu', CHARS[int(np.argmax(lido))])
