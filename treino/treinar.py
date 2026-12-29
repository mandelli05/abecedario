"""Treina a bordadeira do zero, na CPU.

    ABC_DADOS=pasta python treino/treinar.py --passos 6000

Guarda o estado a cada 250 passos e continua de onde parou se rodar de novo.
"""
import argparse, json, pickle, time, numpy as np, jax, jax.numpy as jnp
from comum import DADOS, BASE_DE, SINAL_DE
from rede import adam_init, adam
import modelo

a = argparse.ArgumentParser(); a.add_argument('--passos', type=int, default=6000); a.add_argument('--lote', type=int, default=96)
a.add_argument('--lr', type=float, default=2e-3); a.add_argument('--minutos', type=float, default=1e9); a = a.parse_args()
SAI = DADOS / 'treino'; SAI.mkdir(exist_ok=True)
d = np.load(DADOS / 'letras.npz'); estilos = json.load(open(DADOS / 'estilos.json'))
X = np.unpackbits(d['x'], axis=1).reshape(-1, 32, 32); cls = d['cls'].astype(np.int32); est = d['estilo'].astype(np.int32)
de_treino = np.array([not e['prova'] for e in estilos])[est]            # as fontes da prova nunca entram aqui
mapa = np.cumsum([not e['prova'] for e in estilos]) - 1                  # estilo -> linha na tabela Z
rng = np.random.default_rng(5); sorte = rng.random(len(X))
tr = np.where(de_treino & (sorte >= 0.02))[0]; va = np.where(de_treino & (sorte < 0.02))[0]   # 2% das letras ficam pra medir
base, sinal, zi = np.array(BASE_DE)[cls], np.array(SINAL_DE)[cls], mapa[est]
n_estilos = int(mapa.max()) + 1
print('letras de treino', len(tr), 'de medida', len(va), 'estilos', n_estilos, flush=True)


@jax.jit
def passo(p, o, media, x, b, s, z, chave, lr):
    (l, erro), g = jax.value_and_grad(modelo.perda, has_aux=True)(p, x, b, s, z, chave)
    p, o = adam(p, g, o, lr)
    media = jax.tree_util.tree_map(lambda m, q: 0.999 * m + 0.001 * q, media, p)
    return p, o, media, erro


medir = jax.jit(lambda p, x, b, s, z, chave: modelo.perda(p, x, b, s, z, chave, ruido=0.0)[1])
quente = 300
ritmo = lambda i: a.lr * min(1.0, (i + 1) / quente) * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * min(1.0, i / a.passos))))
arq = SAI / 'estado.pkl'
if arq.exists():
    e = pickle.load(open(arq, 'rb')); p, o, media, inicio, hist, gasto = e['p'], e['o'], e['media'], e['passo'], e['hist'], e['min']
    print('continuando do passo', inicio, flush=True)
else:
    p = modelo.init(jax.random.PRNGKey(0), n_estilos); o = adam_init(p); media = p; inicio, hist, gasto = 0, [], 0.0
print('parâmetros', sum(v.size for k, v in jax.tree_util.tree_leaves_with_path(p) if 'Z' not in str(k)), flush=True)
chave = jax.random.PRNGKey(1000 + inicio); t0 = time.time(); soma = 0.0; conta = 0
for i in range(inicio, a.passos):
    k = tr[rng.integers(0, len(tr), a.lote)]; chave, c = jax.random.split(chave)
    p, o, media, erro = passo(p, o, media, jnp.asarray(X[k], jnp.float32), base[k], sinal[k], zi[k], c, ritmo(i))
    soma += float(erro); conta += 1
    if (i + 1) % 250 == 0 or i + 1 == a.passos:
        cv = jax.random.PRNGKey(7); vs = []
        for j in range(0, len(va), 256):
            kk = va[j:j + 256]; cv, c2 = jax.random.split(cv)
            vs.append(float(medir(media, jnp.asarray(X[kk], jnp.float32), base[kk], sinal[kk], zi[kk], c2)) * len(kk))
        minutos = gasto + (time.time() - t0) / 60
        hist.append(dict(passo=i + 1, treino=round(soma / conta, 4), medida=round(sum(vs) / len(va), 4), min=round(minutos, 1)))
        print(hist[-1], flush=True); soma = 0.0; conta = 0
        pickle.dump(dict(p=p, o=o, media=media, passo=i + 1, hist=hist, min=minutos), open(str(arq) + '.tmp', 'wb')); (SAI / 'estado.pkl.tmp').replace(arq)
        json.dump(dict(config=modelo.CFG, historia=hist, letras=int(len(tr)), estilos=n_estilos), open(SAI / 'historia.json', 'w'))
        if minutos > a.minutos: break
