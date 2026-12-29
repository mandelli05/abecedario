"""Borda letras novas: começa com o pano todo em aberto e, a cada passo, fecha os pontos de que a rede tem mais certeza."""
import pickle, numpy as np, jax, jax.numpy as jnp
from comum import DADOS, CHARS, BASE_DE, SINAL_DE
import modelo


def carregar():
    e = pickle.load(open(DADOS / 'treino' / 'estado.pkl', 'rb'))
    p = e['media']; Z = np.asarray(p['Z'])
    return p, Z.mean(axis=0), np.linalg.cholesky(np.cov(Z.T) + 1e-6 * np.eye(Z.shape[1])), e


@jax.jit
def _passo(p, pano, aberto, base, sinal, z, chave, fica, calor, vies):
    """fica: quantos pontos continuam em aberto depois deste passo."""
    k1, k2 = jax.random.split(chave)
    falta = aberto.mean(axis=(1, 2))
    prob = jax.nn.sigmoid(modelo.aplicar(p, pano, aberto, base, sinal, z, falta) + vies)
    ponto = jax.random.uniform(k1, prob.shape) < prob
    certeza = jnp.where(ponto, prob, 1 - prob) + calor * jax.random.gumbel(k2, prob.shape)
    certeza = jnp.where(aberto > 0, certeza, jnp.inf).reshape(prob.shape[0], -1)
    corte = jnp.sort(certeza, axis=1)[:, fica]                       # os `fica` menos certos continuam em aberto
    novo = ((certeza < corte[:, None]) & (aberto.reshape(prob.shape[0], -1) > 0)).reshape(prob.shape).astype(jnp.float32)
    fechou = (aberto > 0) & (novo == 0)
    return jnp.where(fechou, jnp.where(ponto, 1.0, -1.0), pano), novo


def bordar(p, chars, z, semente=0, passos=12, calor=0.4, vies=0.0):
    """chars: índices em CHARS. z: (n, 24), um estilo por letra. Devolve (n, 32, 32) de zeros e uns."""
    n = len(chars); base = jnp.asarray(np.array(BASE_DE)[chars]); sinal = jnp.asarray(np.array(SINAL_DE)[chars])
    pano = jnp.zeros((n, 32, 32)); aberto = jnp.ones((n, 32, 32)); chave = jax.random.PRNGKey(semente); z = jnp.asarray(z, jnp.float32)
    for t in range(passos):
        chave, c = jax.random.split(chave)
        fica = int(np.floor(1024 * np.cos(np.pi / 2 * (t + 1) / passos))) if t < passos - 1 else 0
        pano, aberto = _passo(p, pano, aberto, base, sinal, z, c, fica, calor * (1 - (t + 1) / passos), vies)
    return np.asarray(pano > 0).astype(np.uint8)


def limpa(x):
    """Tira o ponto solto: um ponto sem nenhum vizinho, nem na diagonal. Quem borda também tira."""
    g = np.pad(x, ((0, 0), (1, 1), (1, 1)))
    vizinhos = sum(g[:, 1 + dy:33 + dy, 1 + dx:33 + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx)
    return (x * (vizinhos > 0)).astype(np.uint8)


if __name__ == '__main__':
    import cv2
    p, m, L, e = carregar(); print(e['hist'][-1])
    rng = np.random.default_rng(1); texto = 'ABCDEFGHIJKLMNOPQRSTUVWXYZÃÇÉÔ0123456789'
    idx = np.array([CHARS.index(c) for c in texto]); linhas = []
    for s in range(8):
        z = m + 0.8 * (L @ rng.standard_normal(L.shape[0]))
        x = bordar(p, idx, np.tile(z, (len(idx), 1)), semente=s)
        linhas.append(np.hstack(list(x)))
    folha = (1 - np.vstack(linhas)) * 255
    cv2.imwrite(str(DADOS / 'amostra-gerada.png'), cv2.resize(folha.astype(np.uint8), None, fx=1.25, fy=1.25, interpolation=cv2.INTER_NEAREST))
    print(folha.shape)
