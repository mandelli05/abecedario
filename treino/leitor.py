"""O leitor: uma rede pequena que só diz que letra é. Serve pra duas coisas:
limpar as fontes que nem ele consegue ler, e dar nota para as letras que o modelo inventa."""
import numpy as np, jax, jax.numpy as jnp
from rede import conv_init, conv, densa_init, densa, adam_init, adam

CANAIS = (16, 32, 64, 96)


def init(chave, classes=48):
    ks = jax.random.split(chave, 5); c = (1,) + CANAIS
    return {'c': [conv_init(ks[i], 3, c[i], c[i + 1]) for i in range(4)], 'd': densa_init(ks[4], c[-1], classes)}


def aplicar(p, x):   # x: (n, 32, 32) de zeros e uns
    h = x[..., None] * 2.0 - 1.0
    for i, pc in enumerate(p['c']):
        h = jax.nn.relu(conv(pc, h, 1 if i == 0 else 2))
    return densa(p['d'], h.mean(axis=(1, 2)))


def perda(p, x, y):
    lg = jax.nn.log_softmax(aplicar(p, x))
    return -jnp.take_along_axis(lg, y[:, None], axis=1).mean()


@jax.jit
def passo(p, est, x, y, lr):
    l, g = jax.value_and_grad(perda)(p, x, y)
    p, est = adam(p, g, est, lr)
    return p, est, l


prever = jax.jit(lambda p, x: jnp.argmax(aplicar(p, x), axis=1))


def treinar(X, y, passos, semente=0, lote=128, lr=2e-3):
    rng = np.random.default_rng(semente); p = init(jax.random.PRNGKey(semente)); est = adam_init(p)
    for i in range(passos):
        k = rng.integers(0, len(X), lote); x = X[k].astype(np.float32)
        dx, dy = rng.integers(-1, 2, 2); x = np.roll(x, (dy, dx), axis=(1, 2))   # um ponto pra lá ou pra cá
        p, est, l = passo(p, est, jnp.asarray(x), jnp.asarray(y[k].astype(np.int32)), lr * 0.5 * (1 + np.cos(np.pi * i / passos)))
    return p


def ler(p, X, lote=2048):
    return np.concatenate([np.asarray(prever(p, jnp.asarray(X[i:i + lote].astype(np.float32)))) for i in range(0, len(X), lote)])
