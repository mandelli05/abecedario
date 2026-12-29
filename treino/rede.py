"""Peças pequenas de rede, escritas à mão em JAX: convolução, normalização por grupos e o otimizador Adam."""
import jax, jax.numpy as jnp
from jax import lax


def conv_init(chave, k, cin, cout, ganho=1.0):
    w = jax.random.normal(chave, (k, k, cin, cout)) * ganho * (2.0 / (k * k * cin)) ** 0.5
    return {'w': w, 'b': jnp.zeros(cout)}


def conv(p, x, passo=1):
    return lax.conv_general_dilated(x, p['w'], (passo, passo), 'SAME', dimension_numbers=('NHWC', 'HWIO', 'NHWC')) + p['b']


def densa_init(chave, cin, cout, ganho=1.0):
    return {'w': jax.random.normal(chave, (cin, cout)) * ganho * (1.0 / cin) ** 0.5, 'b': jnp.zeros(cout)}


def densa(p, x):
    return x @ p['w'] + p['b']


def norma(x, grupos=4, eps=1e-5):
    """Normalização por grupos, sem pesos: média zero e variância um dentro de cada grupo de canais."""
    n, h, w, c = x.shape
    g = x.reshape(n, h * w, grupos, c // grupos)
    m = g.mean(axis=(1, 3), keepdims=True); v = ((g - m) ** 2).mean(axis=(1, 3), keepdims=True)
    return ((g - m) * lax.rsqrt(v + eps)).reshape(n, h, w, c)


def adam_init(params):
    z = jax.tree_util.tree_map(jnp.zeros_like, params)
    return {'m': z, 'v': z, 't': jnp.zeros((), jnp.int32)}


def adam(params, grads, est, lr, b1=0.9, b2=0.99, eps=1e-8, corte=1.0):
    norma_g = jnp.sqrt(sum(jnp.sum(g * g) for g in jax.tree_util.tree_leaves(grads)))
    escala = jnp.minimum(1.0, corte / (norma_g + 1e-9))
    grads = jax.tree_util.tree_map(lambda g: g * escala, grads)
    t = est['t'] + 1
    m = jax.tree_util.tree_map(lambda a, g: b1 * a + (1 - b1) * g, est['m'], grads)
    v = jax.tree_util.tree_map(lambda a, g: b2 * a + (1 - b2) * g * g, est['v'], grads)
    mc, vc = 1 - b1 ** t, 1 - b2 ** t
    novos = jax.tree_util.tree_map(lambda p, a, b: p - lr * (a / mc) / (jnp.sqrt(b / vc) + eps), params, m, v)
    return novos, {'m': m, 'v': v, 't': t}
