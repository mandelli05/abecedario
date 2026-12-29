"""A bordadeira: uma rede em U que olha o pano meio bordado e diz, para cada ponto ainda em aberto,
a chance de ele levar linha. Ela sabe três coisas de fora: que letra é, em que estilo, e quanto do pano falta."""
import jax, jax.numpy as jnp
from rede import conv_init, conv, densa_init, densa, norma

CFG = dict(c=(16, 32, 64), cond=64, z=24, bases=36, sinais=6)


def init(chave, n_estilos, cfg=CFG):
    ks = iter(jax.random.split(chave, 64)); c0, c1, c2 = cfg['c']; d = cfg['cond']

    def bloco(cin, cout):
        b = {'a': conv_init(next(ks), 3, cin, cout), 'b': conv_init(next(ks), 3, cout, cout, ganho=0.1), 'f': densa_init(next(ks), d, 2 * cout, ganho=0.1)}
        if cin != cout: b['s'] = conv_init(next(ks), 1, cin, cout)
        return b

    return {
        'base': jax.random.normal(next(ks), (cfg['bases'], d)) * 0.5, 'sinal': jax.random.normal(next(ks), (cfg['sinais'], d)) * 0.5,
        'estilo': densa_init(next(ks), cfg['z'], d), 'falta': densa_init(next(ks), 16, d),
        'c1': densa_init(next(ks), d, d), 'c2': densa_init(next(ks), d, d),
        'entra': conv_init(next(ks), 3, 2, c0),
        'b1': bloco(c0, c0), 'b2': bloco(c0, c1), 'b3': bloco(c1, c2), 'b4': bloco(c2, c2),
        'at': {'q': densa_init(next(ks), c2, c2), 'k': densa_init(next(ks), c2, c2), 'v': densa_init(next(ks), c2, c2),
               'o': densa_init(next(ks), c2, c2, ganho=0.1), 'pos': jax.random.normal(next(ks), (64, c2)) * 0.02},
        'sobe2': conv_init(next(ks), 1, c2, c1), 'b5': bloco(c1, c1),
        'sobe1': conv_init(next(ks), 1, c1, c0), 'b6': bloco(c0, c0),
        'sai': conv_init(next(ks), 1, c0, 1, ganho=0.1),
        'Z': jax.random.normal(next(ks), (n_estilos, cfg['z'])) * 0.3,   # um ponto no mapa de estilos para cada fonte do treino
    }


def condicao(p, base, sinal, z, falta):
    fr = falta[:, None] * (2.0 ** jnp.arange(8))[None] * jnp.pi
    c = p['base'][base] + p['sinal'][sinal] + densa(p['estilo'], z) + densa(p['falta'], jnp.concatenate([jnp.sin(fr), jnp.cos(fr)], axis=1))
    return jax.nn.relu(densa(p['c2'], jax.nn.relu(densa(p['c1'], jax.nn.relu(c)))))


def bloco(p, x, c):
    h = conv(p['a'], jax.nn.relu(norma(x)))
    g, b = jnp.split(densa(p['f'], c), 2, axis=-1)
    h = norma(h) * (1 + g[:, None, None, :]) + b[:, None, None, :]
    h = conv(p['b'], jax.nn.relu(h))
    return (conv(p['s'], x) if 's' in p else x) + h


def atencao(p, x):
    n, h, w, c = x.shape; t = norma(x).reshape(n, h * w, c) + p['pos'][None]
    q, k, v = densa(p['q'], t), densa(p['k'], t), densa(p['v'], t)
    a = jax.nn.softmax(q @ k.transpose(0, 2, 1) / jnp.sqrt(c), axis=-1)
    return x + densa(p['o'], a @ v).reshape(n, h, w, c)


desce = lambda x: x.reshape(x.shape[0], x.shape[1] // 2, 2, x.shape[2] // 2, 2, x.shape[3]).mean(axis=(2, 4))
sobe = lambda x: jnp.repeat(jnp.repeat(x, 2, axis=1), 2, axis=2)


def aplicar(p, pano, aberto, base, sinal, z, falta):
    """pano: +1 ponto, -1 vazio, 0 em aberto. aberto: 1 onde ainda não decidiu. Devolve o logit de cada ponto levar linha."""
    c = condicao(p, base, sinal, z, falta)
    h1 = bloco(p['b1'], conv(p['entra'], jnp.stack([pano, aberto], axis=-1)), c)
    h2 = bloco(p['b2'], desce(h1), c)
    h3 = bloco(p['b4'], atencao(p['at'], bloco(p['b3'], desce(h2), c)), c)
    u2 = bloco(p['b5'], conv(p['sobe2'], sobe(h3)) + h2, c)
    u1 = bloco(p['b6'], conv(p['sobe1'], sobe(u2)) + h1, c)
    return conv(p['sai'], jax.nn.relu(norma(u1)))[..., 0]


def perda(p, x, base, sinal, estilo, chave, ruido=0.2, peso_z=1e-3):
    """Esconde uma parte do bordado, pede pra rede adivinhar a parte escondida e mede o erro só nela."""
    k1, k2, k3, k4 = jax.random.split(chave, 4); n = x.shape[0]
    falta = jnp.where(jax.random.uniform(k4, (n,)) < 0.1, 1.0, jnp.cos(jnp.pi / 2 * jax.random.uniform(k1, (n,))))
    aberto = (jax.random.uniform(k2, x.shape) < falta[:, None, None]).astype(jnp.float32)
    zf = p['Z'][estilo]; z = zf + ruido * jax.random.normal(k3, zf.shape)
    lg = aplicar(p, (x * 2 - 1) * (1 - aberto), aberto, base, sinal, z, falta)
    bce = jnp.maximum(lg, 0) - lg * x + jnp.log1p(jnp.exp(-jnp.abs(lg)))
    erro = (bce * aberto).sum() / (aberto.sum() + 1.0)
    return erro + peso_z * 0.5 * (zf ** 2).sum(axis=1).mean(), erro
