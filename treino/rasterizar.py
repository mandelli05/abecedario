"""Fontes abertas -> letras de 32 x 32 pontos, um bit por ponto (tem ponto ou não tem).

    ABC_DADOS=pasta python treino/rasterizar.py
"""
import json, glob, os, re
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
from fontTools.ttLib import TTFont
from multiprocessing import Pool
from comum import DADOS, N, CAP, BASE, BASES, CHARS

S = 4   # desenha 4 vezes maior e depois reduz


def uma(path):
    m = re.match(r'(.+)-latin-(\d+)-normal\.woff2$', os.path.basename(path))
    try:
        tem = set(TTFont(path, lazy=True).getBestCmap().keys())
        if any(ord(c) not in tem for c in BASES[:26]): return None
        f = ImageFont.truetype(path, 200); x0, y0, x1, y1 = f.getbbox('H', anchor='ls')
        if y1 - y0 < 20: return None
        f = ImageFont.truetype(path, max(8, round(200 * CAP * S / (y1 - y0))))
        alta = {}
        for c in CHARS:
            if ord(c) not in tem: continue
            x0, y0, x1, y1 = f.getbbox(c, anchor='ls')
            if x1 - x0 < 2 or x1 - x0 > N * S or BASE * S + y0 < 0 or BASE * S + y1 > N * S: continue
            im = Image.new('L', (N * S, N * S), 0)
            ImageDraw.Draw(im).text(((N * S - (x1 - x0)) / 2 - x0, BASE * S), c, font=f, fill=255, anchor='ls')
            alta[c] = np.asarray(im)
        if any(c not in alta for c in BASES[:26]): return None
        # grossura do traço, em pontos: 4 x a distância média até a borda
        tinta = np.concatenate([cv2.distanceTransform((alta[c] > 127).astype(np.uint8), cv2.DIST_L2, 3)[alta[c] > 127] for c in 'HENO'])
        traco = 4 * float(tinta.mean()) / S
        if traco < 1.25:   # traço fino demais some num ponto: engrossa até caber
            d = int(np.ceil((1.25 - traco) * S)) + 1; k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d))
            alta = {c: cv2.dilate(a, k) for c, a in alta.items()}
        bits = {c: (cv2.resize(a, (N, N), interpolation=cv2.INTER_AREA) >= 107).astype(np.uint8) for c, a in alta.items()}
        letras = [bits[c] for c in BASES[:26]]
        if min(int(b.sum()) for b in letras) < 16 or len({b.tobytes() for b in letras}) < 25: return None
        # letra feita de pedacinhos soltos (pontilhada, texturizada, estêncil) não serve pra bordar
        pedacos = np.mean([cv2.connectedComponents(b, connectivity=8)[0] - 1 for b in letras])
        if pedacos > 1.5: return None
        return dict(id=m.group(1), peso=int(m.group(2)), traco=round(traco, 2), chars=''.join(bits), x=np.stack([bits[c] for c in bits]))
    except Exception:
        return None


if __name__ == '__main__':
    arqs = sorted(glob.glob(str(DADOS / 'fontes' / '*.woff2')))
    with Pool(2) as p: res = [r for r in p.imap(uma, arqs, chunksize=16) if r]
    fam = {i: (c, l) for i, c, l in json.load(open(DADOS / 'familias.json'))}
    X, cls, fon, meta = [], [], [], []
    for k, r in enumerate(res):
        X.append(r['x']); cls += [CHARS.index(c) for c in r['chars']]; fon += [k] * len(r['chars'])
        meta.append(dict(id=r['id'], peso=r['peso'], traco=r['traco'], categoria=fam[r['id']][0], licenca=fam[r['id']][1], n=len(r['chars'])))
    X = np.concatenate(X)
    np.savez_compressed(DADOS / 'bruto.npz', x=np.packbits(X.reshape(len(X), -1), axis=1), cls=np.array(cls, np.uint8), fonte=np.array(fon, np.uint16))
    json.dump(meta, open(DADOS / 'bruto.json', 'w'))
    print(len(arqs), 'arquivos', len(res), 'estilos', len(X), 'letras', 'engrossados', sum(m['traco'] < 1.25 for m in meta))
