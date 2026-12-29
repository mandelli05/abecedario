"""Escolhe as famílias de fontes que entram: alfabeto latino, peso normal, licença aberta (OFL ou Apache).

    npm install google-font-metadata
    ABC_DADOS=pasta python treino/familias.py
    xargs -P 8 -n 1 treino/baixar.sh < pasta/todas.txt
"""
import json, random, sys
from pathlib import Path
from comum import DADOS

meta = Path(sys.argv[1] if len(sys.argv) > 1 else 'node_modules/google-font-metadata/data')
fontes = json.load(open(meta / 'google-fonts-v2.json')); licencas = json.load(open(meta / 'licenses.json'))
OUTRA_ESCRITA = ('chinese-simplified', 'chinese-traditional', 'japanese', 'korean', 'chinese-hongkong')
NAO_E_LETRA = ('libre-barcode', 'flow-', 'redacted', 'material-', 'noto-emoji', 'noto-color-emoji', 'noto-music', 'noto-znamenny', 'linefont', 'wavefont', 'yarndings',
               'jersey-', 'workbench', 'sixtyfour', 'kalnia-glaze', 'foldit', 'nabla', 'bungee-spice', 'honk', 'blaka-ink', 'aref-ruqaa-ink', 'reem-kufi-ink', 'rubik-')
NOTO = ('noto-sans', 'noto-serif', 'noto-sans-mono', 'noto-serif-display', 'noto-sans-display')
entram = []
for nome, f in fontes.items():
    if 'latin' not in f['subsets'] or f.get('defSubset') != 'latin' or any(s in f['subsets'] for s in OUTRA_ESCRITA): continue
    if any(nome.startswith(x) for x in NAO_E_LETRA) or (nome.startswith('noto-') and nome not in NOTO): continue
    if 400 not in f['weights'] or 'normal' not in f['styles']: continue
    licenca = (licencas.get(nome, {}).get('license', {}) or {}).get('type', '')
    if 'Open Font' in licenca or 'Apache' in licenca: entram.append((nome, f['category'], licenca))
random.seed(7); random.shuffle(entram)
DADOS.mkdir(parents=True, exist_ok=True)
json.dump(entram, open(DADOS / 'familias.json', 'w'))
open(DADOS / 'todas.txt', 'w').write('\n'.join(n for n, _, _ in entram) + '\n')
print(len(entram), 'famílias')
