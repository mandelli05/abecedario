"""O que os programas do treino têm em comum: a moldura da letra, a lista de letras e onde ficam os dados."""
import os
from pathlib import Path

DADOS = Path(os.environ.get('ABC_DADOS', Path(__file__).resolve().parent.parent / 'dados'))
N = 32            # a letra mora num quadro de 32 x 32 pontos
CAP, BASE = 17, 24  # a maiúscula ocupa 17 linhas (da 7 à 23); acima cabem 7 linhas de acento, abaixo 8 de cedilha e perna
BASES = list('ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789')
SINAIS = ['', 'agudo', 'grave', 'circunflexo', 'til', 'cedilha']
ACENTOS = {'Á': ('A', 1), 'É': ('E', 1), 'Í': ('I', 1), 'Ó': ('O', 1), 'Ú': ('U', 1), 'À': ('A', 2), 'Â': ('A', 3), 'Ê': ('E', 3), 'Ô': ('O', 3), 'Ã': ('A', 4), 'Õ': ('O', 4), 'Ç': ('C', 5)}
CHARS = BASES + list(ACENTOS)                                   # 48 desenhos
BASE_DE = [BASES.index(ACENTOS[c][0]) if c in ACENTOS else i for i, c in enumerate(CHARS)]
SINAL_DE = [ACENTOS[c][1] if c in ACENTOS else 0 for c in CHARS]
