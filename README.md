# Abecedário

Uma IA que inventa alfabetos de ponto cruz. Você escreve um nome, ela desenha as letras na hora e borda ponto por ponto. É um modelo de difusão treinado do zero, com 240 mil parâmetros, que roda no navegador.

**[Abrir e bordar um nome](https://mandelli05.github.io/abecedario/)**

![A página: o título bordado em vermelho, a letra da vez ampliada e o pano com o nome pronto.](img/capa.png)

## Por que existe

Eu trabalho numa loja de aviamentos. Abecedário é o nome do bordado em que a pessoa treina as letras, uma por uma. Quis ver um modelo aprender a mesma coisa: olhar muita letra e depois desenhar as suas.

## Como funciona

1. **Aprendeu olhando letra.** 69.045 letras de 1.460 estilos de fontes abertas, cada uma desenhada num quadro de 32 por 32 pontos, com ponto ou sem ponto. São maiúsculas, números e os acentos do português.
2. **Borda do mais certo para o mais duvidoso.** Começa com o pano todo em aberto. A cada passo dá um palpite para todos os pontos e fecha só aqueles de que tem mais certeza. Em 8 passos a letra está pronta. É difusão com máscara, da mesma família do MaskGIT.
3. **O estilo é um ponto num mapa.** No treino, cada fonte ganhou um lugar num mapa de 24 números. Um alfabeto novo é um ponto sorteado nesse mapa, e todas as letras do nome usam o mesmo ponto.
4. **Confere o próprio bordado.** Um segundo modelo, o leitor, tenta ler cada letra pronta. Se não reconhece, ela borda de novo, até 3 vezes. Ponto solto, sem nenhum vizinho, ela tira.

## O modelo

| | |
|---|---|
| Tamanho | 240.081 parâmetros na bordadeira e 83.344 no leitor. Os dois juntos dão 0,32 MB em int8 |
| Forma | uma rede em U com 3 andares (16, 32 e 64 canais) e uma camada de atenção no andar de baixo |
| Treino | do zero, 6.000 passos em 31 minutos, numa CPU de 2 núcleos, com JAX |
| Onde roda | no navegador, em JavaScript puro, sem servidor e sem biblioteca |

## A prova

A bordadeira fez 60 alfabetos novos, 2.880 letras, do mesmo jeito que a página faz. Um juiz leu todas. O juiz é outro leitor, treinado à parte, que não participa da conferência.

| | O juiz leu |
|---|---|
| Letras inventadas, no final | 2.835 de 2.880 (98,4%) |
| Letras inventadas, antes de bordar de novo as ilegíveis | 2.774 de 2.880 (96,3%) |
| Letras de fontes de verdade que ele nunca viu | 95,9% |

As inventadas são mais comportadas que muita fonte de verdade, por isso o juiz lê melhor. 108 letras (3,8%) foram bordadas de novo, e 25 continuaram sem o leitor reconhecer depois de 3 tentativas.

![Doze dos alfabetos da prova, um por linha.](img/alfabetos.png)

### São novas?

Para cada letra inventada, procurei a letra mais parecida do treino e contei em quantos pontos elas diferem.

- Letra inventada: 13 pontos de diferença, na mediana.
- Letra de uma fonte de verdade que ficou de fora do treino: 11 pontos.
- Em 21 das 2.880, saiu uma letra igual a uma que já existia. Acontece com letra simples, como o I.

Ou seja, ela fica tão longe do que viu quanto uma fonte nova de verdade.

### Onde erra

- **O Q é a pior letra.** O juiz lê em 70% das vezes. A perninha some e ele vira O.
- **A grossura varia.** Às vezes uma letra sai mais grossa que as vizinhas do mesmo nome.
- **Ela põe um pouco mais de linha que as fontes de verdade:** 116 pontos por letra, contra 109.

## Limites

- Só maiúscula, número e os acentos do português. Não tem minúscula.
- Uma cor só por bordado. A letra tem até 32 pontos de altura, que é grande para um bordado pequeno.
- O juiz e o leitor são modelos do mesmo tipo, treinados com as mesmas fontes. Ser lido por eles não é o mesmo que ficar bonito.
- O mapa de estilos só conhece o que estava nas fontes do treino. Estilo muito diferente disso ela não inventa.

## Rodar

```
python3 -m http.server
```

e abra `http://localhost:8000`.

```
npm test          # 5 testes: a rede do navegador dá os mesmos números da rede do treino
```

Para treinar de novo (precisa de numpy, jax, pillow, fonttools, brotli e opencv):

```
npm install google-font-metadata
export ABC_DADOS=dados
python treino/familias.py                              # escolhe as famílias de licença aberta
xargs -P 8 -n 1 treino/baixar.sh < dados/todas.txt     # baixa as fontes
python treino/rasterizar.py                            # fonte vira letra de 32 x 32
python treino/limpar.py                                # tira as ilegíveis e separa as da prova
python treino/treinar.py                               # 31 minutos
python treino/exportar.py                              # leva para o navegador
python treino/prova.py                                 # refaz a prova
```

## De onde vieram as letras

De 1.037 famílias de fontes abertas do Google Fonts, com licença OFL ou Apache, baixadas dos pacotes `@fontsource`. A lista está em [FONTES.md](FONTES.md). As fontes não estão neste repositório, só as letras que o modelo aprendeu a desenhar a partir delas.

## O que tem em cada pasta

| Pasta | O que é |
|---|---|
| `treino/` | escolher e baixar as fontes, desenhar as letras, o modelo, o treino, o leitor e a prova |
| `js/` | a bordadeira e o leitor em JavaScript, e a página |
| `modelo/` | os pesos em int8 |
| `provas/` | o resultado da prova |
| `testes/` | os testes e a referência que amarra o JavaScript ao treino |

## Licença

MIT. A fonte Jost, usada nos textos da página, vem com a licença OFL, na pasta `fontes/`.

Feito por **Matheus Mandelli**, engenheiro de IA · [LinkedIn](https://www.linkedin.com/in/matheusmandelli) · [Portfólio](https://mandelli05.github.io)
