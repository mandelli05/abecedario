// A página: recebe o nome, chama a bordadeira letra por letra e desenha o pano.
import { carregar, sorteio } from './bordadeira.js';
import { TITULO } from './titulo.js';

const $ = (s) => document.querySelector(s);
const el = (tag, attrs = {}, ...filhos) => {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) { if (k === 'class') e.className = v; else if (k === 'text') e.textContent = v; else e.setAttribute(k, v); }
  e.append(...filhos);
  return e;
};
const num = (v, casas = 0) => v.toLocaleString('pt-BR', { minimumFractionDigits: casas, maximumFractionDigits: casas });
const pausa = (ms) => new Promise((r) => setTimeout(r, ms * (window.__devagar || 1)));   // window.__devagar = 5 deixa o bordado cinco vezes mais lento, pra olhar com calma
const PANO = '#f6f7f4', FURO = '#cfd3cc', LAPIS = '#7d838b', VAO = 2, ESPACO = 9, MARGEM = 3;

let modelo = null, estilo = null, semente = 20261229, cor = '#c4202f', obra = [], ocupado = false, daVez = null;

// ---------------------------------------------------------------- desenho

function ajusta(tela) {
  const dpr = Math.min(3, window.devicePixelRatio || 1), w = Math.round(tela.clientWidth * dpr), h = Math.round(tela.clientHeight * dpr);
  if (tela.width !== w || tela.height !== h) { tela.width = w; tela.height = h; }
  return tela.getContext('2d');
}

const escura = (hex, f = 0.72) => '#' + [1, 3, 5].map((i) => Math.round(parseInt(hex.slice(i, i + 2), 16) * f).toString(16).padStart(2, '0')).join('');

/** Um ponto cruz: duas pernas. Se o quadradinho for pequeno demais, vira um quadrado cheio. */
function ponto(ctx, x, y, s, tinta, alfa = 1) {
  ctx.globalAlpha = alfa;
  if (s < 5) { ctx.fillStyle = tinta; ctx.fillRect(x + s * 0.06, y + s * 0.06, s * 0.88, s * 0.88); ctx.globalAlpha = 1; return; }
  const a = s * 0.2, b = s * 0.8;
  ctx.lineCap = 'round'; ctx.lineWidth = s * 0.3;
  ctx.strokeStyle = escura(tinta); ctx.beginPath(); ctx.moveTo(x + a, y + a); ctx.lineTo(x + b, y + b); ctx.stroke();
  ctx.strokeStyle = tinta; ctx.beginPath(); ctx.moveTo(x + b, y + a); ctx.lineTo(x + a, y + b); ctx.stroke();
  ctx.globalAlpha = 1;
}

function tecido(ctx, w, h, s, x0 = 0, y0 = 0) {
  ctx.fillStyle = PANO; ctx.fillRect(0, 0, w, h);
  if (s < 4) return;
  ctx.fillStyle = FURO;
  const r = Math.max(0.6, s * 0.08);
  for (let y = y0 % s; y <= h; y += s) for (let x = x0 % s; x <= w; x += s) ctx.fillRect(x - r, y - r, 2 * r, 2 * r);
}

/** Corta a letra nas colunas que têm ponto. */
function corta(desenho) {
  let a = 32, b = -1, topo = 32, pe = -1;
  for (let r = 0; r < 32; r++) for (let c = 0; c < 32; c++) if (desenho[r * 32 + c]) { if (c < a) a = c; if (c > b) b = c; if (r < topo) topo = r; if (r > pe) pe = r; }
  return b < 0 ? { a: 14, b: 17, topo: 7, pe: 23 } : { a, b, topo, pe };
}

function medida() {
  let largura = 0, topo = 32, pe = -1, pontos = 0;
  obra.forEach((l, i) => { if (i) largura += VAO; if (l.espaco) { largura += ESPACO; return; } largura += l.b - l.a + 1; topo = Math.min(topo, l.topo); pe = Math.max(pe, l.pe); pontos += l.desenho.reduce((s, v) => s + v, 0); });
  return { largura, topo, pe, altura: pe < 0 ? 0 : pe - topo + 1, pontos };
}

function desenhaObra(tela = $('#pano'), s = null, grafico = false) {
  const ctx = grafico ? tela.getContext('2d') : ajusta(tela), m = medida(), W = tela.width, H = tela.height;
  if (s === null) s = Math.max(1, Math.min(W / (Math.max(m.largura, 40) + 2 * MARGEM), H / (32 + 2 * MARGEM), 16 * (window.devicePixelRatio || 1)));
  const x0 = Math.round((W - m.largura * s) / 2), y0 = Math.round((H - 32 * s) / 2);
  if (grafico) { ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, W, H); } else tecido(ctx, W, H, s, x0, y0);
  let x = x0;
  obra.forEach((l, i) => {
    if (i) x += VAO * s;
    if (l.espaco) { x += ESPACO * s; return; }
    for (let r = 0; r < 32; r++) for (let c = l.a; c <= l.b; c++) if (l.desenho[r * 32 + c]) {
      if (grafico) { ctx.fillStyle = '#23262b'; ctx.fillRect(x + (c - l.a) * s, y0 + r * s, s, s); } else ponto(ctx, x + (c - l.a) * s, y0 + r * s, s, cor);
    }
    x += (l.b - l.a + 1) * s;
  });
  return { s, x0, y0, m };
}

function desenhaLupa() {
  const tela = $('#lupa'), ctx = ajusta(tela), s = tela.width / 32;
  tecido(ctx, tela.width, tela.height, s);
  if (!daVez) return;
  for (let i = 0; i < 1024; i++) {
    const x = (i % 32) * s, y = ((i / 32) | 0) * s;
    if (daVez.aberto[i]) { if (daVez.palpite[i] > 0.06) ponto(ctx, x, y, s, LAPIS, Math.min(0.75, daVez.palpite[i] * 0.8)); } else if (daVez.pano[i] > 0) ponto(ctx, x, y, s, cor);
  }
}

function desenhaTitulo() {
  const tela = $('#titulo'), ctx = ajusta(tela), letras = TITULO.letras.map((t) => { const d = Uint8Array.from(t, Number); return { d, ...corta(d) }; });
  const largura = letras.reduce((s, l) => s + l.b - l.a + 1, 0) + VAO * (letras.length - 1), s = Math.min(tela.width / largura, tela.height / 24);
  ctx.clearRect(0, 0, tela.width, tela.height);
  let x = 0;
  for (const l of letras) {
    for (let r = 0; r < 32; r++) for (let c = l.a; c <= l.b; c++) if (l.d[r * 32 + c]) ponto(ctx, x + (c - l.a) * s, (r - 2) * s, s, '#c4202f');
    x += (l.b - l.a + 1 + VAO) * s;
  }
}

// ---------------------------------------------------------------- bordar

/** Deixa só o que a bordadeira sabe fazer: maiúscula, número, acento do português e espaço. */
function arruma(texto) {
  const saida = [];
  for (let c of texto.toUpperCase().normalize('NFC')) {
    if (c === ' ' || c === '-' || c === '_') { if (saida.length && saida[saida.length - 1] !== ' ') saida.push(' '); continue; }
    if (!modelo.chars.includes(c)) c = c.normalize('NFD')[0];
    if (modelo.chars.includes(c)) saida.push(c);
  }
  while (saida[saida.length - 1] === ' ') saida.pop();
  return saida.slice(0, 12);
}

function botoes() {
  const pronto = Boolean(modelo) && !ocupado, tem = obra.some((l) => !l.espaco);
  $('#bordar').disabled = !pronto; $('#bordar').textContent = !modelo ? 'Carregando' : ocupado ? 'Bordando' : 'Bordar';
  $('#outro').disabled = !pronto; $('#salvar').disabled = !pronto || !tem; $('#imprimir').disabled = !pronto || !tem; $('#nome').disabled = ocupado;
}

async function bordar() {
  if (!modelo || ocupado) return;
  const letras = arruma($('#nome').value), quantas = letras.filter((c) => c !== ' ').length;
  if (!quantas) { $('#estado').textContent = 'Escreva pelo menos uma letra ou um número.'; return; }
  ocupado = true; obra = []; botoes(); desenhaObra();
  const sorte = sorteio(semente + 77), refeitas = [], duvidosas = [];
  let k = 0;
  for (const c of letras) {
    if (c === ' ') { obra.push({ espaco: true }); continue; }
    k++;
    const letra = modelo.chars.indexOf(c);
    let desenho = null, vez = 0, lida = false;
    while (vez < modelo.info.amostra.tentativas && !lida) {
      vez++;
      $('#estado').textContent = vez === 1 ? `Bordando a letra ${k} de ${quantas}: ${c}.` : `O leitor não reconheceu o ${c}. Bordando de novo.`;
      const fio = modelo.bordando(letra, estilo, sorte);
      let r;
      while (!(r = fio.next()).done) {
        daVez = r.value; desenhaLupa();
        $('#lupa-texto').textContent = `Letra ${c}, passo ${r.value.t + 1} de ${r.value.passos}. O cinza é o palpite. A cor é o que ela já decidiu.`;
        await pausa(40);
      }
      desenho = r.value; lida = modelo.le(desenho) === letra;
    }
    if (vez > 1) refeitas.push(c);
    if (!lida) duvidosas.push(c);
    obra.push({ c, desenho, ...corta(desenho) });
    desenhaObra();
    await pausa(60);
  }
  daVez = null; ocupado = false; botoes();
  const m = medida(), cm = (v) => num(v / 5.5, 1);
  let frase = `${letras.join('')}: ${num(m.pontos)} pontos, ${m.largura} por ${m.altura} no gráfico. No tecido Aida 14 fica com ${cm(m.largura)} por ${cm(m.altura)} cm.`;
  if (refeitas.length) frase += ` Bordei de novo: ${refeitas.join(', ')}.`;
  if (duvidosas.length) frase += ` O leitor ficou em dúvida com: ${duvidosas.join(', ')}. Tente outro alfabeto.`;
  $('#estado').textContent = frase;
  $('#lupa-texto').textContent = 'A letra da vez aparece aqui. O cinza é o palpite da IA. A cor é o ponto que ela já decidiu.';
  desenhaLupa();
}

$('#pedido').addEventListener('submit', (e) => { e.preventDefault(); bordar(); });
$('#outro').onclick = () => { semente = (semente * 1103515245 + 12345) >>> 0; estilo = modelo.estiloNovo(sorteio(semente)); bordar(); };
document.querySelectorAll('input[name=cor]').forEach((r) => r.addEventListener('change', () => { cor = r.value; desenhaObra(); desenhaLupa(); }));

$('#salvar').onclick = () => {
  const m = medida(), s = 12, tela = el('canvas');
  tela.width = (m.largura + 2 * MARGEM) * s; tela.height = (32 + 2 * MARGEM) * s;
  const ctx = tela.getContext('2d'), antes = window.devicePixelRatio;
  tecido(ctx, tela.width, tela.height, s, MARGEM * s, MARGEM * s);
  let x = MARGEM * s;
  obra.forEach((l, i) => { if (i) x += VAO * s; if (l.espaco) { x += ESPACO * s; return; } for (let r = 0; r < 32; r++) for (let c = l.a; c <= l.b; c++) if (l.desenho[r * 32 + c]) ponto(ctx, x + (c - l.a) * s, (MARGEM + r) * s, s, cor); x += (l.b - l.a + 1) * s; });
  tela.toBlob((b) => { const a = el('a', { href: URL.createObjectURL(b), download: `abecedario-${obra.map((l) => l.c || '-').join('').toLowerCase()}.png` }); a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 2000); });
  void antes;
};

$('#imprimir').onclick = () => {
  const m = medida(), s = 14, tela = $('#grafico'), colunas = m.largura + 2, linhas = m.altura + 2;
  tela.width = colunas * s + 1; tela.height = linhas * s + 1;
  const ctx = tela.getContext('2d');
  ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, tela.width, tela.height);
  let x = s;
  obra.forEach((l, i) => { if (i) x += VAO * s; if (l.espaco) { x += ESPACO * s; return; } ctx.fillStyle = '#23262b'; for (let r = 0; r < 32; r++) for (let c = l.a; c <= l.b; c++) if (l.desenho[r * 32 + c]) ctx.fillRect(x + (c - l.a) * s, (r - m.topo + 1) * s, s, s); x += (l.b - l.a + 1) * s; });
  for (let c = 0; c <= colunas; c++) { ctx.fillStyle = c % 10 === 1 ? '#23262b' : '#9aa0a6'; ctx.fillRect(c * s, 0, c % 10 === 1 ? 2 : 1, tela.height); }
  for (let r = 0; r <= linhas; r++) { ctx.fillStyle = r % 10 === 1 ? '#23262b' : '#9aa0a6'; ctx.fillRect(0, r * s, tela.width, r % 10 === 1 ? 2 : 1); }
  $('#grafico-texto').textContent = `Abecedário, gráfico de ponto cruz: ${obra.map((l) => l.c || ' ').join('')}. ${m.largura} por ${m.altura} pontos, ${num(m.pontos)} pontos cheios. A linha grossa marca de 10 em 10.`;
  window.print();
};

// ---------------------------------------------------------------- a prova e o começo

fetch('provas/resultado.json').then((r) => (r.ok ? r.json() : null)).then((r) => {
  if (!r) return;
  $('#d-aprendeu').textContent = `Ela viu ${num(r.letras_de_treino)} letras de ${num(r.fontes_de_treino)} estilos de fontes abertas, cada uma desenhada num quadro de 32 por 32 pontos. Ninguém ensinou o que é um A. O treino levou ${Math.round(r.treino_minutos)} minutos numa CPU de 2 núcleos.`;
  const pct = (a, b) => num(100 * a / b, 1), barra = (nome, v, classe) => { const li = el('li', { class: classe }, el('span', { text: nome }), el('span', { class: 'n', text: `${num(v, 1)}%` }), el('span', { class: 'barra', 'aria-hidden': 'true' })); li.style.setProperty('--v', v.toFixed(1)); return li; };
  const pior = r.piores[0];
  $('#prova').append(
    el('p', { text: `Ela bordou ${r.alfabetos} alfabetos novos, ${num(r.letras)} letras. Um juiz leu todas. O juiz é outro leitor, treinado à parte, que não participa da conferência.` }),
    el('ul', { class: 'placar' }, barra('Letras inventadas que o juiz leu', 100 * r.juiz_no_final / r.letras, 'ia'), barra('Antes de bordar de novo as ilegíveis', 100 * r.juiz_de_primeira / r.letras, 'ia'), barra('Letras de fontes de verdade que o juiz nunca viu', 100 * r.juiz_nas_fontes_de_fora, '')),
    el('p', { text: `As inventadas são mais comportadas que muita fonte de verdade, por isso o juiz lê melhor. ${num(r.refeitas)} letras (${pct(r.refeitas, r.letras)}%) foram bordadas de novo.` }),
    el('p', { text: `São novas? Cada letra inventada difere em ${r.diferenca_mediana} pontos, na mediana, da letra mais parecida do treino. Fontes de verdade que ela nunca viu diferem em ${r.diferenca_das_fontes_de_fora}. Em ${r.iguais_a_uma_do_treino} das ${num(r.letras)}, saiu uma letra igual a uma que já existia.` }),
    el('p', { text: `Onde erra: a pior letra é o ${pior[0]}, que o juiz lê em ${num(100 * pior[1], 0)}% das vezes.` }));
}).catch(() => {});

new ResizeObserver(() => { desenhaTitulo(); desenhaObra(); desenhaLupa(); }).observe(document.body);
desenhaTitulo(); desenhaObra(); desenhaLupa();
carregar().then((m) => { modelo = m; estilo = modelo.estiloNovo(sorteio(semente)); $('#estado').textContent = 'O pano está em branco. Escreva um nome e aperte Bordar.'; botoes(); })
  .catch(() => { $('#estado').textContent = 'Não consegui carregar o modelo. Recarregue a página.'; });
