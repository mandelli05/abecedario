// A bordadeira no navegador: a mesma rede do treino, escrita à mão, sem biblioteca.
// Os desenhos andam em Float32Array, canal por canal (canal, linha, coluna).

export function sorteio(semente) {   // mulberry32: com a mesma semente, o mesmo sorteio
  let a = semente >>> 0;
  return () => { a = (a + 0x6D2B79F5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
const normal = (sorte) => Math.sqrt(-2 * Math.log(1 - sorte())) * Math.cos(2 * Math.PI * sorte());
const gumbel = (sorte) => -Math.log(-Math.log(sorte() * 0.999998 + 0.000001));

function conv3(x, cin, H, W, w, b, cout) {             // 3 x 3, passo 1, borda de zeros
  const HW = H * W, y = new Float32Array(cout * HW);
  for (let co = 0; co < cout; co++) {
    const yo = co * HW;
    y.fill(b[co], yo, yo + HW);
    for (let ci = 0; ci < cin; ci++) {
      const xo = ci * HW, wo = (co * cin + ci) * 9;
      for (let k = 0; k < 9; k++) {
        const p = w[wo + k];
        if (p === 0) continue;
        const dy = ((k / 3) | 0) - 1, dx = (k % 3) - 1, y0 = dy < 0 ? 1 : 0, y1 = dy > 0 ? H - 1 : H, x0 = dx < 0 ? 1 : 0, x1 = dx > 0 ? W - 1 : W;
        for (let yy = y0; yy < y1; yy++) {
          let o = yo + yy * W + x0, i = xo + (yy + dy) * W + x0 + dx;
          for (let xx = x0; xx < x1; xx++) y[o++] += p * x[i++];
        }
      }
    }
  }
  return y;
}

function conv3p2(x, cin, H, W, w, b, cout) {           // 3 x 3, passo 2: a sobra de borda fica só no fim, como no treino
  const h = H >> 1, l = W >> 1, hl = h * l, HW = H * W, y = new Float32Array(cout * hl);
  for (let co = 0; co < cout; co++) {
    const yo = co * hl;
    y.fill(b[co], yo, yo + hl);
    for (let ci = 0; ci < cin; ci++) {
      const xo = ci * HW, wo = (co * cin + ci) * 9;
      for (let k = 0; k < 9; k++) {
        const p = w[wo + k], ky = (k / 3) | 0, kx = k % 3;
        if (p === 0) continue;
        for (let yy = 0; yy < h; yy++) {
          const iy = 2 * yy + ky;
          if (iy >= H) continue;
          for (let xx = 0; xx < l; xx++) { const ix = 2 * xx + kx; if (ix < W) y[yo + yy * l + xx] += p * x[xo + iy * W + ix]; }
        }
      }
    }
  }
  return y;
}

function conv1(x, cin, HW, w, b, cout) {
  const y = new Float32Array(cout * HW);
  for (let co = 0; co < cout; co++) {
    const yo = co * HW;
    y.fill(b[co], yo, yo + HW);
    for (let ci = 0; ci < cin; ci++) { const p = w[co * cin + ci], xo = ci * HW; for (let i = 0; i < HW; i++) y[yo + i] += p * x[xo + i]; }
  }
  return y;
}

function densa(x, w, b, cin, cout) {
  const y = Float32Array.from(b);
  for (let i = 0; i < cin; i++) { const v = x[i]; if (v !== 0) for (let j = 0; j < cout; j++) y[j] += v * w[i * cout + j]; }
  return y;
}

function norma(x, C, HW) {                              // por grupos de canais: média zero, variância um
  const y = new Float32Array(x.length), porGrupo = C / 4, n = porGrupo * HW;
  for (let g = 0; g < 4; g++) {
    const a = g * n, z = a + n;
    let m = 0; for (let i = a; i < z; i++) m += x[i]; m /= n;
    let v = 0; for (let i = a; i < z; i++) { const d = x[i] - m; v += d * d; }
    const r = 1 / Math.sqrt(v / n + 1e-5);
    for (let i = a; i < z; i++) y[i] = (x[i] - m) * r;
  }
  return y;
}

const relu = (x) => { for (let i = 0; i < x.length; i++) if (x[i] < 0) x[i] = 0; return x; };

function desce(x, C, H, W) {
  const h = H >> 1, l = W >> 1, y = new Float32Array(C * h * l);
  for (let c = 0; c < C; c++) for (let yy = 0; yy < h; yy++) for (let xx = 0; xx < l; xx++) {
    const i = c * H * W + 2 * yy * W + 2 * xx;
    y[c * h * l + yy * l + xx] = 0.25 * (x[i] + x[i + 1] + x[i + W] + x[i + W + 1]);
  }
  return y;
}

function sobe(x, C, H, W) {
  const y = new Float32Array(C * 4 * H * W), L = 2 * W;
  for (let c = 0; c < C; c++) for (let yy = 0; yy < H; yy++) for (let xx = 0; xx < W; xx++) {
    const v = x[c * H * W + yy * W + xx], o = c * 4 * H * W + 2 * yy * L + 2 * xx;
    y[o] = v; y[o + 1] = v; y[o + L] = v; y[o + L + 1] = v;
  }
  return y;
}

/** Tira o ponto solto: um ponto sem nenhum vizinho, nem na diagonal. Quem borda também tira. */
export function limpa(d) {
  const y = Uint8Array.from(d);
  for (let r = 0; r < 32; r++) for (let c = 0; c < 32; c++) if (d[r * 32 + c]) {
    let vizinhos = 0;
    for (let dr = -1; dr <= 1; dr++) for (let dc = -1; dc <= 1; dc++) if ((dr || dc) && r + dr >= 0 && r + dr < 32 && c + dc >= 0 && c + dc < 32) vizinhos += d[(r + dr) * 32 + c + dc];
    if (!vizinhos) y[r * 32 + c] = 0;
  }
  return y;
}

export class Bordadeira {
  /** info: o modelo.json. bin: o modelo.bin, como ArrayBuffer. */
  constructor(info, bin) {
    this.info = info; this.t = {}; this.chars = [...info.chars];
    for (const x of info.tensores) {
      const n = x.forma.reduce((a, b) => a * b, 1);
      if (x.tipo === 'i8') { const q = new Int8Array(bin, x.inicio, n), f = new Float32Array(n); for (let i = 0; i < n; i++) f[i] = q[i] * x.escala; this.t[x.nome] = f; }
      else this.t[x.nome] = new Float32Array(bin.slice(x.inicio, x.inicio + n * 4));
    }
    [this.c0, this.c1, this.c2] = info.config.c; this.d = info.config.cond; this.nz = info.config.z;
  }

  /** O que a rede sabe de fora: que letra é, com que sinal, em que estilo, e quanto do pano falta. */
  condicao(base, sinal, z, falta) {
    const t = this.t, d = this.d, tracos = new Float32Array(16);
    for (let k = 0; k < 8; k++) { const fr = falta * 2 ** k * Math.PI; tracos[k] = Math.sin(fr); tracos[8 + k] = Math.cos(fr); }
    const e = densa(z, t['estilo.w'], t['estilo.b'], this.nz, d), f = densa(tracos, t['falta.w'], t['falta.b'], 16, d), c = new Float32Array(d);
    for (let j = 0; j < d; j++) c[j] = t.base[base * d + j] + t.sinal[sinal * d + j] + e[j] + f[j];
    return relu(densa(relu(densa(relu(c), t['c1.w'], t['c1.b'], d, d)), t['c2.w'], t['c2.b'], d, d));
  }

  bloco(nome, x, cin, cout, H, W, cond) {
    const t = this.t, HW = H * W;
    let h = conv3(relu(norma(x, cin, HW)), cin, H, W, t[nome + '.a.w'], t[nome + '.a.b'], cout);
    const f = densa(cond, t[nome + '.f.w'], t[nome + '.f.b'], this.d, 2 * cout);
    h = norma(h, cout, HW);
    for (let c = 0; c < cout; c++) { const g = 1 + f[c], b = f[cout + c], o = c * HW; for (let i = 0; i < HW; i++) { const v = h[o + i] * g + b; h[o + i] = v > 0 ? v : 0; } }
    h = conv3(h, cout, H, W, t[nome + '.b.w'], t[nome + '.b.b'], cout);
    const s = t[nome + '.s.w'] ? conv1(x, cin, HW, t[nome + '.s.w'], t[nome + '.s.b'], cout) : x;
    for (let i = 0; i < h.length; i++) h[i] += s[i];
    return h;
  }

  atencao(x, C, HW) {                                   // cada pedaço do desenho olha para todos os outros
    const t = this.t, n = norma(x, C, HW), tok = new Float32Array(C), q = [], k = [], v = [];
    for (let p = 0; p < HW; p++) {
      for (let c = 0; c < C; c++) tok[c] = n[c * HW + p] + t['at.pos'][p * C + c];
      q.push(densa(tok, t['at.q.w'], t['at.q.b'], C, C)); k.push(densa(tok, t['at.k.w'], t['at.k.b'], C, C)); v.push(densa(tok, t['at.v.w'], t['at.v.b'], C, C));
    }
    const y = Float32Array.from(x), pesos = new Float32Array(HW), junto = new Float32Array(C), raiz = Math.sqrt(C);
    for (let p = 0; p < HW; p++) {
      let maior = -Infinity, soma = 0;
      for (let o = 0; o < HW; o++) { let s = 0; for (let c = 0; c < C; c++) s += q[p][c] * k[o][c]; pesos[o] = s / raiz; if (pesos[o] > maior) maior = pesos[o]; }
      for (let o = 0; o < HW; o++) { pesos[o] = Math.exp(pesos[o] - maior); soma += pesos[o]; }
      junto.fill(0);
      for (let o = 0; o < HW; o++) { const a = pesos[o] / soma; for (let c = 0; c < C; c++) junto[c] += a * v[o][c]; }
      const sai = densa(junto, t['at.o.w'], t['at.o.b'], C, C);
      for (let c = 0; c < C; c++) y[c * HW + p] += sai[c];
    }
    return y;
  }

  /** pano: +1 ponto, -1 vazio, 0 em aberto. aberto: 1 onde ainda não decidiu. Devolve, para cada ponto, o palpite de levar linha. */
  aplicar(pano, aberto, cond) {
    const t = this.t, { c0, c1, c2 } = this, x = new Float32Array(2048);
    x.set(pano, 0); x.set(aberto, 1024);
    const h1 = this.bloco('b1', conv3(x, 2, 32, 32, t['entra.w'], t['entra.b'], c0), c0, c0, 32, 32, cond);
    const h2 = this.bloco('b2', desce(h1, c0, 32, 32), c0, c1, 16, 16, cond);
    const h3 = this.bloco('b4', this.atencao(this.bloco('b3', desce(h2, c1, 16, 16), c1, c2, 8, 8, cond), c2, 64), c2, c2, 8, 8, cond);
    const s2 = conv1(sobe(h3, c2, 8, 8), c2, 256, t['sobe2.w'], t['sobe2.b'], c1);
    for (let i = 0; i < s2.length; i++) s2[i] += h2[i];
    const u2 = this.bloco('b5', s2, c1, c1, 16, 16, cond);
    const s1 = conv1(sobe(u2, c1, 16, 16), c1, 1024, t['sobe1.w'], t['sobe1.b'], c0);
    for (let i = 0; i < s1.length; i++) s1[i] += h1[i];
    const u1 = this.bloco('b6', s1, c0, c0, 32, 32, cond);
    return conv1(relu(norma(u1, c0, 1024)), c0, 1024, t['sai.w'], t['sai.b'], 1);
  }

  /** O leitor: recebe um desenho de 32 x 32 (zeros e uns) e devolve a nota de cada letra. */
  notas(desenho) {
    const t = this.t, x = new Float32Array(1024);
    for (let i = 0; i < 1024; i++) x[i] = desenho[i] * 2 - 1;
    let h = relu(conv3(x, 1, 32, 32, t['L.c0.w'], t['L.c0.b'], 16));
    h = relu(conv3p2(h, 16, 32, 32, t['L.c1.w'], t['L.c1.b'], 32));
    h = relu(conv3p2(h, 32, 16, 16, t['L.c2.w'], t['L.c2.b'], 64));
    h = relu(conv3p2(h, 64, 8, 8, t['L.c3.w'], t['L.c3.b'], 96));
    const m = new Float32Array(96);
    for (let c = 0; c < 96; c++) { let s = 0; for (let i = 0; i < 16; i++) s += h[c * 16 + i]; m[c] = s / 16; }
    return densa(m, t['L.d.w'], t['L.d.b'], 96, this.chars.length);
  }

  le(desenho) { const n = this.notas(desenho); let m = 0; for (let i = 1; i < n.length; i++) if (n[i] > n[m]) m = i; return m; }

  /** Um estilo novo: um ponto sorteado no mapa de estilos que a rede aprendeu. */
  estiloNovo(sorte, tau = this.info.amostra.tau) {
    const { media, raiz } = this.info.estilo, e = media.map(() => normal(sorte));
    return Float32Array.from(media, (m, i) => m + tau * raiz[i].reduce((s, r, j) => s + r * e[j], 0));
  }

  /** Borda uma letra, um passo de cada vez: começa com o pano todo em aberto e, a cada passo, fecha os pontos de que tem mais certeza. */
  *bordando(letra, z, sorte, opcoes = this.info.amostra) {
    const { passos, calor, vies } = opcoes, base = this.info.base_de[letra], sinal = this.info.sinal_de[letra];
    const pano = new Float32Array(1024), aberto = new Float32Array(1024).fill(1);
    let quantos = 1024;
    for (let t = 0; t < passos; t++) {
      const palpite = this.aplicar(pano, aberto, this.condicao(base, sinal, z, quantos / 1024));
      const fica = t < passos - 1 ? Math.floor(1024 * Math.cos(Math.PI / 2 * (t + 1) / passos)) : 0, frio = calor * (1 - (t + 1) / passos), fila = [];
      for (let i = 0; i < 1024; i++) if (aberto[i]) {
        const p = 1 / (1 + Math.exp(-(palpite[i] + vies))), ponto = sorte() < p;
        palpite[i] = p;
        fila.push({ i, ponto, certeza: (ponto ? p : 1 - p) + frio * gumbel(sorte) });
      } else palpite[i] = pano[i] > 0 ? 1 : 0;
      fila.sort((a, b) => a.certeza - b.certeza);
      for (let k = fica; k < fila.length; k++) { pano[fila[k].i] = fila[k].ponto ? 1 : -1; aberto[fila[k].i] = 0; }
      quantos = Math.min(fica, fila.length);
      yield { t, passos, pano, palpite, aberto };
    }
    return limpa(Uint8Array.from(pano, (v) => (v > 0 ? 1 : 0)));
  }

  /** A letra inteira de uma vez. aoPasso(t, pano, palpite, aberto) é chamado a cada passo. */
  borda(letra, z, sorte, aoPasso, opcoes = this.info.amostra) {
    const g = this.bordando(letra, z, sorte, opcoes);
    let r;
    while (!(r = g.next()).done) if (aoPasso) aoPasso(r.value.t, r.value.pano, r.value.palpite, r.value.aberto);
    return r.value;
  }

  /** Borda e confere: se o leitor não reconhece a letra, borda de novo (até `tentativas` vezes). */
  bordaConferindo(letra, z, sorte, aoPasso) {
    let desenho, lida = false, vez = 0;
    while (vez < this.info.amostra.tentativas && !lida) { vez++; desenho = this.borda(letra, z, sorte, aoPasso && ((t, a, b, c) => aoPasso(t, a, b, c, vez))); lida = this.le(desenho) === letra; }
    return { desenho, vezes: vez, lida };
  }
}

export async function carregar(pasta = './modelo/') {
  const [info, bin] = await Promise.all([fetch(pasta + 'modelo.json').then((r) => r.json()), fetch(pasta + 'modelo.bin').then((r) => r.arrayBuffer())]);
  return new Bordadeira(info, bin);
}
