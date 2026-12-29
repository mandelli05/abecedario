// npm test
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { Bordadeira, sorteio } from '../js/bordadeira.js';

const raiz = new URL('..', import.meta.url);
const info = JSON.parse(readFileSync(new URL('modelo/modelo.json', raiz), 'utf8')), buf = readFileSync(new URL('modelo/modelo.bin', raiz));
const b = new Bordadeira(info, buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength));
const ref = JSON.parse(readFileSync(new URL('testes/referencia.json', raiz), 'utf8'));
const maiorDiferenca = (a, c) => a.reduce((m, v, i) => Math.max(m, Math.abs(v - c[i])), 0);

test('a rede do navegador dá os mesmos números da rede do treino', () => {
  const cond = b.condicao(info.base_de[ref.letra], info.sinal_de[ref.letra], Float32Array.from(ref.z), ref.falta);
  const palpite = b.aplicar(Float32Array.from(ref.pano), Float32Array.from(ref.aberto), cond);
  assert.equal(palpite.length, 1024);
  assert.ok(maiorDiferenca(palpite, ref.logits) < 0.01, `diferença de ${maiorDiferenca(palpite, ref.logits)}`);
});

test('o leitor do navegador dá as mesmas notas do leitor do treino', () => {
  const notas = b.notas(Uint8Array.from(ref.desenho));
  assert.ok(maiorDiferenca(notas, ref.leitura) < 0.01, `diferença de ${maiorDiferenca(notas, ref.leitura)}`);
  assert.equal(b.le(Uint8Array.from(ref.desenho)), ref.e);
});

test('a mesma semente borda a mesma letra', () => {
  const z = b.estiloNovo(sorteio(5)), letra = b.chars.indexOf('M');
  const um = b.borda(letra, z, sorteio(9)), dois = b.borda(letra, z, sorteio(9)), outro = b.borda(letra, z, sorteio(10));
  assert.deepEqual([...um], [...dois]);
  assert.notDeepEqual([...um], [...outro]);
  assert.ok(um.reduce((s, v) => s + v, 0) > 30, 'a letra tem linha');
});

test('a cada passo o pano fecha mais, e fecha tudo no fim', () => {
  const abertos = [];
  b.borda(b.chars.indexOf('A'), b.estiloNovo(sorteio(2)), sorteio(3), (t, pano, palpite, aberto) => abertos.push(aberto.reduce((s, v) => s + v, 0)));
  assert.equal(abertos.length, info.amostra.passos);
  assert.ok(abertos.every((v, i) => i === 0 || v < abertos[i - 1]));
  assert.equal(abertos[abertos.length - 1], 0);
});

test('num alfabeto novo, o leitor reconhece quase todas as letras conferidas', () => {
  const z = b.estiloNovo(sorteio(11)), sorte = sorteio(12), nome = [...'MARIAJOÃOÇ'];
  const feitas = nome.map((c) => b.bordaConferindo(b.chars.indexOf(c), z, sorte));
  assert.ok(feitas.filter((f) => f.lida).length >= nome.length - 1);
  assert.ok(feitas.every((f) => f.vezes >= 1 && f.vezes <= info.amostra.tentativas));
});
