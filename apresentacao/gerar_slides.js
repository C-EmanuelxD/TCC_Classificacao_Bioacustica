// Gera a apresentação da defesa (defesa_tcc.pptx) e o roteiro de fala (roteiro_fala.md).
// Uso: node gerar_slides.js   (na pasta apresentacao; antes, rode gerar_imagens.py)
//
// Feito para importar no Canva: gráficos e tabelas são desenhados com formas e caixas de texto
// (o Canva ignora gráficos nativos do PowerPoint), cores em hex, posições explícitas, sem
// placeholders nem campos automáticos. Números: monografia_final_overleaf.txt (tabela indicada
// ao lado de cada bloco) e Final/codigo/avaliacoes_v2/<id>/metricas.json (ver conferir_slides.py).
'use strict';
const fs = require('fs');
const path = require('path');
const pptxgen = require('pptxgenjs');

const DIR = __dirname;
const IMG = (n) => path.join(DIR, 'imagens', n);
const DADOS = JSON.parse(fs.readFileSync(IMG('dados_slides.json'), 'utf8'));
const V2 = path.join(DIR, '..', 'Final', 'codigo', 'avaliacoes_v2');
// AUC exata no recorte Perch (auc_203), lida dos resultados do protocolo de campo
const auc = (id) => JSON.parse(fs.readFileSync(path.join(V2, id, 'metricas.json'), 'utf8').replace(/\bNaN\b/g, 'null')).auc_203;

const pres = new pptxgen();
pres.layout = 'LAYOUT_WIDE'; // 13,333 x 7,5 pol.
pres.author = 'Carlos Emanuel Izidoro Barbosa';
pres.title = 'Identificação acústica de espécies silvestres';
pres.subject = 'Defesa de TCC, UEM, 2026';

const F = { titulo: 'Noto Serif', corpo: 'Noto Sans' };
// Paleta verde clara. Os nomes antigos foram mantidos: "azul" é o verde principal dos dados,
// "aqua" o verde escuro, "claro" o verde claro e "laranja" o único acento quente (âmbar).
const COR = {
  tinta: '1D3B2F', texto: '2E3A33', sec: '4F5E55', muda: '6E7F74',
  filete: 'C6DCCD', grade: 'E4EEE8', caixa: 'F1F7F3', realce: 'E3F1E8',
  azul: '2E8B5E', laranja: 'C8862A', aqua: '1D5E43', claro: '9BD3B0', cinzaDado: 'B4B2A9',
  fundoClaro: 'E8F3EC', branco: 'FFFFFF',
};
const SW = 13.333, MX = 0.6, CW = SW - 2 * MX;
const ROTEIRO = [];

// ---------------------------------------------------------------- texto
// Marcação mínima: *itálico*, **negrito**, \n quebra de parágrafo.
function md(str, base) {
  const runs = [];
  // número e unidade nunca se separam na quebra de linha
  const linhas = String(str).replace(/(\d) (s|h|min|kHz|Hz|dB|GB|pp)(?![\wÀ-ú])/g, '$1 $2').split('\n');
  linhas.forEach((linha, li) => {
    let partes = linha.split(/(\*\*\*[^*]+\*\*\*|\*\*[^*]+\*\*|\*[^*]+\*)/).filter((p) => p !== '');
    if (partes.length === 0) partes = [' '];
    partes.forEach((p, pi) => {
      const o = Object.assign({}, base);
      let t = p;
      if (/^\*\*\*[^*]+\*\*\*$/.test(p)) { t = p.slice(3, -3); o.bold = true; o.italic = true; }
      else if (/^\*\*[^*]+\*\*$/.test(p)) { t = p.slice(2, -2); o.bold = true; }
      else if (/^\*[^*]+\*$/.test(p)) { t = p.slice(1, -1); o.italic = true; }
      if (pi === partes.length - 1 && li < linhas.length - 1) o.breakLine = true;
      runs.push({ text: t, options: o });
    });
  });
  return runs;
}

function T(s, str, o) {
  const run = {
    fontFace: o.font || F.corpo, fontSize: o.fs || 14, color: o.cor || COR.texto,
    bold: !!o.bold, italic: !!o.italic,
  };
  if (o.psa !== undefined) run.paraSpaceAfter = o.psa;
  s.addText(md(str, run), {
    x: o.x, y: o.y, w: o.w, h: o.h, isTextBox: true,
    margin: o.margin !== undefined ? o.margin : 0,
    align: o.align || 'left', valign: o.valign || 'top',
    fontFace: run.fontFace, fontSize: run.fontSize, color: run.color,
    lineSpacingMultiple: o.lsm || 1.0, paraSpaceAfter: o.psa || 0,
    objectName: o.nome,
  });
}

// ---------------------------------------------------------------- formas
function rect(s, x, y, w, h, cor, o = {}) {
  const forma = o.raio ? pres.shapes.ROUNDED_RECTANGLE : pres.shapes.RECTANGLE;
  const op = {
    x, y, w, h, fill: { color: cor },
    line: o.borda ? { color: o.borda, width: o.bl || 0.75, dashType: o.tracejado ? 'dash' : 'solid' } : { type: 'none' },
  };
  if (o.raio) op.rectRadius = o.raio;
  if (o.transp !== undefined) op.fill.transparency = o.transp;
  s.addShape(forma, op);
}
function circulo(s, cx, cy, d, cor, o = {}) {
  s.addShape(pres.shapes.OVAL, {
    x: cx - d / 2, y: cy - d / 2, w: d, h: d, fill: { color: o.vazio ? COR.branco : cor },
    line: { color: o.vazio ? cor : (o.borda || COR.branco), width: o.bl || 1.25 },
  });
}
function linha(s, x1, y1, x2, y2, cor, larg, o = {}) {
  s.addShape(pres.shapes.LINE, {
    x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1), h: Math.abs(y2 - y1),
    flipH: x2 < x1, flipV: y2 < y1,
    line: { color: cor, width: larg, dashType: o.tracejado ? 'dash' : 'solid', endArrowType: o.seta ? 'triangle' : undefined },
  });
}
const seta = (s, x1, y1, x2, y2, o = {}) => linha(s, x1, y1, x2, y2, o.cor || COR.muda, o.larg || 1.5, Object.assign({ seta: true }, o));

function caixa(s, x, y, w, h, texto, o = {}) {
  rect(s, x, y, w, h, o.fundo || COR.caixa, { raio: 0.06, borda: o.borda });
  T(s, texto, { x: x + 0.1, y, w: w - 0.2, h, fs: o.fs || 13, cor: o.cor || COR.texto, align: o.align || 'center', valign: 'middle', lsm: 1.05 });
}

const fmt = (v, c = 3) => (v < 0 ? '−' : '') + Math.abs(v).toFixed(c).replace('.', ',');
const pct = (v) => String(v).replace('.', ',') + '%';

// ---------------------------------------------------------------- moldura dos slides
let numero = 0;
function novo(titulo, lead, o = {}) {
  const s = pres.addSlide();
  s.background = { color: COR.branco };
  numero += 1;
  const rotulo = o.apoio || String(numero).padStart(2, '0');
  T(s, titulo, { x: MX, y: 0.42, w: CW - 1.0, h: 0.62, font: F.titulo, fs: 28, bold: true, cor: COR.tinta, valign: 'middle', nome: 'titulo' });
  T(s, rotulo, { x: SW - MX - 0.9, y: 0.5, w: 0.9, h: 0.4, fs: 12, cor: COR.muda, align: 'right', valign: 'middle', nome: 'numero' });
  if (lead) T(s, lead, { x: MX, y: 1.1, w: CW, h: 0.62, fs: 16, cor: COR.sec, lsm: 1.05, nome: 'abertura' });
  return s;
}
function rodape(s, texto) {
  T(s, texto, { x: MX, y: 6.98, w: CW, h: 0.3, fs: 11, cor: COR.muda, valign: 'middle', nome: 'fonte' });
}
function notas(s, titulo, texto) {
  s.addNotes(texto);
  ROTEIRO.push({ n: numero, titulo, texto });
}
// capa, divisórias e encerramento: fundo verde muito claro com a faixa de espectrograma real
function escuro(o = {}) {
  const s = pres.addSlide();
  s.background = { color: COR.fundoClaro };
  numero += 1;
  const h = SW / (4000 / 760);
  s.addImage({ path: IMG('capa_faixa.jpg'), x: 0, y: 7.5 - h, w: SW, h, altText: 'Espectrograma de um minuto de paisagem sonora do Pantanal (local S19)' });
  return s;
}

// ---------------------------------------------------------------- tabela (filetes horizontais)
function tabela(s, o) {
  const fs = o.fs || 13, hl = o.hl || 0.38, hc = o.hc || hl;
  const al = (i) => (o.alin ? o.alin[i] : (i === 0 ? 'left' : 'center'));
  const w = o.cols.reduce((a, b) => a + b, 0);
  const marg = [0, 5, 0, 5];
  let y = o.y;
  linha(s, o.x, y, o.x + w, y, COR.sec, 1.25);
  let x = o.x;
  o.cab.forEach((c, i) => {
    T(s, c, { x, y, w: o.cols[i], h: hc, fs, bold: true, cor: COR.tinta, align: al(i), valign: 'middle', margin: marg, lsm: 0.95 });
    x += o.cols[i];
  });
  y += hc;
  linha(s, o.x, y, o.x + w, y, COR.sec, 0.75);
  o.linhas.forEach((ln) => {
    if (ln.grupo) {
      const hg = ln.h || hl * 0.85;
      T(s, ln.grupo, { x: o.x, y, w, h: hg, fs: fs - 1, italic: true, cor: COR.sec, valign: 'middle', margin: marg });
      y += hg;
      return;
    }
    if (ln.sep) { linha(s, o.x, y, o.x + w, y, COR.grade, 0.75); return; }
    const cel = ln.c || ln;
    const h = ln.h || hl;
    if (ln.realce) rect(s, o.x, y, w, h, COR.realce);
    x = o.x;
    cel.forEach((c, i) => {
      T(s, c, { x, y, w: o.cols[i], h, fs, cor: i === 0 ? COR.tinta : COR.texto, align: al(i), valign: 'middle', margin: marg, lsm: 0.95 });
      x += o.cols[i];
    });
    y += h;
  });
  linha(s, o.x, y, o.x + w, y, COR.sec, 1.25);
  return y;
}

// ---------------------------------------------------------------- gráficos com formas
function eixoX(s, o, ticks, fmtT, rotulo) {
  // grade vertical + rótulos dos ticks abaixo da área
  ticks.forEach((t) => {
    const xx = o.px(t);
    linha(s, xx, o.y, xx, o.y + o.h, COR.grade, 0.75);
    T(s, fmtT(t), { x: xx - 0.4, y: o.y + o.h + 0.04, w: 0.8, h: 0.26, fs: 12, cor: COR.sec, align: 'center' });
  });
  if (rotulo) T(s, rotulo, { x: o.x, y: o.y + o.h + 0.32, w: o.w, h: 0.28, fs: 13, cor: COR.sec, align: 'center' });
}

function barrasH(s, o) {
  const n = o.itens.length, rowH = o.h / n, bh = rowH * (o.esp || 0.62);
  const cx = o.x + o.rotW + 0.12, cw = o.w - o.rotW - 0.12 - (o.folga || 0.75);
  const px = (v) => cx + (v - o.vmin) / (o.vmax - o.vmin) * cw;
  eixoX(s, { x: cx, y: o.y, w: cw, h: o.h, px }, o.ticks, o.fmtT || ((t) => fmt(t, 1)), o.rotEixo);
  linha(s, px(o.vmin), o.y, px(o.vmin), o.y + o.h, COR.filete, 1);
  o.itens.forEach((it, i) => {
    const yy = o.y + i * rowH;
    T(s, it.rot, { x: o.x, y: yy, w: o.rotW, h: rowH, fs: o.fs || 13, cor: it.rotCor || COR.texto, align: 'right', valign: 'middle', bold: it.negrito });
    const larg = Math.max(0.02, px(it.v) - px(o.vmin));
    rect(s, px(o.vmin), yy + (rowH - bh) / 2, larg, bh, it.cor || COR.azul);
    T(s, it.txt || fmt(it.v), { x: px(it.v) + 0.08, y: yy, w: 0.9, h: rowH, fs: o.fs || 13, cor: COR.tinta, valign: 'middle', bold: it.negrito });
  });
  return px;
}

function escada(s, o) {
  const n = o.linhas.length, rowH = o.h / n;
  const cx = o.x + o.rotW + 0.15, cw = o.w - o.rotW - 0.15 - 0.75;
  const px = (v) => cx + (v - o.vmin) / (o.vmax - o.vmin) * cw;
  // faixa do E2
  if (o.faixa) {
    const [a, b] = o.faixa;
    rect(s, px(a), o.y, Math.max(0.03, px(b) - px(a)), o.h, COR.grade);
    linha(s, px(a), o.y, px(a), o.y + o.h, COR.sec, 0.75);
    linha(s, px(b), o.y, px(b), o.y + o.h, COR.sec, 0.75);
    T(s, o.faixaRot, { x: px(a) - 4.1, y: o.y - 0.34, w: 4.05, h: 0.3, fs: 12, cor: COR.sec, align: 'right', valign: 'middle' });
  }
  eixoX(s, { x: cx, y: o.y, w: cw, h: o.h, px }, o.ticks, (t) => fmt(t, 2), o.rotEixo);
  const d = Math.min(0.2, rowH * 0.36);
  o.linhas.forEach((ln, i) => {
    const yc = o.y + i * rowH + rowH / 2;
    T(s, ln.rot, { x: o.x, y: yc - rowH / 2, w: o.rotW, h: rowH, fs: o.fs || 13, cor: COR.texto, align: 'right', valign: 'middle' });
    const off = [-rowH * 0.17, 0, rowH * 0.17];
    const pts = ln.v.map((v, k) => (v === null ? null : [px(v), yc + off[k]])).filter(Boolean);
    for (let k = 1; k < pts.length; k++) linha(s, pts[k - 1][0], pts[k - 1][1], pts[k][0], pts[k][1], COR.filete, 2);
    ln.v.forEach((v, k) => { if (v !== null) marcador(s, px(v), yc + off[k], d, ESTADOS[k]); });
    const ult = ln.v.filter((v) => v !== null).slice(-1)[0];
    T(s, fmt(ult), { x: cx + cw + 0.12, y: yc - rowH / 2, w: 0.7, h: rowH, fs: o.fs || 13, cor: COR.tinta, valign: 'middle', bold: ln.negrito });
  });
  return px;
}

// estados ordenados (bruto, pós, fusão): rampa de verde e forma diferente em cada um
const ESTADOS = [
  { cor: COR.azul, forma: 'vazio' }, { cor: COR.azul, forma: 'cheio' }, { cor: COR.aqua, forma: 'quadrado' },
];
function marcador(s, cx, cy, d, e) {
  if (e.forma === 'quadrado') rect(s, cx - d / 2, cy - d / 2, d, d, e.cor);
  else circulo(s, cx, cy, d, e.cor, { vazio: e.forma === 'vazio', bl: e.forma === 'vazio' ? 2 : 1.25 });
}

function legenda(s, x, y, itens, o = {}) {
  let xx = x;
  itens.forEach(([cor, txt, w, forma]) => {
    if (forma) marcador(s, xx + 0.09, y + 0.15, 0.18, { cor, forma });
    else if (o.quadrado) rect(s, xx, y + 0.07, 0.16, 0.16, cor);
    else circulo(s, xx + 0.08, y + 0.15, 0.16, cor);
    T(s, txt, { x: xx + 0.26, y, w: w - 0.26, h: 0.3, fs: 13, cor: COR.sec, valign: 'middle' });
    xx += w;
  });
}

// frase de conclusão ou painel de destaque, com letra de leitura confortável
function painel(s, x, y, w, h, txt, o = {}) {
  rect(s, x, y, w, h, o.fundo || COR.realce, { raio: 0.05 });
  T(s, txt, { x: x + 0.25, y, w: w - 0.5, h, fs: o.fs || 17, cor: COR.tinta, valign: 'middle', lsm: 1.08, bold: o.bold });
}

function destaque(s, x, y, w, num, rot, o = {}) {
  T(s, num, { x, y, w, h: o.hn || 0.85, font: F.titulo, fs: o.fsn || 44, bold: true, cor: o.cor || COR.azul, valign: 'bottom' });
  T(s, rot, { x, y: y + (o.hn || 0.85) + 0.06, w, h: o.hr || 0.9, fs: o.fs || 14, cor: COR.sec, lsm: 1.05 });
}

// ================================================================== SLIDES
// ---------------------------------------------------------------- 1 capa
{
  const s = escuro();
  T(s, 'Universidade Estadual de Maringá\nCentro de Tecnologia, Departamento de Informática\nBacharelado em Ciência da Computação',
    { x: 0.7, y: 0.5, w: 8, h: 0.8, fs: 12, cor: COR.sec, lsm: 1.05 });
  T(s, 'Trabalho de Conclusão de Curso\nMaringá, 1º de dezembro de 2026', { x: SW - 0.7 - 4.5, y: 0.5, w: 4.5, h: 0.55, fs: 12, cor: COR.sec, align: 'right', lsm: 1.05 });
  T(s, 'Identificação acústica de espécies silvestres', { x: 0.7, y: 1.55, w: 12, h: 0.75, font: F.titulo, fs: 36, bold: true, cor: COR.tinta, valign: 'middle' });
  T(s, 'uma análise comparativa de modelos computacionais de aprendizado de máquina', { x: 0.7, y: 2.3, w: 12, h: 0.5, font: F.titulo, fs: 20, cor: COR.sec, valign: 'middle' });
  T(s, 'Carlos Emanuel Izidoro Barbosa', { x: 0.7, y: 3.2, w: 8, h: 0.42, fs: 20, bold: true, cor: COR.tinta, valign: 'middle' });
  T(s, 'Orientador: Prof. Dr. Yandre Maldonado e Gomes da Costa\nBanca: Prof. Dr. Franklin Cesar Flores e Profa. Dra. Sandra Cossul',
    { x: 0.7, y: 3.7, w: 10, h: 0.66, fs: 14, cor: COR.sec, lsm: 1.1 });
  notas(s, 'Capa', 'Bom dia. Sou o Carlos Emanuel e vou apresentar meu trabalho de conclusão de curso, orientado pelo professor Yandre. O tema é a identificação de espécies silvestres pelo som, comparando modelos de aprendizado de máquina sobre gravações do Pantanal. A faixa na parte de baixo é um espectrograma real de paisagem sonora da base do desafio. O trabalho foi feito em duas fases, e vou mostrar as duas: a primeira em gravações focais e a segunda em paisagens sonoras de campo.');
}

// ---------------------------------------------------------------- 2 PAM
{
  const s = novo('Monitoramento acústico passivo', 'Gravadores autônomos registram a paisagem sonora por longos períodos, sem interferir nos animais. O gargalo passa a ser a análise.');
  const w = (CW - 2 * 0.5) / 3;
  [
    ['1 milhão', 'de espécies em risco de extinção, segundo a IPBES (2019)'],
    ['127.104', 'trechos de 5 s sem rótulo na base do desafio'],
    ['234', 'classes de aves, anfíbios, mamíferos, répteis e insetos'],
  ].forEach(([n, r], i) => destaque(s, MX + i * (w + 0.5), 1.85, w, n, r, { fsn: 40, hn: 0.8, hr: 0.7, fs: 15 }));
  const hi = CW / (3600 / 560);
  s.addImage({ path: IMG('tira_60s.jpg'), x: MX, y: 3.75, w: CW, h: hi, altText: 'Espectrograma de paisagem sonora' });
  T(s, 'Cada traço claro é um som: frequência na vertical, de 0 a 16 kHz, e tempo na horizontal.', { x: MX, y: 3.75 + hi + 0.08, w: CW, h: 0.34, fs: 14, cor: COR.sec });
  rodape(s, 'Fontes: IPBES (2019); Aide et al. (2013); Kaggle, BirdCLEF+ 2026.');
  notas(s, 'Monitoramento acústico passivo', 'O ponto de partida é a conservação. Segundo a IPBES, cerca de um milhão de espécies correm risco de extinção, e acompanhar populações exige dados contínuos, num Pantanal de acesso físico difícil em boa parte do ano. O monitoramento acústico passivo resolve a coleta: gravadores autônomos registram a paisagem sonora por longos períodos, sem interferir nos animais, e o som indica a presença de muitas espécies. O gargalo passa a ser a análise: só o conjunto sem rótulo do desafio tem 127.104 trechos de cinco segundos, com chuva, vento e vocalizações sobrepostas. Na tira, cada traço claro é um som; o eixo vertical é a frequência e o horizontal, o tempo.');
}

// ---------------------------------------------------------------- 3 focal x campo
{
  const s = novo('Gravação focal e paisagem sonora', 'A maior parte dos dados rotulados é focal, mas o uso real é em gravadores fixos, em locais diferentes dos de treino.');
  const w = 5.9, h = w / 2.5, y = 1.95, x2 = MX + CW - w;
  s.addImage({ path: IMG('focal_5s.jpg'), x: MX, y, w, h, altText: 'Espectrograma de 5 s de uma gravação focal de Antrostomus rufus' });
  s.addImage({ path: IMG('campo_5s.jpg'), x: x2, y, w, h, altText: 'Espectrograma de 5 s de paisagem sonora' });
  T(s, 'Gravação focal', { x: MX, y: y + h + 0.15, w, h: 0.4, fs: 18, bold: true, cor: COR.tinta });
  T(s, 'Uma espécie dominante e um rótulo para a gravação inteira.', { x: MX, y: y + h + 0.58, w, h: 0.6, fs: 16, cor: COR.texto, lsm: 1.05 });
  T(s, 'Paisagem sonora', { x: x2, y: y + h + 0.15, w, h: 0.4, fs: 18, bold: true, cor: COR.tinta });
  T(s, 'Várias espécies, ruído e um rótulo fraco, que vale para o trecho inteiro.', { x: x2, y: y + h + 0.58, w, h: 0.6, fs: 16, cor: COR.texto, lsm: 1.05 });
  painel(s, MX, 5.95, CW, 0.75, 'Treinar com o primeiro tipo e usar no segundo é uma mudança de domínio.');
  rodape(s, 'Fonte: o autor (2026); gravação focal de Samuel Lopes Oliveira (Xeno-canto XC141508, CC BY-NC-SA); paisagem sonora da base do desafio. Mel de 0 a 16 kHz.');
  notas(s, 'Gravação focal e paisagem sonora', 'Aqui está a diferença central do trabalho. À esquerda, uma gravação focal de joão-corta-pau, do acervo Xeno-canto: alguém apontou o microfone para um indivíduo, a espécie domina o áudio e o rótulo vale para a gravação inteira. À direita, cinco segundos de um gravador fixo, com várias espécies ao mesmo tempo e ruído. Os rótulos valem para o trecho todo, sem marcar o instante de cada som, e por isso se chamam rótulos fracos. A maior parte dos dados rotulados disponíveis é do primeiro tipo, mas o uso real é o segundo, em locais que o modelo nunca viu. Treinar com um e usar no outro é uma mudança de domínio.');
}

// ---------------------------------------------------------------- 4 problema
{
  const s = novo('Problema e perguntas de pesquisa', 'Dado um conjunto de gravações rotuladas de espécies do Pantanal, com forte desbalanceamento entre classes:');
  const pergs = [
    ['(i)', 'Qual esquema de representação e classificação oferece o melhor desempenho?'],
    ['(ii)', 'Que parcela desse desempenho se mantém em paisagens sonoras de locais não vistos no treino?'],
    ['(iii)', 'Quando os componentes do vencedor do desafio vão para modelos mais simples, quanto do ganho vem do extrator e quanto vem do restante do processo?'],
  ];
  const cw = (CW - 2 * 0.45) / 3;
  pergs.forEach(([n, t], i) => {
    const x = MX + i * (cw + 0.45);
    T(s, n, { x, y: 1.95, w: cw, h: 0.65, font: F.titulo, fs: 32, bold: true, cor: COR.azul, valign: 'bottom' });
    T(s, t, { x, y: 2.75, w: cw, h: 2.2, fs: 18, cor: COR.tinta, lsm: 1.1 });
  });
  painel(s, MX, 5.6, CW, 1.05, '**Objetivo geral:** comparar modelos de aprendizado de máquina na identificação acústica de espécies, com a base do BirdCLEF+ 2026, em gravações focais e em paisagens sonoras de campo.', { fs: 16 });
  notas(s, 'Problema e perguntas', 'O objetivo geral é uma análise comparativa entre modelos de aprendizado de máquina para a identificação acústica de espécies silvestres, com a base do BirdCLEF+ 2026, em gravações focais e em paisagens sonoras de campo. Ele se organiza em três perguntas. A primeira: qual esquema de representação e classificação oferece o melhor desempenho. A segunda: que parcela desse desempenho se mantém em paisagens sonoras de locais não vistos no treino. A terceira: quando os componentes do vencedor do desafio são levados a modelos mais simples, quanto do ganho vem do extrator e quanto vem do restante do processo. Para comparar com justiça, os modelos usam as mesmas amostras, classes e partições, o que também permite testes estatísticos pareados.');
}

// ---------------------------------------------------------------- 5 objetivos
{
  const s = novo('Objetivos específicos', 'Seis objetivos, distribuídos entre a revisão, a 1ª fase e a 2ª fase.');
  const obj = [
    ['Revisar a literatura', 'capítulos 2 e 3'],
    ['Definir protocolos de avaliação comuns', '1ª e 2ª fase'],
    ['Comparar os três cenários em gravações focais', '1ª fase'],
    ['Reimplementar a solução vencedora do desafio', '2ª fase'],
    ['Levar seus componentes aos cenários mais simples', '2ª fase'],
    ['Testar se a textura soma ao modelo de fundação', '2ª fase'],
  ];
  const cw = (CW - 2 * 0.45) / 3, rh = 2.2;
  obj.forEach(([t, fase], i) => {
    const x = MX + (i % 3) * (cw + 0.45), y = 1.95 + Math.floor(i / 3) * (rh + 0.2);
    rect(s, x, y, cw, rh, COR.caixa, { raio: 0.05 });
    T(s, String(i + 1), { x: x + 0.25, y: y + 0.15, w: 0.8, h: 0.65, font: F.titulo, fs: 30, bold: true, cor: COR.azul, valign: 'top' });
    T(s, t, { x: x + 0.25, y: y + 0.8, w: cw - 0.5, h: 0.9, fs: 18, cor: COR.tinta, lsm: 1.08 });
    T(s, fase, { x: x + 0.25, y: y + rh - 0.45, w: cw - 0.5, h: 0.3, fs: 13, cor: COR.sec });
  });
  notas(s, 'Objetivos específicos', 'São seis objetivos específicos. O primeiro é revisar a literatura sobre monitoramento acústico passivo e identificação de espécies por som, nos capítulos dois e três. O segundo é definir protocolos de avaliação comuns, em gravações focais e em paisagens sonoras, com separação por local. O terceiro, núcleo da primeira fase, é comparar os cenários clássico, híbrido e ponta a ponta com testes pareados. Os três últimos são da segunda fase: reimplementar a solução vencedora e verificar o que se reproduz, levar seus componentes aos cenários mais simples medindo a contribuição de cada um, e verificar se a textura acrescenta informação a um modelo de fundação.');
}

// ---------------------------------------------------------------- 6 som -> imagem
{
  const s = novo('Do som à imagem', 'O áudio vira um espectrograma, uma imagem de tempo por frequência, e sobre ela se aplicam técnicas de visão computacional.');
  const w = 6.3;
  T(s, 'forma de onda', { x: MX, y: 1.85, w, h: 0.3, fs: 13, cor: COR.sec });
  s.addImage({ path: IMG('onda_focal.png'), x: MX, y: 2.17, w, h: w / 6, altText: 'Forma de onda de 5 s' });
  seta(s, MX + w / 2, 2.17 + w / 6 + 0.05, MX + w / 2, 3.55, { larg: 1.5 });
  T(s, 'STFT, escala mel e decibéis', { x: MX + w / 2 + 0.15, y: 3.25, w: 3.5, h: 0.3, fs: 13, cor: COR.sec });
  s.addImage({ path: IMG('focal_5s.jpg'), x: MX, y: 3.65, w, h: w / 2.5, altText: 'Espectrograma mel de 5 s' });
  T(s, 'espectrograma mel, 0 a 16 kHz, 5 s', { x: MX, y: 3.65 + w / 2.5 + 0.05, w, h: 0.3, fs: 13, cor: COR.sec });
  const x2 = MX + w + 0.6, w2 = CW - w - 0.6;
  T(s, 'A **STFT** divide o sinal em quadros e calcula o espectro de cada um: cada quadro vira uma coluna da imagem.',
    { x: x2, y: 1.95, w: w2, h: 1.3, fs: 17, cor: COR.texto, lsm: 1.1 });
  T(s, 'A **escala mel** dá mais resolução às frequências baixas.', { x: x2, y: 3.35, w: w2, h: 0.75, fs: 17, cor: COR.texto, lsm: 1.1 });
  T(s, '*m* = 2595 log₁₀(1 + *f* / 700)', { x: x2, y: 4.1, w: w2, h: 0.5, font: F.titulo, fs: 20, cor: COR.tinta, valign: 'middle' });
  painel(s, x2, 5.15, w2, 1.3, 'Duas escolhas definem o que o modelo consegue ver: a faixa de frequência e a duração do trecho.');
  rodape(s, 'Fonte: o autor (2026). Trecho de 5 s de *Antrostomus rufus*, gravação de Samuel Lopes Oliveira (Xeno-canto XC141508, CC BY-NC-SA).');
  notas(s, 'Do som à imagem', 'Antes dos modelos, um conceito básico. A forma de onda mostra a amplitude ao longo do tempo, mas não as frequências. A transformada de Fourier de tempo curto divide o sinal em quadros e calcula o espectro de cada um; organizado como tempo por frequência, isso forma o espectrograma. A escala mel dá mais resolução às frequências baixas, como a audição humana, e os decibéis comprimem os picos. Na imagem, um assobio vira um traço horizontal e um estalo, um traço vertical; aqui o canto do joão-corta-pau aparece como traços repetidos. Duas escolhas definem o que o modelo enxerga: a faixa de frequência e a duração do trecho. Elas estão entre as causas prováveis da queda da primeira fase em campo.');
}

// ---------------------------------------------------------------- 7 cenários + fundação
{
  const s = novo('Três cenários e o modelo de fundação', 'O trabalho compara três formas de classificar o espectrograma e, na 2ª fase, usa um extrator treinado em larga escala para bioacústica.');
  const linhas = [
    ['Clássico', 'Descritores de textura (LBP, LPQ, GLCM, Gabor)', 'SVM, XGBoost ou *Random Forest*'],
    ['Híbrido', 'Rede pré-treinada como extrator (ConvNeXt ou Perch)', 'Classificador à parte (SVM ou logística)'],
    ['Ponta a ponta', 'CNN ajustada à tarefa', 'Camada final da própria rede'],
  ];
  linhas.forEach(([cen, a, b], i) => {
    const y = 1.95 + i * 0.95;
    T(s, cen, { x: MX, y, w: 2.2, h: 0.75, fs: 18, bold: true, cor: COR.tinta, valign: 'middle' });
    caixa(s, 2.9, y, 4.6, 0.75, a, { fs: 15 });
    seta(s, 7.6, y + 0.375, 8.2, y + 0.375);
    caixa(s, 8.3, y, SW - MX - 8.3, 0.75, b, { fs: 15 });
  });
  const yb = 5.0;
  rect(s, MX, yb, CW, 1.6, COR.realce, { raio: 0.05 });
  T(s, '1.536', { x: MX + 0.3, y: yb + 0.1, w: 2.4, h: 0.85, font: F.titulo, fs: 40, bold: true, cor: COR.azul, valign: 'bottom' });
  T(s, 'valores por trecho de 5 s', { x: MX + 0.3, y: yb + 0.98, w: 2.4, h: 0.4, fs: 14, cor: COR.sec });
  T(s, '**Perch 2.0**, modelo de fundação para bioacústica: devolve um *embedding* por trecho e tem um classificador próprio, o **Perch nativo**.',
    { x: MX + 3.0, y: yb, w: CW - 3.3, h: 1.6, fs: 18, cor: COR.tinta, valign: 'middle', lsm: 1.1 });
  rodape(s, 'Fontes: Lucio e Costa (2016); Nanni et al. (2018, 2020); Liu et al. (2022); Ghani et al. (2023); Merriënboer et al. (2025).');
  notas(s, 'Três cenários e o modelo de fundação', 'Sobre o espectrograma, comparo três cenários. No clássico, descritores de textura definidos de antemão, como LBP e LPQ, alimentam um classificador como o SVM. No híbrido, uma rede pré-treinada só extrai características e um classificador é treinado à parte: na primeira fase, a ConvNeXt, congelada ou ajustada; na segunda, o Perch congelado. No ponta a ponta, todos os pesos da rede são ajustados à tarefa. Na segunda fase entra o modelo de fundação Perch 2.0, treinado em larga escala com sons de vários grupos taxonômicos. Ele devolve um vetor de 1.536 valores por trecho de cinco segundos e tem um classificador próprio, que chamo de Perch nativo. Um classificador linear sobre esse vetor congelado é a chamada sonda linear.');
}

// ---------------------------------------------------------------- 8 métricas
{
  const s = novo('Como medir', 'Cada protocolo usa a métrica adequada à sua tarefa, e as comparações entre modelos são pareadas.');
  const wl = 5.3;
  T(s, 'Gravações focais: F1-macro', { x: MX, y: 1.9, w: wl, h: 0.45, fs: 19, bold: true, cor: COR.tinta });
  T(s, 'Média simples do F1 das classes: espécies raras pesam tanto quanto as comuns.', { x: MX, y: 2.45, w: wl, h: 1.0, fs: 17, cor: COR.texto, lsm: 1.1 });
  T(s, '*F1* = 2 *P R* / (*P* + *R*)', { x: MX, y: 3.6, w: wl, h: 0.5, font: F.titulo, fs: 20, cor: COR.tinta, valign: 'middle' });
  const x2 = MX + wl + 0.7, w2 = CW - wl - 0.7;
  T(s, 'Paisagens sonoras: AUC-ROC macro', { x: x2, y: 1.9, w: w2, h: 0.45, fs: 19, bold: true, cor: COR.tinta });
  T(s, 'Mede se os trechos com a espécie ficam acima dos trechos sem ela; 0,5 é o acaso.', { x: x2, y: 2.45, w: w2, h: 1.0, fs: 17, cor: COR.texto, lsm: 1.1 });
  // ilustração: 12 trechos ordenados pela pontuação; positivos nas posições 1, 2, 4 e 5 -> 30 de 32 pares
  const pos = new Set([0, 1, 3, 4]);
  const q = 0.42, gap = 0.12, y0 = 3.85;
  T(s, 'pontuação maior', { x: x2, y: y0 - 0.32, w: 2, h: 0.28, fs: 12, cor: COR.sec });
  T(s, 'pontuação menor', { x: x2 + 12 * (q + gap) - gap - 2, y: y0 - 0.32, w: 2, h: 0.28, fs: 12, cor: COR.sec, align: 'right' });
  for (let i = 0; i < 12; i++) rect(s, x2 + i * (q + gap), y0, q, q, pos.has(i) ? COR.azul : COR.grade, { raio: 0.04 });
  legenda(s, x2, y0 + q + 0.1, [[COR.azul, 'trecho com a espécie', 2.7], [COR.grade, 'trecho sem a espécie', 2.7]], { quadrado: true });
  T(s, '30 dos 32 pares (com, sem) na ordem certa: AUC = 0,94.', { x: x2, y: y0 + q + 0.5, w: w2, h: 0.4, fs: 16, cor: COR.tinta });
  painel(s, MX, 5.85, CW, 0.8, 'Testes pareados: McNemar exato e *bootstrap* com 1.000 reamostragens, com correção de Holm.', { fs: 16 });
  rodape(s, 'Fontes: Fawcett (2006); McNemar (1947); Efron (1979); Holm (1979); Roberts et al. (2017); Kapoor e Narayanan (2023).');
  notas(s, 'Como medir', 'As métricas mudam conforme o protocolo. Nas gravações focais há um rótulo por gravação, e uso o F1-macro, que dá o mesmo peso a espécies raras e comuns; também reporto acurácia, revocação e top-5. Em campo, cada trecho pode ter várias espécies, então uso a AUC-ROC macro, a mesma do desafio. Ela mede a ordenação: neste exemplo, 30 dos 32 pares formados por um trecho com a espécie e outro sem estão na ordem certa, o que dá 0,94. As comparações são pareadas: McNemar exato para a acurácia e bootstrap para F1 e AUC, com 1.000 reamostragens e correção de Holm; em campo, o sorteio é por arquivo.');
}

// ---------------------------------------------------------------- 9 base
{
  const s = novo('A base BirdCLEF+ 2026', 'Desafio do Kaggle dedicado ao Pantanal, com 234 classes. 28 delas não têm nenhuma gravação focal (25 insetos e 3 anfíbios).');
  tabela(s, {
    x: MX, y: 1.9, cols: [3.6, 4.6, 3.933], fs: 14, hl: 0.42, alin: ['left', 'left', 'left'],
    cab: ['Conjunto', 'Tamanho', 'Uso'],
    linhas: [
      ['Gravações focais', '35.549 arquivos, 206 classes', 'treino nas duas fases'],
      ['Paisagens rotuladas (LSS)', '739 trechos de 5 s, de 66 arquivos', 'avaliação de campo'],
      ['Paisagens sem rótulo (USS)', '127.104 trechos de 5 s', 'treino sem rótulo na 2ª fase'],
    ],
  });
  // distribuição das 170 espécies (corte de 20 gravações)
  const c = DADOS.contagens, g = DADOS.grupos;
  const x0 = MX + 0.6, y0 = 4.2, w = CW - 0.6 - 3.4, h = 2.15, vmax = 500;
  const py = (v) => y0 + h - v / vmax * h;
  [0, 250, 500].forEach((t) => {
    linha(s, x0, py(t), x0 + w, py(t), COR.grade, 0.75);
    T(s, String(t), { x: x0 - 0.6, y: py(t) - 0.13, w: 0.5, h: 0.26, fs: 12, cor: COR.sec, align: 'right', valign: 'middle' });
  });
  const bw = w / c.length;
  c.forEach((v, i) => rect(s, x0 + i * bw + bw * 0.12, py(v), bw * 0.76, h - (py(v) - y0), g[i] === 'Aves' ? COR.azul : COR.laranja));
  linha(s, x0, py(DADOS.mediana), x0 + w, py(DADOS.mediana), COR.tinta, 1, { tracejado: true });
  T(s, 'mediana 164', { x: x0 + w - 1.5, y: py(DADOS.mediana) - 0.3, w: 1.5, h: 0.26, fs: 12, cor: COR.tinta, align: 'right' });
  T(s, '170 espécies da 1ª fase, da mais à menos frequente', { x: x0, y: y0 + h + 0.04, w, h: 0.28, fs: 12, cor: COR.sec, align: 'center' });
  legenda(s, x0, y0 - 0.45, [[COR.azul, 'aves', 1.1], [COR.laranja, 'outros grupos', 2.2]], { quadrado: true });
  const xt = x0 + w + 0.5, wt = SW - MX - xt;
  destaque(s, xt, y0 - 0.45, wt, '21 a 499', 'gravações por espécie', { fsn: 28, hn: 0.55, hr: 0.4, fs: 14 });
  destaque(s, xt, y0 + 0.75, wt, '98,5%', 'das amostras são de aves', { fsn: 28, hn: 0.55, hr: 0.4, fs: 14 });
  rodape(s, 'Fonte: o autor (2026), com dados de Kaggle, BirdCLEF+ 2026. Recorte da 1ª fase: classes com pelo menos 20 gravações focais.');
  notas(s, 'A base BirdCLEF+ 2026', 'A base é a do BirdCLEF+ 2026, um desafio do Kaggle dedicado ao Pantanal, com 234 classes; 28 delas não têm gravação focal. São três conjuntos: as gravações focais, com 35.549 arquivos, que são o treino; só 739 trechos de paisagem sonora rotulados, que formam a avaliação de campo; e 127.104 trechos sem rótulo, usados na segunda fase. O gráfico mostra o desbalanceamento no recorte da primeira fase: 170 espécies com pelo menos 20 gravações, de 21 a 499 cada. Em verde as aves, com 98,5% das amostras; em âmbar os outros grupos, quase todos no fim da distribuição.');
}

// ---------------------------------------------------------------- 10 duas fases
{
  const s = novo('As duas fases do trabalho', 'A 1ª fase comparou os cenários em gravações focais. A queda em campo levou à 2ª fase, avaliada em paisagens sonoras de locais não vistos.');
  const w = 5.45, h = 3.6, y = 1.95, x2 = SW - MX - w;
  const fase = (x, tit, sub, linhas, cor) => {
    rect(s, x, y, w, h, COR.caixa, { raio: 0.04 });
    T(s, tit, { x: x + 0.3, y: y + 0.22, w: w - 0.6, h: 0.5, font: F.titulo, fs: 24, bold: true, cor: cor });
    T(s, sub, { x: x + 0.3, y: y + 0.75, w: w - 0.6, h: 0.35, fs: 15, cor: COR.sec });
    T(s, linhas, { x: x + 0.3, y: y + 1.3, w: w - 0.6, h: h - 1.45, fs: 17, cor: COR.tinta, psa: 9, lsm: 1.05 });
  };
  fase(MX, '1ª fase', 'gravações focais', 'Áudio de 40 s, faixa até 6 kHz\nTrês cenários, seis modelos\n5 *folds*, 170 classes, F1-macro', COR.laranja);
  fase(x2, '2ª fase', 'paisagens sonoras', 'Trechos de 5 s, de 0 a 16 kHz\nVencedor reimplementado e seus componentes nos cenários simples\nLocais separados, AUC-ROC macro', COR.azul);
  seta(s, MX + w + 0.12, y + h / 2, x2 - 0.12, y + h / 2, { larg: 2, cor: COR.sec });
  T(s, 'lições', { x: MX + w, y: y + h / 2 - 0.42, w: x2 - MX - w, h: 0.32, fs: 14, cor: COR.sec, align: 'center' });
  painel(s, MX, 5.85, CW, 0.75, 'Siglas: **C**, clássico; **H**, híbrido; **E**, ponta a ponta.', { fs: 17 });
  rodape(s, 'Fonte: o autor (2026). O guia completo das siglas está no material de apoio.');
  notas(s, 'As duas fases', 'O trabalho teve duas fases. A primeira comparou os três cenários em gravações focais, com espectrogramas de 40 segundos e faixa até 6 kHz, em validação cruzada de cinco partições com 170 classes. O melhor modelo dessa fase caiu muito quando avaliado em paisagens sonoras, e essa lição motivou a segunda fase: trechos de cinco segundos, faixa de 0 a 16 kHz, a solução vencedora do desafio reimplementada e seus componentes levados aos cenários mais simples, tudo avaliado num protocolo de campo com locais separados. As siglas seguem o código e os registros dos experimentos, por isso a numeração não é contínua; a letra inicial indica o cenário: C é clássico, H é híbrido e E é ponta a ponta.');
}

// ---------------------------------------------------------------- 11 divisória 1ª fase
function divisoria(tit, sub, conteudo, nota) {
  const s = escuro();
  T(s, tit, { x: 0.7, y: 1.2, w: 11, h: 1.0, font: F.titulo, fs: 54, bold: true, cor: COR.tinta, valign: 'bottom' });
  T(s, sub, { x: 0.7, y: 2.35, w: 11.5, h: 0.9, font: F.titulo, fs: 22, cor: COR.sec, lsm: 1.05 });
  T(s, conteudo, { x: 0.7, y: 3.45, w: 11.5, h: 0.6, fs: 15, cor: COR.muda });
  notas(s, tit, nota);
}
divisoria('1ª fase', 'Gravações focais: três cenários comparados nas mesmas partições, com 170 espécies',
  'Fluxo de processamento, resultados, onde está o ganho e a queda em campo',
  'Começo pela primeira fase. Nela, todos os modelos foram avaliados em gravações focais, nas mesmas cinco partições e com as mesmas 170 espécies. Vou mostrar o fluxo de processamento, os resultados, de onde vem o ganho e, por fim, o que aconteceu quando o melhor modelo foi levado ao campo.');

// ---------------------------------------------------------------- 12 fluxo fase 1
{
  const s = novo('Fluxo de processamento da 1ª fase', 'Cada gravação vira visões de 128 × 2.501 pontos: os clássicos usam quatro, e as redes, três em RGB.');
  const etapas = ['32 kHz', '40 s: corta ou repete', 'passa-baixa de 6 kHz', 'mel-log de 128 bandas', 'HPSS e ROI', '5 janelas fixas'];
  const ew = (CW - 5 * 0.32) / 6;
  etapas.forEach((e, i) => {
    const x = MX + i * (ew + 0.32);
    caixa(s, x, 1.9, ew, 0.6, e, { fs: 13 });
    if (i < 5) seta(s, x + ew + 0.03, 2.2, x + ew + 0.29, 2.2, { larg: 1.25 });
  });
  const vis = [['fase1_mel.jpg', 'mel-log'], ['fase1_perc.jpg', 'percussiva (HPSS)'], ['fase1_harm.jpg', 'harmônica (HPSS)'], ['fase1_roi.jpg', 'ROI: fundo subtraído']];
  const iw = 4.1, ih = iw / (2000 / 420);
  vis.forEach(([f, r], i) => {
    const y = 2.8 + i * (ih + 0.12);
    s.addImage({ path: IMG(f), x: MX, y, w: iw, h: ih, altText: 'Visão ' + r + ' de uma gravação de 40 s' });
    T(s, r, { x: MX + 0.08, y: y + 0.04, w: iw - 0.16, h: 0.28, fs: 12, bold: true, cor: COR.branco });
  });
  const xt = MX + iw + 0.45;
  tabela(s, {
    x: xt, y: 2.8, cols: [0.9, 3.95, 2.783], fs: 14, hl: 0.5, alin: ['left', 'left', 'left'],
    cab: ['ID', 'Características', 'Classificador'],
    linhas: [
      ['C1', 'GLCM, LBP e Gabor', 'XGBoost e RF'],
      ['C2', 'LPQ e RLBP nas 4 visões', 'SVM χ²'],
      ['H1', 'ConvNeXt congelada (ImageNet)', 'SVM linear'],
      ['H2', 'ConvNeXt ajustada no *fold*', 'SVM linear'],
      ['E1', 'ConvNeXt ajustada, 170 classes', 'própria rede'],
      ['E206', 'como o E1, 206 classes', 'própria rede'],
    ],
  });
  rodape(s, 'Fonte: o autor (2026). Visões de uma gravação de *Antrostomus rufus* (Xeno-canto XC141508, de Samuel Lopes Oliveira; 23 s repetidos até 40 s).');
  notas(s, 'Fluxo da 1ª fase', 'Na primeira fase, todo áudio é carregado a 32 kHz e padronizado para 40 segundos, cortando os longos e repetindo os curtos; dá para ver a repetição nas imagens. Depois vem o passa-baixa de 6 kHz. O passa-alta de 300 Hz previsto não foi aplicado, por um erro no código, o que afeta igualmente todos os cenários dessa fase. Cada áudio vira quatro visões: o mel, as componentes percussiva e harmônica da HPSS e a ROI, que subtrai o fundo pela mediana. Os clássicos usam as quatro; para as redes, as três primeiras formam uma imagem RGB. A tabela traz os seis modelos: dois clássicos, dois híbridos e dois ponta a ponta.');
}

// ---------------------------------------------------------------- 13 resultados focais
{
  const s = novo('Resultados no protocolo focal', 'Validação cruzada estratificada de 5 partições, com as mesmas amostras em cada partição para todos os modelos.');
  // mini diagrama dos folds
  const x0 = MX, y0 = 2.1, c = 0.5, gp = 0.06;
  T(s, 'Partições', { x: x0, y: 1.82, w: 3.0, h: 0.28, fs: 13, cor: COR.sec });
  for (let r = 0; r < 5; r++) {
    for (let k = 0; k < 5; k++) rect(s, x0 + k * (c + gp), y0 + 0.08 + r * (0.34 + gp), c, 0.34, r === k ? COR.azul : COR.grade);
  }
  legenda(s, x0, y0 + 2.15, [[COR.azul, 'teste', 1.1], [COR.grade, 'treino', 1.3]], { quadrado: true });
  // barras (Tab. tab:focal, 1ª fase)
  barrasH(s, {
    x: 3.85, y: 1.95, w: SW - MX - 3.85, h: 3.6, rotW: 3.0, vmin: 0, vmax: 0.9, ticks: [0, 0.2, 0.4, 0.6, 0.8], fs: 14,
    rotEixo: 'F1-macro, média dos 5 folds',
    itens: [
      { rot: 'B0 classe majoritária', v: 0.000, cor: COR.cinzaDado },
      { rot: 'B0 sorteio estratificado', v: 0.007, cor: COR.cinzaDado },
      { rot: 'C1 textura + XGB/RF', v: 0.187, cor: COR.claro },
      { rot: 'C2 textura + SVM χ²', v: 0.269, cor: COR.claro },
      { rot: 'H1 CNN congelada + SVM', v: 0.306, cor: COR.claro },
      { rot: 'H2 CNN ajustada + SVM', v: 0.781 },
      { rot: 'E1 CNN ajustada', v: 0.787, negrito: true },
    ],
  });
  painel(s, MX, 6.15, CW, 0.65, 'Dois patamares: textura e CNN genérica abaixo de 0,31; rede ajustada à tarefa perto de 0,78.', { fs: 16 });
  rodape(s, 'Fonte: o autor (2026). 170 classes e 35.297 amostras; desvio padrão entre *folds* de até 0,006.');
  notas(s, 'Resultados no protocolo focal', 'Todos os modelos foram avaliados na mesma validação cruzada de cinco partições, com as mesmas amostras em cada uma. Cada amostra é testada uma única vez, o que permite testes pareados, e todos superam com folga as referências. O resultado forma dois patamares: os clássicos e o híbrido com pesos da ImageNet ficam entre 0,187 e 0,306 de F1-macro; os dois modelos com a rede ajustada à tarefa, H2 e E1, ficam em 0,781 e 0,787. O E1 teve o maior F1-macro da primeira fase, com 81,3% de acurácia e 92,3% de top-5, mas a diferença para o H2 em F1-macro não é significativa.');
}

// ---------------------------------------------------------------- 14 onde está o ganho
{
  const s = novo('Onde está o ganho da 1ª fase', 'Pares que diferem em um único elemento mostram de onde vem o salto de 0,3 para 0,8 de F1-macro.');
  tabela(s, {
    x: MX, y: 1.95, cols: [2.2, 4.4, 2.6, 2.933], fs: 16, hl: 0.55, hc: 0.55,
    alin: ['left', 'left', 'center', 'center'],
    cab: ['Par (A × B)', 'O que muda', 'ΔF1 (A − B)', '*p* F1 (Holm)'],
    linhas: [
      ['C2 × H1', 'textura × CNN congelada', '−0,038', '<0,001'],
      { c: ['H1 × H2', 'só os pesos da rede', '**−0,474**', '<0,001'], realce: true },
      ['H2 × E1', 'SVM × camada final', '−0,004', '0,110'],
    ],
  });
  const cw = (CW - 0.6) / 2, y = 4.6;
  [
    ['−0,474', 'H1 e H2 mudam só os pesos: a maior parte do ganho vem do ajuste ao domínio, não da arquitetura.'],
    ['*p* = 0,11', 'Com a rede ajustada, trocar a camada final por um SVM não muda o F1-macro.'],
  ].forEach(([n, t], i) => destaque(s, MX + i * (cw + 0.6), y, cw, n, t, { fsn: 32, hn: 0.65, hr: 1.0, fs: 16 }));
  rodape(s, 'Fonte: o autor (2026). 35.297 amostras pareadas; *bootstrap* pareado, com Holm.');
  notas(s, 'Onde está o ganho da 1ª fase', 'A tabela mostra de onde vem esse salto. O par mais informativo é H1 contra H2: mesma arquitetura, mesma agregação, mesmo classificador; muda só o peso da rede. Essa única mudança vale 0,474 de F1-macro. A maior parte da vantagem da CNN, portanto, não decorre da arquitetura em si, mas do ajuste dos pesos ao domínio: características genéricas da ImageNet superam os descritores clássicos por pouco, 0,038. Já H2 contra E1 não difere em F1-macro, com p de Holm de 0,11, embora o E1 acerte mais amostras, 81,3% contra 80,1%: uma vez ajustada a rede, trocar a camada final por um SVM não traz ganho.');
}

// ---------------------------------------------------------------- 15 complementaridade e ressalvas
{
  const s = novo('Análise da 1ª fase', 'Combinar visões ou cenários rende pouco, e os números do protocolo focal devem ser lidos como otimistas.');
  const cw = (CW - 2 * 0.5) / 3;
  [
    ['0,266', 'F1-macro da visão ROI sozinha, contra 0,269 do comitê de quatro visões do C2 (*p* = 0,52)'],
    ['83,0%', 'de acurácia num oráculo entre E1 e C2: só 1,7 ponto acima do E1'],
    ['65,7%', 'das amostras de teste têm o mesmo autor e a mesma espécie em outros *folds*'],
  ].forEach(([n, t], i) => {
    const x = MX + i * (cw + 0.5);
    rect(s, x, 1.95, cw, 3.6, COR.caixa, { raio: 0.05 });
    destaque(s, x + 0.3, 2.1, cw - 0.6, n, t, { fsn: 44, hn: 0.95, hr: 2.0, fs: 17, cor: i === 2 ? COR.laranja : COR.azul });
  });
  painel(s, MX, 5.85, CW, 0.75, 'As partições não separam autores: os números focais são otimistas.', { fs: 17 });
  rodape(s, 'Fonte: o autor (2026).');
  notas(s, 'Análise da 1ª fase', 'Três detalhes ajudam a ler esses números. Na ablação do C2, a visão ROI sozinha teve 0,266, praticamente igual às quatro visões, 0,269, com p de 0,52: a subtração de fundo captura quase todo o benefício. A complementaridade entre cenários também é pequena: um oráculo que acerta sempre que o E1 ou o C2 acerta chegaria a 83,0% de acurácia, só 1,7 ponto acima do E1. E há um alerta: as partições não são agrupadas por autor, e 65,7% das amostras de teste têm o mesmo autor e a mesma espécie em outros folds. Por isso os números do protocolo focal são otimistas.');
}

// ---------------------------------------------------------------- 16 queda em campo
{
  const s = novo('Da gravação focal ao campo', 'Avaliado sem novo treino nos 739 trechos rotulados de paisagens sonoras, o E1 perdeu grande parte do desempenho.');
  destaque(s, MX, 1.85, 3.7, '0,990', 'AUC macro do E1 nas gravações focais', { fsn: 48, cor: COR.azul, hr: 0.6, fs: 15 });
  seta(s, MX + 0.9, 3.4, MX + 0.9, 3.85, { larg: 2, cor: COR.sec });
  destaque(s, MX, 3.8, 3.7, '0,677', 'nas paisagens sonoras, nas 35 espécies que ele conhecia (0,705 com o comitê dos cinco *checkpoints*)', { fsn: 48, cor: COR.laranja, hr: 1.3, fs: 15 });
  const xt = MX + 4.2;
  tabela(s, {
    x: xt, y: 1.95, cols: [4.2, SW - MX - xt - 4.2], fs: 15, hl: 0.62, alin: ['left', 'left'],
    cab: ['Causa provável na 1ª fase', 'Resposta na 2ª fase'],
    linhas: [
      ['Imagens de 40 s com áudio repetido', 'trechos de 5 s'],
      ['Faixa até 6 kHz', 'faixa de 0 a 16 kHz'],
      ['Um único rótulo por gravação', 'rótulos secundários e trechos de campo'],
      ['Ruído de campo nunca visto no treino', 'trechos de campo e dados sem rótulo'],
      ['28 classes sem gravação focal', 'resolvida só em parte'],
    ],
  });
  rodape(s, 'Fonte: o autor (2026). As duas medidas não avaliam a mesma tarefa: indicam a ordem de grandeza da queda.');
  notas(s, 'Da gravação focal ao campo', 'O teste mais importante da primeira fase foi fora das gravações focais. Sem novo treino, nos 739 trechos de paisagem sonora, a AUC do E1 caiu de 0,990 para 0,677 nas 35 espécies que ele conhecia, ou 0,705 com o comitê dos checkpoints. As tarefas são diferentes, então os números indicam a ordem de grandeza da queda. A revisão apontou causas prováveis: imagens de 40 segundos com áudio repetido, a faixa limitada a 6 kHz, um único rótulo por gravação, o ruído de campo nunca visto e as 28 classes sem gravação focal. A segunda fase responde a cada uma, a última só em parte. O E206, com as classes raras, ampliou a cobertura em campo, mas sem melhora comprovada nas espécies já conhecidas.');
}

// ---------------------------------------------------------------- 17 divisória 2ª fase
divisoria('2ª fase', 'Paisagens sonoras: o vencedor do desafio reimplementado e seus componentes levados a modelos mais simples',
  'Protocolo de campo, reimplementação, cenários adaptados, decomposição do ganho, cobertura e custo',
  'Passo para a segunda fase. A avaliação vai para o campo, com locais separados, e a pergunta principal passa a ser de onde vem o ganho. Vou mostrar o protocolo de campo, a reimplementação do vencedor, os cenários adaptados e, depois, os resultados: o resultado central, a decomposição do ganho, a significância, a textura, a cobertura, o custo e uma análise por espécie.');

// ---------------------------------------------------------------- 18 Site-22
{
  const s = novo('Protocolo de campo Site-22', 'A divisão simula o uso do modelo em um local novo: nenhum arquivo aparece dos dois lados.');
  const y = 2.15, h = 0.7, w1 = CW * 477 / 739;
  T(s, '739 trechos rotulados de 5 s', { x: MX, y: 1.8, w: 5, h: 0.3, fs: 13, cor: COR.sec });
  rect(s, MX, y, w1, h, COR.realce);
  rect(s, MX + w1, y, CW - w1, h, COR.azul);
  T(s, 'Local S22: 477 trechos de 40 arquivos', { x: MX + 0.15, y, w: w1 - 0.3, h, fs: 17, bold: true, cor: COR.tinta, valign: 'middle' });
  T(s, '8 outros locais: 262 trechos', { x: MX + w1 + 0.15, y, w: CW - w1 - 0.3, h, fs: 17, bold: true, cor: COR.branco, valign: 'middle' });
  T(s, 'Treino e desenvolvimento: as escolhas dos cenários adaptados são feitas aqui.', { x: MX, y: y + h + 0.12, w: w1 - 0.3, h: 0.75, fs: 16, cor: COR.texto, lsm: 1.05 });
  T(s, 'Validação, com 26 arquivos.', { x: MX + w1 + 0.15, y: y + h + 0.12, w: CW - w1 - 0.15, h: 0.75, fs: 16, cor: COR.texto, lsm: 1.05 });
  // composição das 61 classes com positivo na validação
  const y2 = 4.5, partes = [[14, 'anfíbios', COR.laranja], [19, 'aves', COR.azul], [25, 'insetos', COR.aqua], [2, '', COR.cinzaDado], [1, '', COR.muda]];
  T(s, '61 classes com ao menos um positivo na validação', { x: MX, y: y2 - 0.35, w: 6, h: 0.3, fs: 13, cor: COR.sec });
  let xx = MX;
  partes.forEach(([n, r, c]) => {
    const ww = CW * n / 61;
    rect(s, xx, y2, ww, 0.55, c);
    if (r) T(s, n + ' ' + r, { x: xx + 0.1, y: y2, w: ww - 0.15, h: 0.55, fs: 16, bold: true, cor: COR.branco, valign: 'middle' });
    xx += ww;
  });
  T(s, '2 mamíferos e 1 réptil', { x: SW - MX - 2.6, y: y2 + 0.6, w: 2.6, h: 0.3, fs: 13, cor: COR.sec, align: 'right' });
  painel(s, MX, 5.75, CW, 0.9, 'Métrica principal: AUC-ROC macro no **recorte Perch**, as classes da validação cobertas pelo Perch nativo (31 ou 32).', { fs: 16 });
  rodape(s, 'Fonte: o autor (2026); divisão Site-22 da reimplementação do vencedor; Roberts et al. (2017).');
  notas(s, 'Protocolo de campo Site-22', 'Na segunda fase, a avaliação usa a divisão Site-22, a mesma da reimplementação do vencedor. Os 477 trechos do local S22 servem ao treino e ao desenvolvimento, e todas as escolhas dos cenários adaptados foram feitas ali, com predições fora da partição. Os 262 trechos de outros oito locais, de 26 arquivos, formam a validação. No E2, a época e o comitê foram escolhidos nesses trechos, por isso seus números são otimistas. Na validação há 61 classes com positivo, 25 delas de insetos. Como os modelos não conhecem as mesmas classes, a métrica principal é a AUC no recorte Perch, as 31 ou 32 classes cobertas pelo Perch nativo, o que permite comparar tudo com ele. Os intervalos vêm de bootstrap de arquivos.');
}

// ---------------------------------------------------------------- 19 E2
{
  const s = novo('A solução vencedora, reimplementada como E2', 'Primeiro lugar do BirdCLEF+ 2026 (AUC de 0,966 no placar privado), reimplementado do zero a partir da descrição pública.');
  const bw = 2.6, bh = 1.1, gap = (CW - 4 * bw) / 3, y1 = 2.0, y2 = 3.95;
  const xs = [0, 1, 2, 3].map((i) => MX + i * (bw + gap));
  const topo = [
    ['**Perch v2**\nprofessor congelado', COR.realce],
    ['**Destilação**\nimita o *embedding*,\nsem rótulos', COR.caixa],
    ['**Ajuste supervisionado**\nfocais e trechos de campo', COR.caixa],
    ['***Noisy Student***\npseudorrótulos do comitê', COR.caixa],
  ];
  topo.forEach(([t, c], i) => {
    caixa(s, xs[i], y1, bw, bh, t, { fundo: c, fs: 15 });
    if (i < 3) seta(s, xs[i] + bw + 0.05, y1 + bh / 2, xs[i + 1] - 0.05, y1 + bh / 2);
  });
  const baixo = [
    [xs[3], '**Comitê**\nmédia dos modelos'],
    [xs[2], '**Pós-processamento**\nlocal, arquivo, tempo\ne taxonomia'],
    [xs[1], '**Fusão por postos**\n0,8 comitê e\n0,2 Perch nativo'],
  ];
  baixo.forEach(([x, t]) => caixa(s, x, y2, bw, bh, t, { fundo: COR.realce, fs: 15 }));
  seta(s, xs[3] + bw / 2, y1 + bh + 0.05, xs[3] + bw / 2, y2 - 0.05);
  seta(s, xs[3] - 0.05, y2 + bh / 2, xs[2] + bw + 0.05, y2 + bh / 2);
  seta(s, xs[2] - 0.05, y2 + bh / 2, xs[1] + bw + 0.05, y2 + bh / 2);
  seta(s, xs[0] + bw / 2, y1 + bh + 0.05, xs[0] + bw / 2, y2 + bh / 2, { tracejado: true });
  seta(s, xs[0] + bw / 2, y2 + bh / 2, xs[1] - 0.05, y2 + bh / 2, { tracejado: true });
  T(s, 'classificador nativo', { x: xs[0] + bw / 2 + 0.1, y: y2 + bh / 2 - 0.4, w: 2.0, h: 0.3, fs: 13, cor: COR.sec });
  destaque(s, MX, 5.35, 3.5, 'cerca de 61 h', 'de GPU para a execução completa', { fsn: 30, hn: 0.65, hr: 0.4, fs: 15, cor: COR.tinta });
  T(s, 'Nove modelos de quatro arquiteturas; a composição está no material de apoio.', { x: MX + 4.2, y: 5.6, w: CW - 4.2, h: 0.8, fs: 16, cor: COR.texto, valign: 'middle' });
  rodape(s, 'Fonte: o autor (2026), com base em Babych (2026); Hinton, Vinyals e Dean (2015); Xie et al. (2020).');
  notas(s, 'A solução vencedora (E2)', 'Este é o sistema que venceu o desafio, reimplementado do zero a partir da descrição pública. Primeiro, cada rede aprende a imitar o embedding do Perch, usando gravações focais e paisagens sonoras sem rótulo: é a destilação. Depois, é ajustada com os rótulos, misturando trechos de campo às gravações focais. Em seguida vem o Noisy Student: o comitê rotula os trechos sem rótulo, e um novo aluno, com mais ruído, treina com esses pseudorrótulos. No fim, o comitê passa pelo pós-processamento e é fundido por postos com o Perch nativo. São nove modelos de quatro arquiteturas; o especialista em anfíbios e insetos foi treinado sem os dados externos da solução original, que não estavam disponíveis. Tudo levou cerca de 61 horas de GPU.');
}

// ---------------------------------------------------------------- 20 reprodução
{
  const s = novo('O que se reproduziu', 'Os mecanismos centrais se reproduziram; o que não se reproduziu depende do especialista, treinado sem os dados externos.');
  T(s, 'eca_nfnet_l0, semente 1, recorte Perch', { x: MX, y: 1.85, w: 5.0, h: 0.3, fs: 13, cor: COR.sec });
  // pontos em eixo comum (Tab. tab:nfnet); rótulos à esquerda, valores à direita
  const rw = 2.55, cx = MX + rw + 0.15, cw = 1.55, y0 = 2.3, rh = 0.8, vmin = 0.89, vmax = 0.94;
  const px = (v) => cx + (v - vmin) / (vmax - vmin) * cw;
  const its = [['ajuste supervisionado', 0.900, COR.azul], ['NS, pseudorrótulos próprios', 0.924, COR.azul], ['NS, pseudorrótulos do comitê', 0.931, COR.aqua]];
  const hh = its.length * rh;
  [0.89, 0.91, 0.93].forEach((t) => {
    linha(s, px(t), y0, px(t), y0 + hh, COR.grade, 0.75);
    T(s, fmt(t, 2), { x: px(t) - 0.35, y: y0 + hh + 0.03, w: 0.7, h: 0.26, fs: 12, cor: COR.sec, align: 'center' });
  });
  linha(s, px(0.911), y0, px(0.911), y0 + hh, COR.sec, 1, { tracejado: true });
  its.forEach(([r, v, c], i) => {
    const yc = y0 + i * rh + rh / 2;
    T(s, r, { x: MX, y: yc - rh / 2, w: rw, h: rh, fs: 13, cor: COR.texto, align: 'right', valign: 'middle' });
    circulo(s, px(v), yc, 0.2, c, { vazio: c === COR.laranja, bl: 2 });
    T(s, fmt(v), { x: cx + cw + 0.12, y: yc - rh / 2, w: 0.7, h: rh, fs: 13, cor: c === COR.laranja ? COR.laranja : COR.tinta, valign: 'middle' });
  });
  T(s, 'tracejado: Perch nativo (0,911); NS: *Noisy Student*', { x: MX, y: y0 + hh + 0.35, w: 5.0, h: 0.28, fs: 12, cor: COR.sec });
  painel(s, MX, 5.4, 5.0, 1.3, 'Ganho do *Noisy Student* sobre o ajuste: +0,024 com pseudorrótulos próprios e +0,031 com os do comitê.', { fs: 15 });
  tabela(s, {
    x: MX + 5.45, y: 1.95, cols: [2.85, 2.35, 1.483], fs: 14, hl: 0.85, alin: ['left', 'left', 'center'],
    cab: ['Afirmação da solução original', 'Resultado obtido', 'Reproduziu?'],
    linhas: [
      ['O modelo ajustado supera o Perch nativo', '0,914 a 0,952 contra 0,911', 'sim'],
      ['Pseudorrótulos do comitê superam os do próprio modelo', '0,931 contra 0,924', 'sim'],
      ['O comitê supera os membros', 'só sem o especialista', 'em parte'],
      ['O especialista em anfíbios e insetos ajuda', 'AUC de 0,59', 'não'],
    ],
  });
  rodape(s, 'Fonte: o autor (2026), com base em Babych (2026). Validação Site-22, com pós-processamento; números individuais otimistas (época escolhida na validação).');
  notas(s, 'O que se reproduziu', 'Os mecanismos centrais se reproduziram. Na eca_nfnet, duas iterações de Noisy Student levaram de 0,900 para 0,924, um ganho de 0,024, e, com os pseudorrótulos do comitê, a 0,931, acima do Perch nativo, que fica em 0,911. O que não se reproduziu depende do especialista, treinado sem os dados externos: ficou quase aleatório, com AUC de 0,59, e, como aplica o softmax sobre só 63 classes, domina a média do comitê. Sem ele e sem o modelo de gêneros, o comitê de sete chega a 0,946, e a 0,949 com a fusão.');
}

// ---------------------------------------------------------------- 21 cenários adaptados
{
  const s = novo('Cenários adaptados', 'Os componentes do vencedor foram levados, um de cada vez, aos cenários clássico e híbrido, todos com trechos de 5 s de 0 a 16 kHz.');
  tabela(s, {
    x: MX, y: 2.0, cols: [1.1, 2.9, 4.6, 3.533], fs: 16, hl: 0.62, hc: 0.55, alin: ['left', 'left', 'left', 'left'],
    cab: ['ID', 'Representação', 'Dados de treino', 'O que isola'],
    linhas: [
      ['H3', '*embedding* do Perch', 'gravações focais', 'o extrator'],
      ['H3c', 'ConvNeXt genérica', 'gravações focais', 'controle do extrator'],
      { c: ['H8', '*embedding* do Perch', 'focais e trechos do S22 (no SVM, também pseudorrótulos)', 'os dados de campo'], realce: true },
      ['C5s', 'textura em 5 s', 'como o H8, até 3 janelas por gravação', 'a textura no formato novo'],
      ['CP', 'textura e Perch', 'como o C5s', 'se a textura soma ao Perch'],
    ],
  });
  painel(s, MX, 5.75, CW, 0.9, 'Todos com classificador linear (SVM ou logística), avaliados brutos, com pós-processamento e com fusão com o Perch nativo.', { fs: 16 });
  rodape(s, 'Fonte: o autor (2026). *C* escolhido no desenvolvimento.');
  notas(s, 'Cenários adaptados', 'Com o vencedor reproduzido, a pergunta passa a ser de onde vem o ganho. Levei seus componentes aos cenários mais simples, mudando um elemento por vez. O H3 usa o embedding do Perch e só gravações focais. O H3c é o controle: o H3 com uma ConvNeXt genérica no lugar do Perch, para separar o extrator do formato de entrada. O H8 acrescenta os dados de campo: os trechos do S22 e, no SVM, pseudorrótulos. O C5s leva a textura ao novo formato, e o CP combina textura e Perch. Todos usam um classificador linear, com o C escolhido no desenvolvimento, e passam pelo mesmo pós-processamento e pela mesma fusão.');
}

// ---------------------------------------------------------------- 22 resultado central
{
  const s = novo('Resultado central', 'AUC macro no recorte Perch da validação Site-22, para cada cenário bruto, com pós-processamento e com fusão.');
  escada(s, {
    x: MX, y: 2.2, w: 8.4, h: 3.5, rotW: 2.9, vmin: 0.70, vmax: 1.0, ticks: [0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.0], fs: 13,
    rotEixo: 'AUC macro, recorte Perch; 0,5 = acaso', faixa: [0.946, 0.949], faixaRot: 'E2: 0,946 com pós; 0,949 com fusão',
    linhas: [ // tab:campo
      { rot: 'Perch nativo', v: [0.896, 0.912, null] },
      { rot: 'E1 (1ª fase)', v: [0.734, 0.785, 0.835] },
      { rot: 'C5s, textura', v: [0.740, 0.760, 0.822] },
      { rot: 'H3c, ConvNeXt genérica', v: [0.722, 0.737, 0.807] },
      { rot: 'H3, Perch', v: [0.888, 0.893, 0.915] },
      { rot: 'H8, Perch + campo', v: [0.926, 0.929, 0.943], negrito: true },
      { rot: 'H8 sem PL', v: [0.906, 0.917, 0.937] },
      { rot: 'CP precoce, textura + Perch', v: [0.928, 0.929, 0.942] },
    ],
  });
  legenda(s, MX + 1.2, 6.45, [[COR.azul, 'bruto', 1.4, 'vazio'], [COR.azul, 'com pós-processamento', 3.0, 'cheio'], [COR.aqua, 'com pós e fusão', 2.4, 'quadrado']]);
  const xt = MX + 8.85, wt = SW - MX - xt;
  [['0,71 a 0,74', 'brutos sem o Perch: 1ª fase, textura e ConvNeXt genérica', COR.laranja], ['0,86 a 0,93', 'brutos com o *embedding* do Perch', COR.azul], ['0,943', 'H8 SVM com pós e fusão, contra 0,949 do E2', COR.tinta]].forEach(([n, t, c], i) => {
    const y = 1.95 + i * 1.45;
    T(s, n, { x: xt, y, w: wt, h: 0.55, font: F.titulo, fs: 28, bold: true, cor: c, valign: 'bottom' });
    T(s, t, { x: xt, y: y + 0.58, w: wt, h: 0.8, fs: 15, cor: COR.sec, lsm: 1.05 });
  });
  rodape(s, 'Fonte: o autor (2026). Modelos da 2ª fase com SVM; 262 trechos de 26 arquivos de 8 locais. Demais variantes no material de apoio.');
  notas(s, 'Resultado central', 'Este é o resultado central. Cada linha é um modelo; o círculo vazado é o valor bruto, o círculo cheio, com pós-processamento, e o quadrado, com a fusão com o Perch nativo. A faixa no alto é o E2. Os modelos brutos sem o Perch, ou seja, a rede da primeira fase, a textura e a ConvNeXt genérica, ficam entre 0,71 e 0,74. Os modelos com o embedding do Perch ficam entre 0,86 e 0,93, e o E2, já com pós-processamento, em 0,946. O melhor modelo adaptado, o H8 com SVM, chega a 0,943 com pós e fusão: 0,006 abaixo do E2 com a mesma fusão, e 0,017 abaixo só com pós, 0,929 contra 0,946. Essas diferenças cabem nos intervalos de confiança desta validação, que são de cerca de 0,03 para mais ou para menos.');
}

// ---------------------------------------------------------------- 23 decomposição
{
  const s = novo('Decomposição do ganho', 'Do E1 ao H8 final, acrescentando um componente por vez; o controle H3c separa o extrator do formato de entrada.');
  // cascata (fig:decomposicao): passos = diferenças entre as médias exatas dos metricas.json
  const a = { e1: auc('E1'), h3c: auc('H3c_svm'), h3: auc('H3_svm'), h8: auc('H8_svm'), pp: auc('H8_svm_pp'), fin: auc('H8_svm_pp_perch') };
  const passos = [
    ['E1\n(1ª fase)', null, a.e1], ['CNN genérica,\n5 s e linear\n(H3c)', a.e1, a.h3c], ['extrator\nPerch (H3)', a.h3c, a.h3],
    ['dados de\ncampo (H8)', a.h3, a.h8], ['pós-proces-\nsamento', a.h8, a.pp], ['fusão com\no Perch', a.pp, a.fin], ['H8 final', null, a.fin],
  ];
  const x0 = MX + 0.6, y0 = 2.0, w = 7.6, h = 3.55, base = 0.5, topo = 1.0;
  const py = (v) => y0 + h - (v - base) / (topo - base) * h;
  [0.5, 0.6, 0.7, 0.8, 0.9, 1.0].forEach((t) => {
    linha(s, x0, py(t), x0 + w, py(t), COR.grade, 0.75);
    T(s, fmt(t, 1), { x: x0 - 0.6, y: py(t) - 0.13, w: 0.5, h: 0.26, fs: 12, cor: COR.sec, align: 'right', valign: 'middle' });
  });
  linha(s, x0, py(0.949), x0 + w, py(0.949), COR.sec, 1.25);
  T(s, 'E2 com fusão 0,949', { x: x0 + 0.05, y: py(0.949) + 0.04, w: 2.4, h: 0.28, fs: 12, cor: COR.sec });
  const cw = w / passos.length, bw = cw * 0.58;
  passos.forEach(([r, ini, fim], i) => {
    const xc = x0 + i * cw + (cw - bw) / 2;
    if (ini === null) {
      rect(s, xc, py(fim), bw, py(base) - py(fim), COR.azul);
      T(s, fmt(fim), { x: xc - 0.1, y: py(fim) + 0.05, w: bw + 0.2, h: 0.3, fs: 13, bold: true, cor: COR.branco, align: 'center' });
    } else {
      const d = fim - ini;
      rect(s, xc, py(Math.max(ini, fim)), bw, Math.max(0.025, Math.abs(py(fim) - py(ini))), d >= 0 ? COR.claro : COR.laranja);
      const yl = Math.min(py(Math.max(ini, fim)) - 0.3, py(0.949) - 0.3);
      T(s, (d >= 0 ? '+' : '−') + fmt(Math.abs(d)), { x: xc - 0.25, y: yl, w: bw + 0.5, h: 0.28, fs: 13, cor: COR.tinta, align: 'center' });
    }
    if (i < passos.length - 1) linha(s, xc + bw, py(fim), xc + cw, py(fim), COR.muda, 0.75);
    T(s, r, { x: x0 + i * cw, y: y0 + h + 0.06, w: cw, h: 0.75, fs: 12, cor: COR.sec, align: 'center', lsm: 0.95 });
  });
  const xt = x0 + w + 0.45, wt = SW - MX - xt;
  T(s, 'O H3c repete o H3 com uma ConvNeXt genérica: mesmas janelas, mesmo classificador.', { x: xt, y: 1.95, w: wt, h: 1.3, fs: 16, cor: COR.texto, lsm: 1.08 });
  destaque(s, xt, 3.3, wt, '+0,166', 'ao trocar só o extrator (H3c → H3), significativo após Holm', { fsn: 36, hn: 0.75, hr: 0.9, fs: 15 });
  painel(s, xt, 5.25, wt, 1.4, 'Quase todo o ganho desse passo vem do *embedding* do Perch.', { fs: 16, bold: true });
  rodape(s, 'Fonte: o autor (2026), Figura 7 da monografia. Passos = diferenças entre médias; nas comparações pareadas (classes comuns), os dados de campo somam +0,037.');
  notas(s, 'Decomposição do ganho', 'Aqui está a decomposição, do E1 ao H8 final, um componente por vez; a ordem dos passos influencia o tamanho de cada parcela. O passo do E1 para o H3 mudava quatro coisas ao mesmo tempo: extrator, duração, faixa de frequência e classificador. Por isso rodei o controle H3c, que repete o H3 com uma ConvNeXt genérica, nas mesmas janelas e com o mesmo classificador. Ele ficou no nível do E1, e trocar só o extrator pelo Perch rendeu 0,166, significativo após Holm. Então quase todo o ganho desse passo vem do embedding do Perch. O controle não separa o formato novo da perda do ajuste fino; mostra só que o formato, sozinho, não aproxima uma CNN genérica do Perch. Depois vêm os dados de campo, com 0,037 na comparação pareada, e o pós-processamento e a fusão, que somam pouco no H8.');
}

// ---------------------------------------------------------------- 24 significância
{
  const s = novo('Significância das diferenças em campo', 'Com só 26 arquivos de validação, a correção de Holm sobre as 22 comparações pesa bastante.');
  tabela(s, {
    x: MX, y: 1.95, cols: [6.0, 2.0, 2.0, 2.133], fs: 16, hl: 0.55, hc: 0.55,
    cab: ['Comparação (A × B)', 'ΔAUC', '*p*', '*p* (Holm)'],
    linhas: [ // tab:pareados-campo
      ['H3c × H3, extrator (SVM)', '−0,166', '<0,001', '**0,022**'],
      ['H8 × H3, dados de campo (SVM)', '+0,037', '0,002', '**0,034**'],
      ['SVM × logística (H8)', '+0,041', '<0,001', '**0,022**'],
      ['Pós × bruto (E206)', '+0,119', '<0,001', '**0,022**'],
      { c: ['H8 SVM (pós + Perch) × Perch nativo', '+0,030', '0,004', '0,064'], realce: true },
    ],
  });
  painel(s, MX, 5.4, CW, 1.25, 'O H8 final fica 0,030 acima do Perch nativo, com IC95% inteiramente positivo, mas Holm de 0,064: numericamente acima, uma evidência moderada.', { fs: 16 });
  rodape(s, 'Fonte: o autor (2026). *Bootstrap* de arquivos com 1.000 reamostragens; classes comuns aos dois modelos; Perch nativo com pós (0,912). Lista completa no apoio.');
  notas(s, 'Significância', 'Com apenas 26 arquivos de validação, a correção para múltiplas comparações pesa. Das 22 comparações, resistem ao Holm a troca do extrator, tanto a partir da ConvNeXt quanto da textura, o ganho dos dados de campo no H8 com SVM, a vantagem do SVM sobre a regressão logística e o ganho do pós-processamento no E206. Outras diferenças, como a dos pseudorrótulos no H8, não resistem à correção. Já a vantagem do H8 final sobre o Perch nativo, de 0,030, tem intervalo de confiança inteiramente positivo, mas p ajustado de 0,064. Por isso trato como evidência moderada: o H8 fica numericamente acima do Perch nativo, sem significância após a correção. A lista completa das 22 comparações está no material de apoio.');
}

// ---------------------------------------------------------------- 25 textura + Perch
{
  const s = novo('Textura junto com o Perch', 'Testados de três formas, os descritores de textura não acrescentaram nada mensurável ao *embedding* do Perch.');
  barrasH(s, {
    x: MX, y: 2.0, w: 6.4, h: 3.1, rotW: 2.8, vmin: 0.5, vmax: 1.0, ticks: [0.5, 0.6, 0.7, 0.8, 0.9, 1.0], esp: 0.58, fs: 14,
    rotEixo: 'AUC bruta; 0,5 = acaso',
    itens: [
      { rot: 'E1 (1ª fase)', v: 0.734, cor: COR.laranja },
      { rot: 'C5s, só textura', v: 0.740, cor: COR.cinzaDado },
      { rot: 'H8, só Perch', v: 0.926, cor: COR.azul },
      { rot: 'CP precoce, textura + Perch', v: 0.928, cor: COR.aqua },
    ],
  });
  const xt = MX + 6.95, wt = SW - MX - xt;
  [
    ['Sozinha', 'no patamar da rede da 1ª fase, 0,186 abaixo do H8'],
    ['Concatenada (CP precoce)', '+0,002 sobre o H8 (*p* = 0,67)'],
    ['Por postos (CP tardio)', 'peso escolhido de 0,1; 0,006 abaixo do H8'],
  ].forEach(([t, d], i) => {
    const y = 1.95 + i * 1.2;
    T(s, t, { x: xt, y, w: wt, h: 0.4, fs: 17, bold: true, cor: COR.tinta });
    T(s, d, { x: xt, y: y + 0.42, w: wt, h: 0.7, fs: 16, cor: COR.texto, lsm: 1.05 });
  });
  painel(s, MX, 5.85, CW, 0.8, 'Nesta base, a informação útil da textura parece já estar no *embedding*.', { fs: 17 });
  rodape(s, 'Fonte: o autor (2026); Nanni et al. (2020). SVM; o C5s e o CP usam no máximo 3 janelas por gravação focal, e o H8, todas.');
  notas(s, 'Textura junto com o Perch', 'Uma pergunta herdada da linha de pesquisa do grupo era se a textura ainda acrescenta algo. Testei de três formas. Sozinha, a textura em cinco segundos fica no patamar da rede da primeira fase, com extração de cerca de 15 minutos, mas 0,186 abaixo do H8. Concatenada ao Perch, ganha 0,002, com p de 0,67. Combinada por postos, o desenvolvimento escolheu peso 0,1, e o resultado ficou 0,006 abaixo do H8. Uma ressalva: o C5s e o CP usam no máximo três janelas por gravação focal, e o H8, todas. Nesta base, a informação útil da textura parece já estar no embedding, como o oráculo da primeira fase indicava.');
}

// ---------------------------------------------------------------- 26 cobertura e grupos
{
  const s = novo('Cobertura e grupos taxonômicos', 'No recorte Perch os melhores modelos se equivalem; em cobertura de classes, o sistema completo é claramente superior.');
  tabela(s, {
    x: MX, y: 1.95, cols: [3.9, 1.45, 1.3, 1.35], fs: 14, hl: 0.48, hc: 0.62,
    cab: ['Modelo', 'Anfíbios (14)', 'Aves (19)', 'Insetos (25)'],
    linhas: [ // tab:grupos
      ['Perch nativo (pós)', '0,846', '0,949', '–'],
      ['H3 SVM (pós + Perch)', '0,865', '0,939', '–'],
      ['H8 SVM (pós + Perch)', '0,915', '0,957', '–'],
      ['H8 SVM sem PL (pós + Perch)', '0,900', '0,956', '–'],
      ['CP precoce SVM (pós + Perch)', '0,908', '**0,961**', '–'],
      { c: ['E2, comitê de 7 (pós)', '**0,940**', '0,937', '0,704'], realce: true },
    ],
  });
  const xb = MX + 8.4, wb = SW - MX - xb;
  T(s, 'Classes pontuadas, das 61', { x: xb, y: 1.9, w: wb, h: 0.3, fs: 13, cor: COR.sec });
  barrasH(s, {
    x: xb, y: 2.3, w: wb, h: 2.6, rotW: 1.4, vmin: 0, vmax: 100, ticks: [0, 50, 100], fmtT: (t) => t + '%', folga: 0.65, fs: 14,
    itens: [
      { rot: 'E2', v: 100, txt: '100%', cor: COR.aqua },
      { rot: 'H8 e CP', v: 57, txt: '57%' },
      { rot: 'H3 e H3c', v: 54, txt: '54%' },
      { rot: 'Perch nativo', v: 52, txt: '52%', cor: COR.cinzaDado },
      { rot: 'E1', v: 41, txt: '41%', cor: COR.laranja },
    ],
  });
  painel(s, MX, 5.75, CW, 0.9, 'Com as 61 classes e as desconhecidas valendo 0,5: E2 0,828 e H8 SVM 0,733, ambos só com pós.', { fs: 16 });
  rodape(s, 'Fonte: o autor (2026). Validação Site-22; cada modelo é avaliado nas classes do grupo que pontua.');
  notas(s, 'Cobertura e grupos', 'No recorte Perch os melhores modelos se equivalem, mas a cobertura muda o quadro. Os modelos adaptados com o Perch são os melhores em aves, o E2 é o melhor em anfíbios e só o E2 pontua insetos, com 0,704. Os insetos são 25 das 61 classes da validação, não têm exemplo rotulado no treino e o Perch nativo não os cobre; eles baixam a média do E2 de cerca de 0,91 para 0,83. Com todas as classes, valendo acaso as desconhecidas, o E2 tem 0,828 contra 0,733 do H8. As duas leituras são necessárias: no recorte Perch os modelos se equivalem; em cobertura, o sistema completo é claramente superior.');
}

// ---------------------------------------------------------------- 27 custo
{
  const s = novo('Custo computacional', 'No recorte Perch, a diferença de desempenho entre o modelo simples e o vencedor é pequena; a de custo, não.');
  const w = (CW - 0.6) / 2;
  [['cerca de 61 h', 'de GPU para a execução completa do E2, que chega a 0,949 com fusão', COR.tinta], ['30 s', 'de treino do H8 sem pseudorrótulos, sobre os *embeddings* prontos: 0,937 com fusão', COR.azul]].forEach(([n, t, c], i) => {
    const x = MX + i * (w + 0.6);
    rect(s, x, 1.95, w, 3.2, COR.caixa, { raio: 0.05 });
    destaque(s, x + 0.35, 2.15, w - 0.7, n, t, { fsn: 48, hn: 1.0, hr: 1.5, fs: 17, cor: c });
  });
  painel(s, MX, 5.5, CW, 1.15, 'O H8 com pseudorrótulos herda o custo do E2, porque os rótulos vêm do comitê. A comparação justa de custo é com o H8 sem PL.', { fs: 16 });
  rodape(s, 'Fonte: o autor (2026). GPU RTX 4000 Ada de 20 GB. Tempo de cada etapa no material de apoio.');
  notas(s, 'Custo', 'O custo é muito diferente. O E2 completo levou cerca de 61 horas de GPU, somando destilação, ajuste e Noisy Student de cada modelo. O H8 com pseudorrótulos herda esse custo, porque os rótulos vêm do comitê do E2. A comparação justa é com o H8 sem pseudorrótulos, que fica 0,006 abaixo do H8 com eles, sem diferença significativa. Ele usa os embeddings do Perch, extraídos uma única vez, treina em cerca de 30 segundos e chega a 0,937 com pós e fusão, contra 0,949 do E2. O tempo de cada etapa está no material de apoio.');
}

// ---------------------------------------------------------------- 28 espécies
{
  const s = novo('Análise por espécie', 'No H8 SVM final, a AUC por espécie varia muito: oito espécies chegam a 1,000, e seis classes têm um único trecho positivo.');
  const w = (CW - 0.6) / 2;
  [
    ['*Sapajus cay*, macaco-prego', '0,317', 'Uma única gravação focal. Os 13 positivos vêm todos do local S09, e as maiores pontuações caem em trechos com o bugio e o jacaré.', COR.laranja],
    ['*Pithecopus azureus*, anfíbio', '0,930', 'Nenhuma gravação focal: entra no treino só pelos trechos de campo. O Perch nativo fica em 0,670.', COR.azul],
  ].forEach(([t, n, d, c], i) => {
    const x = MX + i * (w + 0.6);
    rect(s, x, 1.95, w, 4.6, COR.caixa, { raio: 0.05 });
    T(s, t, { x: x + 0.35, y: 2.15, w: w - 0.7, h: 0.45, fs: 19, bold: true, cor: COR.tinta });
    T(s, n, { x: x + 0.35, y: 2.7, w: w - 0.7, h: 1.0, font: F.titulo, fs: 54, bold: true, cor: c, valign: 'middle' });
    T(s, 'AUC do H8 final', { x: x + 0.35, y: 3.7, w: w - 0.7, h: 0.35, fs: 14, cor: COR.sec });
    T(s, d, { x: x + 0.35, y: 4.2, w: w - 0.7, h: 2.1, fs: 17, cor: COR.texto, lsm: 1.1 });
  });
  rodape(s, 'Fonte: o autor (2026). H8 com pós e fusão; Perch nativo com pós. Tabela completa no material de apoio.');
  notas(s, 'Análise por espécie', 'Para dar concretude aos números, a AUC por espécie do H8 final. O retrato tem muita variância: oito espécies chegam a 1,000, e seis classes têm um único trecho positivo. Entre os piores casos com estimativa confiável estão o macaco-prego e o jacaré, com uma única gravação focal cada. No macaco-prego a ordenação chega a se inverter: os 13 positivos vêm todos do local S09, e as maiores pontuações caem em trechos de outros locais com o bugio e o jacaré. No sentido oposto, dois anfíbios sem nenhuma gravação focal entram no treino só pelos trechos de campo e chegam a 0,930 e 0,911. O Pithecopus azureus, por exemplo, fica em 0,670 no Perch nativo. É o efeito dos dados de campo na escala de uma espécie.');
}

// ---------------------------------------------------------------- 29 focal x campo
{
  const s = novo('Desempenho focal e desempenho em campo', 'A ordem dos modelos nas gravações focais não prevê bem a ordem em campo.');
  const x0 = MX + 0.75, y0 = 2.0, w = 6.9, h = 3.85, xmin = 0.2, xmax = 0.9, ymin = 0.65, ymax = 1.0;
  const px = (v) => x0 + (v - xmin) / (xmax - xmin) * w, py = (v) => y0 + h - (v - ymin) / (ymax - ymin) * h;
  [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9].forEach((t) => {
    linha(s, px(t), y0, px(t), y0 + h, COR.grade, 0.75);
    T(s, fmt(t, 1), { x: px(t) - 0.3, y: y0 + h + 0.04, w: 0.6, h: 0.26, fs: 12, cor: COR.sec, align: 'center' });
  });
  [0.70, 0.80, 0.90, 1.0].forEach((t) => {
    linha(s, x0, py(t), x0 + w, py(t), COR.grade, 0.75);
    T(s, fmt(t, 2), { x: x0 - 0.68, y: py(t) - 0.13, w: 0.6, h: 0.26, fs: 12, cor: COR.sec, align: 'right', valign: 'middle' });
  });
  T(s, 'F1-macro nas gravações focais (5 folds, 170 classes)', { x: x0, y: y0 + h + 0.32, w, h: 0.28, fs: 13, cor: COR.sec, align: 'center' });
  T(s, 'AUC bruta em campo', { x: MX - 0.05, y: y0 - 0.36, w: 3, h: 0.28, fs: 13, cor: COR.sec });
  const pts = [ // F1 focal (tab:focal) x AUC bruta (tab:site22-completa)
    ['E1', 0.787, 0.734, 1, [0.14, -0.04]], ['E206', 0.778, 0.727, 1, [-0.85, 0.06]],
    ['H3 log.', 0.820, 0.858, 2, [0.14, 0.12]], ['H3 SVM', 0.814, 0.888, 2, [-1.0, 0]],
    ['CP log.', 0.819, 0.872, 2, [0.14, -0.14]], ['CP SVM', 0.809, 0.928, 2, [-1.0, 0]],
    ['C5s log.', 0.305, 0.744, 2, [-0.25, -0.33]], ['C5s SVM', 0.295, 0.740, 2, [-0.45, 0.26]],
    ['H3c SVM', 0.359, 0.722, 2, [0.14, -0.1]], ['H3c log.', 0.353, 0.713, 2, [0.14, 0.18]],
  ];
  pts.forEach(([r, fx, fy, fase, [dx, dy]]) => {
    circulo(s, px(fx), py(fy), 0.19, fase === 1 ? COR.laranja : COR.azul);
    T(s, r, { x: px(fx) + dx, y: py(fy) + dy - 0.14, w: 0.95, h: 0.28, fs: 12, cor: COR.texto });
  });
  legenda(s, x0 + 0.1, y0 + h + 0.68, [[COR.laranja, '1ª fase: CNN ajustada, 40 s', 3.2], [COR.azul, '2ª fase: 5 s e classificador linear', 3.6]]);
  const xt = x0 + w + 0.55, wt = SW - MX - xt;
  T(s, 'E1 e E206 vão bem nas gravações focais e ficam no patamar da textura em campo.', { x: xt, y: 2.0, w: wt, h: 1.5, fs: 17, cor: COR.texto, lsm: 1.1 });
  painel(s, xt, 3.8, wt, 1.6, 'Só os modelos com o Perch são bons nas duas avaliações.', { fs: 17, bold: true });
  rodape(s, 'Fonte: o autor (2026). Em campo, o C5s e o CP treinaram também com trechos do S22; o F1 do E206 refere-se às 170 classes comuns.');
  notas(s, 'Desempenho focal e em campo', 'Este gráfico cruza as duas avaliações. No eixo horizontal, o F1-macro nas gravações focais; no vertical, a AUC bruta em campo. A ordem não se mantém bem: E1 e E206 estão entre os melhores nas gravações focais, mas em campo ficam no patamar da textura. Só os modelos com o Perch são bons nas duas avaliações, e o H3c fica no patamar da textura em ambas. Avaliar só nas gravações focais, como na primeira fase, poderia levar a escolhas piores: no H3, a logística tem F1 um pouco maior, 0,820 contra 0,814, mas o SVM é melhor em campo, 0,888 contra 0,858. E o 0,820 do H3 é otimista, porque o Perch provavelmente viu parte dessas gravações focais em seu treino.');
}

// ---------------------------------------------------------------- 30 ameaças
{
  const s = novo('Ameaças à validade', 'Uma auditoria final conferiu a divisão, os pseudorrótulos, o *prior* de local e a padronização. Restam estas ressalvas.');
  tabela(s, {
    x: MX, y: 1.95, cols: [5.6, 6.533], fs: 15, hl: 0.85, alin: ['left', 'left'],
    cab: ['Ameaça', 'Consequência'],
    linhas: [
      ['Validação pequena: 262 trechos de 26 arquivos, de 8 locais', 'IC95% de ±0,03 a 0,04 nos melhores modelos; diferenças abaixo de 0,02 não são conclusivas'],
      ['Cerca de 50 variantes avaliadas nos mesmos trechos', 'destacar a melhor sem ressalva é otimista; daí o Holm'],
      ['Épocas do E2 escolhidas na validação, também nos professores dos pseudorrótulos', 'E2 otimista; no H8, a ablação limita o efeito a +0,020 no bruto, sem significância'],
      ['Protocolo focal sem partição por autor; o Perch pode ter visto as gravações', 'números focais otimistas'],
    ],
  });
  rodape(s, 'Fonte: o autor (2026). As demais ameaças estão na seção de ameaças à validade da monografia.');
  notas(s, 'Ameaças à validade', 'Por fim, as ressalvas. Uma auditoria final conferiu a divisão, os pseudorrótulos, o prior de local e a padronização, mas restam ameaças. A principal é o tamanho da validação: com 26 arquivos de oito locais, o intervalo de confiança é de 0,03 a 0,04 para mais ou para menos nos melhores modelos, e diferenças menores que cerca de 0,02 não são conclusivas. Cerca de 50 variantes foram avaliadas nos mesmos trechos, daí a correção de Holm. Os números do E2 são otimistas, porque época e comitê foram escolhidos na validação; os professores dos pseudorrótulos também, e 5,4% das janelas pseudorrotuladas vêm de locais da validação, efeito que a ablação limita a 0,020 no bruto. No protocolo focal, a falta de partição por autor e a chance de o Perch já ter ouvido as gravações tornam os números otimistas. As demais ressalvas estão na monografia.');
}

// ---------------------------------------------------------------- 31 respostas
{
  const s = novo('Respostas às perguntas', 'Retomando as três perguntas do início.');
  const cols = [
    ['(i)', 'Melhor esquema', 'Nas gravações focais, a rede ajustada à tarefa (0,787). Na 2ª fase, o linear sobre o Perch congelado chegou a 0,820, número otimista.'],
    ['(ii)', 'O que se mantém em campo', 'Pouco, sem dados de campo: o E1 caiu para 0,734. Com os componentes do vencedor, o H8 chega a 0,943, perto do E2 (0,949), mas sem pontuar insetos.'],
    ['(iii)', 'De onde vem o ganho', 'Do extrator (+0,166), depois dos dados de campo (+0,037). A textura não soma ganho mensurável ao Perch.'],
  ];
  const cw = (CW - 2 * 0.45) / 3;
  cols.forEach(([n, t, d], i) => {
    const x = MX + i * (cw + 0.45);
    rect(s, x, 1.85, cw, 4.85, i === 2 ? COR.realce : COR.caixa, { raio: 0.04 });
    T(s, n, { x: x + 0.3, y: 2.0, w: 1.2, h: 0.65, font: F.titulo, fs: 32, bold: true, cor: COR.azul, valign: 'bottom' });
    T(s, t, { x: x + 0.3, y: 2.75, w: cw - 0.6, h: 0.8, fs: 19, bold: true, cor: COR.tinta, lsm: 1.0 });
    T(s, d, { x: x + 0.3, y: 3.65, w: cw - 0.6, h: 2.9, fs: 17, cor: COR.texto, lsm: 1.12 });
  });
  rodape(s, 'Fonte: o autor (2026). Em campo, AUC no recorte Perch; nas gravações focais, F1-macro.');
  notas(s, 'Respostas às perguntas', 'Retomando as perguntas, depois da revisão de literatura que sustentou as escolhas do trabalho. Primeira: nas gravações focais, ajustar a rede foi decisivo, 0,787 contra 0,269 do melhor clássico; na segunda fase, o linear sobre o Perch congelado chegou a 0,820, número otimista, porque o Perch provavelmente viu parte dessas gravações, e os pares entre fases não foram testados. Segunda: pouco se mantém em campo quando o modelo só viu gravações focais; com os componentes do vencedor, o H8 chega a 0,943, perto do E2, mas sem cobrir insetos: com as 61 classes, 0,828 contra 0,733. Terceira: o ganho vem principalmente do extrator, depois dos dados de campo, e a textura não soma ganho mensurável.');
}

// ---------------------------------------------------------------- 32 implicações
{
  const s = novo('Implicações práticas', 'Uma sequência de baixo custo para quem desenvolve sistemas de identificação acústica.');
  const passos = [
    ['Classificador linear sobre um modelo de fundação', 'Barato e já perto do vencedor nas classes que o Perch cobre.'],
    ['Dados do domínio de campo', 'A segunda maior contribuição, sobretudo nos anfíbios: do H3 ao H8, brutos, de 0,815 a 0,908.'],
    ['Avaliação por local', 'A avaliação só em gravações focais pode levar a escolher o modelo errado.'],
  ];
  const bw = (CW - 2 * 0.5) / 3;
  passos.forEach(([t, d], i) => {
    const x = MX + i * (bw + 0.5);
    rect(s, x, 1.9, bw, 4.75, COR.caixa, { raio: 0.04 });
    T(s, String(i + 1), { x: x + 0.3, y: 2.05, w: 0.8, h: 0.75, font: F.titulo, fs: 36, bold: true, cor: COR.azul, valign: 'bottom' });
    T(s, t, { x: x + 0.3, y: 2.95, w: bw - 0.6, h: 1.0, fs: 19, bold: true, cor: COR.tinta, lsm: 1.05 });
    T(s, d, { x: x + 0.3, y: 4.05, w: bw - 0.6, h: 2.3, fs: 17, cor: COR.texto, lsm: 1.12 });
  });
  rodape(s, 'Fonte: o autor (2026).');
  notas(s, 'Implicações práticas', 'A implicação prática é uma sequência barata. Primeiro, antes de treinar redes grandes, testar um classificador linear sobre o embedding de um modelo de fundação de bioacústica: é barato e já fica perto do vencedor nas classes que o Perch cobre; sobre uma CNN genérica, não. Depois, incluir no treino dados do domínio de campo, ainda que poucos. Foi a segunda maior contribuição, sobretudo nos anfíbios, cuja AUC passa de 0,815 no H3 para 0,908 no H8, ambos brutos. E avaliar em paisagens sonoras de locais separados, porque a avaliação só em gravações focais pode levar a escolher o modelo errado. Do lado metodológico, ficam o protocolo comum, os testes pareados com correção de Holm e a auditoria de vazamento.');
}

// ---------------------------------------------------------------- 33 limitações e futuros
{
  const s = novo('Limitações e trabalhos futuros', 'Cada limitação principal aponta para um trabalho futuro.');
  tabela(s, {
    x: MX, y: 1.95, cols: [6.0, 6.133], fs: 16, hl: 0.68, hc: 0.55, alin: ['left', 'left'],
    cab: ['Limitação', 'Trabalho futuro'],
    linhas: [
      ['Validação pequena e uma única divisão por local', 'repetir em outras divisões por local'],
      ['Adaptados não pontuam insetos', 'obter dados de insetos e anfíbios'],
      ['Comitê do E2 com saídas em escalas diferentes', 'normalizar as pontuações antes da média'],
      ['E2 com épocas e comitê escolhidos na validação', 'escolher as épocas sem a validação'],
      ['Protocolo focal sem partição por autor', 'partições agrupadas por autor'],
      ['Perch usado só congelado', 'ajuste fino do Perch e outros extratores'],
    ],
  });
  rodape(s, 'Fonte: o autor (2026).');
  notas(s, 'Limitações e trabalhos futuros', 'As limitações principais são a validação de campo pequena e única, a falta de cobertura de insetos nos modelos adaptados, as saídas em escalas diferentes que prejudicam o comitê do E2 e o otimismo dos números do E2 e do protocolo focal. Os trabalhos futuros atacam cada uma: repetir a avaliação em outras divisões por local e fazer a média; obter dados de insetos e anfíbios para o especialista e para os modelos adaptados; normalizar as pontuações de cada modelo antes do comitê; escolher as épocas sem recorrer à validação; usar partições agrupadas por autor e medir o vazamento diretamente; e testar o ajuste fino do próprio Perch e outros extratores, como o AudioProtoPNet.');
}

// ---------------------------------------------------------------- 34 encerramento
{
  const s = escuro();
  T(s, 'Obrigado', { x: 0.7, y: 1.2, w: 11, h: 1.0, font: F.titulo, fs: 54, bold: true, cor: COR.tinta, valign: 'bottom' });
  T(s, 'Carlos Emanuel Izidoro Barbosa', { x: 0.7, y: 2.4, w: 11, h: 0.45, fs: 20, bold: true, cor: COR.tinta, valign: 'middle' });
  T(s, 'Orientador: Prof. Dr. Yandre Maldonado e Gomes da Costa\nUniversidade Estadual de Maringá, Departamento de Informática', { x: 0.7, y: 2.9, w: 11, h: 0.7, fs: 14, cor: COR.sec, lsm: 1.1 });
  T(s, 'Perguntas e comentários da banca', { x: 0.7, y: 3.85, w: 11, h: 0.4, fs: 16, cor: COR.muda });
  notas(s, 'Encerramento', 'Agradeço a atenção da banca e do público, e ao professor Yandre pela orientação. Fico à disposição para perguntas. Depois deste slide há material de apoio, com os parâmetros, as tabelas completas, todas as comparações pareadas, o custo de cada etapa e a análise por espécie, caso alguma pergunta precise deles.');
}

// ================================================================== APOIO
let ap = 0;
const apoio = (titulo, lead) => { ap += 1; const s = novo(titulo, lead, { apoio: 'A' + ap }); numero -= 1; return s; };
const notaApoio = (s, t, txt) => { s.addNotes(txt); ROTEIRO.push({ n: 'A' + ap, titulo: t, texto: txt }); };

{
  const s = apoio('Guia das siglas dos modelos', null);
  tabela(s, {
    x: MX, y: 1.25, cols: [1.6, 0.8, 2.0, 7.733], fs: 12, hl: 0.34, alin: ['left', 'center', 'left', 'left'],
    cab: ['Sigla', 'Fase', 'Cenário', 'Descrição'],
    linhas: [ // tab:siglas
      ['B0', '1ª', 'referência', 'classe majoritária e sorteio estratificado'],
      ['C1', '1ª', 'clássico', 'textura (GLCM, LBP e Gabor) com XGBoost e *Random Forest*'],
      ['C2', '1ª', 'clássico', 'textura (LPQ e RLBP) em quatro visões, com SVM χ²'],
      ['H1', '1ª', 'híbrido', 'ConvNeXt congelada (ImageNet) e SVM linear'],
      ['H2', '1ª', 'híbrido', 'ConvNeXt ajustada no próprio *fold* e SVM linear'],
      ['E1', '1ª', 'ponta a ponta', 'ConvNeXt ajustada à tarefa, com 170 classes'],
      ['E206', '1ª', 'ponta a ponta', 'como o E1, com 206 classes e aumento de dados'],
      { sep: true },
      ['Perch nativo', '2ª', 'referência', 'classificador do próprio Perch v2, sem nenhum treino'],
      ['E2', '2ª', 'ponta a ponta', 'reimplementação da solução vencedora (comitê de CNNs)'],
      ['C5s', '2ª', 'clássico', 'textura do C2 em trechos de 5 s, de 0 a 16 kHz'],
      ['H3', '2ª', 'híbrido', 'linear sobre o *embedding* do Perch, só com gravações focais'],
      ['H3c', '2ª', 'controle', 'como o H3, com a ConvNeXt (ImageNet) no lugar do Perch'],
      ['H8', '2ª', 'híbrido', 'como o H3, com trechos de campo (e pseudorrótulos no SVM)'],
      ['CP', '2ª', 'clássico + Perch', 'textura do C5s com o Perch: concatenada (precoce) ou por postos (tardio)'],
    ],
  });
  rodape(s, 'Fonte: o autor (2026), Tabela 1 da monografia. A letra inicial indica o cenário; a numeração segue o código e os registros dos experimentos.');
  notaApoio(s, 'Guia das siglas', 'Slide de apoio com todas as siglas dos modelos das duas fases.');
}

{
  const s = apoio('Parâmetros da 1ª fase', null);
  tabela(s, {
    x: MX, y: 1.25, cols: [2.3, 9.833], fs: 11.5, hl: 0.315, alin: ['left', 'left'],
    cab: ['Etapa', 'Parâmetros'],
    linhas: [ // tab:parametros1
      ['Áudio', '32 kHz; 40 s; Butterworth de 5ª ordem, passa-baixa de 6 kHz'],
      ['Espectrograma', 'janela FFT de 2.048; salto de 512; mel-log de 128 bandas; faixa de 120 dB; HPSS'],
      ['Janelas', '5 janelas fixas; largura de 1/3 da imagem; cerca de 50% de sobreposição'],
      ['ROI', 'subtração de mediana nos dois eixos; limiar 10'],
      ['GLCM', 'distâncias 1, 3 e 5; ângulos 0°, 45°, 90° e 135°; 256 níveis; 5 propriedades'],
      ['LBP', 'raio 3; 24 vizinhos; uniforme; 26 posições'],
      ['Gabor', '4 orientações; σ de 3 e 5; λ de 0,78 e 1,57; γ de 0,5; núcleo 21 por 21'],
      ['LPQ', 'janela 7 por 7; ρ de 0,9; 256 posições'],
      ['RLBP', 'raio 3; 24 vizinhos; limiar 3; 26 posições'],
      ['XGBoost', '200 árvores; profundidade 6; taxa de 0,3; hist em GPU; classes balanceadas'],
      ['RF', '200 árvores; profundidade máxima 30; mínimo de 10 amostras por folha'],
      ['SVM χ²', '2 passos de amostragem aditiva; C = 1; balanceada; calibração em 3 partições'],
      ['SVM linear (H1/H2)', 'C = 1; balanceada; tolerância 10⁻⁴; L-BFGS em GPU; até 5.000 iterações'],
      ['ConvNeXt', 'convnext_base; pesos da ImageNet; 512 colunas; normalização da ImageNet'],
      { c: ['Treino (E1/E206)', '30 épocas; lote de 64; AdamW; taxa de 10⁻⁴; decaimento de 10⁻²; aquecimento de 3 épocas e cosseno; perda ponderada; recorte aleatório de 30% a 100%'], h: 0.48 },
      ['Protocolo', '5 *folds* estratificados; semente 42; mínimo de 20 amostras; 1.000 reamostragens; α de 0,05'],
    ],
  });
  rodape(s, 'Fonte: o autor (2026), Tabela 19 da monografia.');
  notaApoio(s, 'Parâmetros da 1ª fase', 'Slide de apoio com os parâmetros efetivamente usados na primeira fase.');
}

{
  const s = apoio('Parâmetros da 2ª fase', null);
  tabela(s, {
    x: MX, y: 1.25, cols: [2.3, 9.833], fs: 11.5, hl: 0.42, alin: ['left', 'left'],
    cab: ['Etapa', 'Parâmetros'],
    linhas: [ // tab:parametros2
      ['Entrada', '32 kHz; 5 s; normalização pelo máximo; mel de magnitude em dB; FFT de 2.048; 0 a 16 kHz; 128 × 384 (salto 417) ou 160 × 512 (salto 313); 80 dB'],
      ['Alvos', '1 no rótulo primário; 0,5 nos secundários; alvo normalizado na entropia cruzada'],
      ['Destilação (E2)', '11 épocas; taxa de 5 × 10⁻⁴; lote de 64; *one-cycle*; *MixUp* 0,5; decaimento de 10⁻²; 6 janelas por gravação focal'],
      ['Supervisionado (E2)', '12 épocas (40 no especialista); taxa de 2 × 10⁻⁴; *MixUp* 0,5; injetor LSS em 25% dos exemplos, soma 0,5, 2 trechos limpos por lote'],
      ['*Noisy Student* (E2)', 'pseudorrótulos com potência 2,0 e soma limitada a 0,75; injeção de PL 0,75 e de LSS 0,1875; *drop-path* 0,15'],
      ['Pós-processamento', '*prior* de local λ = 0,5; máximo do arquivo α = 0,2; núcleos [1/3; 1/3; 1/3] (anfíbios e insetos) e [0,2; 0,6; 0,2]; gênero α = 0,15; classe α = 0,05; TTA de ±2 quadros'],
      ['Fusão', 'postos; 0,8 do modelo e 0,2 do Perch nativo nas 203 classes cobertas'],
      ['Classificador linear', 'L-BFGS em GPU; 300 iterações; classes balanceadas; SVM C = 10⁻⁵; logística C = 10⁻³ (Perch e CP) ou 10⁻² (C5s); C5s SVM C = 10⁻⁴; H3c: SVM 10⁻⁵ e logística 10⁻⁴'],
      ['H3c', 'ConvNeXt-Base (timm), ImageNet, congelada e sem cabeça; mel do E2 levado a [0; 1], 3 canais, normalização ImageNet; 1.024 valores; janelas do H3'],
      ['H8', 'W = 10; logística N = 0; SVM N = 20.000 (5.612 trechos após o limiar de 0,5); pseudorrótulos da 3ª iteração do E2'],
      ['Textura (C5s)', 'mel do E2 em dB (−80 a 0) e 8 bits; 4 faixas de 32 bandas; LPQ (256) + RLBP (26) por faixa; 1.128 valores; até 3 janelas por gravação; mapa χ² com 2 passos'],
      ['CP', 'PCA com 256 componentes; peso da textura no CP tardio de 0,1 (SVM) e 0 (logística)'],
    ],
  });
  rodape(s, 'Fonte: o autor (2026), Tabela 20 da monografia.');
  notaApoio(s, 'Parâmetros da 2ª fase', 'Slide de apoio com os parâmetros da segunda fase, incluindo as escolhas próprias da reimplementação.');
}

{
  const s = apoio('Escolhas feitas no desenvolvimento', 'AUC das predições fora da partição no S22; nenhuma escolha dos cenários adaptados usou os 262 trechos de validação. Em negrito, a opção escolhida.');
  const cab = ['Escolha', 'Opção', 'Logística', 'SVM'];
  const cols = [2.2, 1.3, 1.1, 1.1];
  tabela(s, {
    x: MX, y: 1.9, cols, cab, fs: 11.5, hl: 0.27,
    linhas: [ // tab:dev
      ['*C* (Perch)', '10⁻⁵', '0,822', '**0,856**'], ['', '10⁻⁴', '0,843', '0,855'], ['', '10⁻³', '**0,850**', '0,846'], ['', '10⁻²', '0,840', '0,818'], { sep: true },
      ['*C* (H3c)', '10⁻⁵', '0,690', '**0,727**'], ['', '10⁻⁴', '**0,711**', '0,714'], ['', '10⁻³', '0,710', '0,699'], ['', '10⁻²', '0,701', '0,683'], { sep: true },
      ['*C* (C5s)', '10⁻⁵', '0,660', '0,674'], ['', '10⁻⁴', '0,687', '**0,689**'], ['', '10⁻³', '0,696', '0,680'], ['', '10⁻²', '**0,700**', '0,675'], { sep: true },
      ['*C* (CP precoce)', '10⁻⁵', '0,825', '**0,856**'], ['', '10⁻⁴', '0,847', '0,853'], ['', '10⁻³', '**0,848**', '0,840'], ['', '10⁻²', '0,835', '0,804'],
    ],
  });
  tabela(s, {
    x: MX + 6.4, y: 1.9, cols, cab, fs: 11.5, hl: 0.27,
    linhas: [
      ['H8: *W*, *N*', '1, 0', '0,851', '0,838'], ['', '1, 20.000', '0,834', '0,853'], ['', '3, 0', '0,861', '0,857'], ['', '3, 20.000', '0,841', '0,871'], ['', '10, 0', '**0,871**', '0,872'], ['', '10, 20.000', '0,852', '**0,886**'], { sep: true },
      ['PCA do CP', '128', '0,865', '0,889'], ['', '256', '**0,869**', '**0,894**'], ['', '512', '0,856', '0,887'], { sep: true },
      ['Peso da textura', '0', '**0,871**', '0,886'], ['', '0,1', '0,869', '**0,887**'], ['', '0,2', '0,866', '0,884'],
    ],
  });
  rodape(s, 'Fonte: o autor (2026), Tabela 21 da monografia. No H3c SVM, como no Perch, o melhor *C* ficou no limite da grade, mantida igual para isolar o extrator.');
  notaApoio(s, 'Escolhas no desenvolvimento', 'Slide de apoio: todas as escolhas de hiperparâmetros da segunda fase foram feitas no conjunto de desenvolvimento, com predições fora da partição no S22.');
}

const VARIANTES = [ // tab:site22-completa: [variante, rec. Perch, desc=0,5, cobertura, anfíbios, aves]
  ['Perch nativo (bruto)', '0,896', '0,708', '52%', '0,799', '0,952'], ['Perch nativo (pós)', '0,912', '0,716', '52%', '0,846', '0,949'],
  ['E1', '0,734', '0,596', '41%', '0,786', '0,718'], ['E1_pp', '0,785', '0,617', '41%', '0,825', '0,772'], ['E1_pp_perch', '0,835', '0,637', '41%', '0,872', '0,823'],
  ['E206', '0,727', '0,616', '54%', '0,744', '0,702'], ['E206_pp', '0,846', '0,673', '54%', '0,911', '0,800'], ['E206_pp_perch', '0,878', '0,690', '54%', '0,912', '0,852'],
  ['C5s_log', '0,744', '0,633', '57%', '0,790', '0,708'], ['C5s_log_pp', '0,778', '0,649', '57%', '0,858', '0,722'], ['C5s_log_pp_perch', '0,834', '0,678', '57%', '0,868', '0,809'],
  ['C5s_svm', '0,740', '0,631', '57%', '0,801', '0,694'], ['C5s_svm_pp', '0,760', '0,641', '57%', '0,829', '0,712'], ['C5s_svm_pp_perch', '0,822', '0,674', '57%', '0,853', '0,799'],
  ['CP_precoce_log', '0,872', '0,706', '57%', '0,802', '0,911'], ['CP_precoce_log_pp', '0,893', '0,718', '57%', '0,850', '0,915'], ['CP_precoce_log_pp_perch', '0,918', '0,732', '57%', '0,864', '0,949'],
  ['CP_precoce_svm', '0,928', '0,735', '57%', '0,898', '0,945'], ['CP_precoce_svm_pp', '0,929', '0,735', '57%', '0,905', '0,941'], ['CP_precoce_svm_pp_perch', '0,942', '0,742', '57%', '0,908', '0,961'],
  ['CP_tardio_log (= H8_log)', '0,885', '0,711', '57%', '0,845', '0,902'], ['CP_tardio_log_pp (a)', '0,873', '0,705', '57%', '0,843', '0,885'], ['CP_tardio_log_pp_perch (a)', '0,913', '0,726', '57%', '0,871', '0,934'],
  ['CP_tardio_svm', '0,920', '0,728', '57%', '0,909', '0,923'], ['CP_tardio_svm_pp (a)', '0,910', '0,723', '57%', '0,916', '0,903'], ['CP_tardio_svm_pp_perch (a)', '0,934', '0,735', '57%', '0,915', '0,942'],
  ['H3_log', '0,858', '0,680', '54%', '0,783', '0,893'], ['H3_log_pp', '0,878', '0,691', '54%', '0,840', '0,894'], ['H3_log_pp_perch', '0,906', '0,705', '54%', '0,857', '0,930'],
  ['H3_svm', '0,888', '0,696', '54%', '0,815', '0,925'], ['H3_svm_pp', '0,893', '0,698', '54%', '0,853', '0,911'], ['H3_svm_pp_perch', '0,915', '0,709', '54%', '0,865', '0,939'],
  ['H3c_log', '0,713', '0,615', '54%', '0,679', '0,718'], ['H3c_log_pp', '0,726', '0,622', '54%', '0,727', '0,711'], ['H3c_log_pp_perch', '0,792', '0,656', '54%', '0,784', '0,786'],
  ['H3c_svm', '0,722', '0,619', '54%', '0,687', '0,728'], ['H3c_svm_pp', '0,737', '0,628', '54%', '0,735', '0,724'], ['H3c_svm_pp_perch', '0,807', '0,663', '54%', '0,797', '0,803'],
  ['H8_log', '0,885', '0,711', '57%', '0,845', '0,902'], ['H8_log_pp', '0,907', '0,722', '57%', '0,891', '0,909'], ['H8_log_pp_perch', '0,932', '0,735', '57%', '0,896', '0,948'],
  ['H8_svm', '0,926', '0,731', '57%', '0,908', '0,933'], ['H8_svm_pp', '0,929', '0,733', '57%', '0,920', '0,931'], ['H8_svm_pp_perch', '0,943', '0,740', '57%', '0,915', '0,957'],
  ['H8_svm_semPL', '0,906', '0,725', '57%', '0,859', '0,933'], ['H8_svm_semPL_pp', '0,917', '0,730', '57%', '0,894', '0,927'], ['H8_svm_semPL_pp_perch', '0,937', '0,740', '57%', '0,900', '0,956'],
  ['E2 (comitê de 7, pós)', '0,946', '0,828', '100%', '0,940', '0,937'], ['E2 (comitê de 7, pós + Perch)', '0,949', '–', '100%', '–', '–'],
];
[[0, 17], [17, 33], [33, VARIANTES.length]].forEach(([a, b], k) => {
  const s = apoio('Todas as variantes na validação Site-22 (' + (k + 1) + ' de 3)', null);
  tabela(s, {
    x: MX, y: 1.2, cols: [4.4, 1.55, 1.55, 1.5, 1.55, 1.583], fs: 12, hl: 0.305, hc: 0.36,
    cab: ['Variante', 'Recorte Perch', 'Desc. = 0,5', 'Cobertura', 'Anfíbios', 'Aves'], linhas: VARIANTES.slice(a, b),
  });
  rodape(s, 'Fonte: o autor (2026), Tabela 22 da monografia. _pp: pós-processamento; _perch: fusão com o Perch nativo. (a) O CP tardio produz postos, e o pós supõe probabilidades.');
  notaApoio(s, 'Variantes Site-22', 'Slide de apoio com todas as variantes avaliadas no protocolo de campo, em todos os recortes.');
});

const PARES = [ // tab:pareados-completa
  { grupo: 'Extrator' },
  ['H3c × H3 (SVM)', '−0,166', '[−0,212; −0,126]', '<0,001', '0,022'], ['H3c × H3 (logística)', '−0,144', '[−0,187; −0,101]', '<0,001', '0,022'],
  ['H3c SVM × E1', '+0,005', '[−0,058; 0,066]', '0,970', '1,000'], ['H3 logística × Perch nativo', '−0,062', '[−0,096; −0,025]', '0,004', '0,064'],
  ['H3 SVM × Perch nativo', '−0,032', '[−0,056; 0,006]', '0,112', '0,784'], ['C5s × H8 (SVM)', '−0,186', '[−0,241; −0,144]', '<0,001', '0,022'],
  { grupo: 'Dados de campo' },
  ['H8 × H3 (logística)', '+0,025', '[0,002; 0,043]', '0,024', '0,264'], ['H8 × H3 (SVM)', '+0,037', '[0,006; 0,053]', '0,002', '0,034'],
  ['H8 SVM sem PL × H3 SVM', '+0,016', '[−0,002; 0,033]', '0,088', '0,704'], ['H8 SVM com PL × sem PL', '+0,020', '[−0,002; 0,031]', '0,078', '0,702'],
  ['H8 SVM com PL × sem PL (pós + Perch)', '+0,006', '[−0,002; 0,012]', '0,114', '0,784'],
  { grupo: 'Classificador e pós-processamento' },
  ['SVM × logística (H8)', '+0,041', '[0,024; 0,058]', '<0,001', '0,022'], ['Pós × bruto (H8 logística)', '+0,022', '[0,000; 0,035]', '0,056', '0,560'],
  ['Pós × bruto (E206)', '+0,119', '[0,050; 0,178]', '<0,001', '0,022'],
  { grupo: 'Modelo final contra referências' },
  ['H8 SVM (bruto) × Perch nativo', '+0,014', '[−0,011; 0,046]', '0,214', '0,940'], ['H8 SVM (pós + Perch) × Perch nativo', '+0,030', '[0,013; 0,056]', '0,004', '0,064'],
  ['H8 SVM sem PL (pós + Perch) × Perch nativo', '+0,025', '[0,010; 0,050]', '0,004', '0,064'], ['H8 SVM (pós + Perch) × E206 (pós + Perch)', '+0,065', '[0,029; 0,102]', '0,004', '0,064'],
  ['H8 log. (pós + Perch) × E206 (pós + Perch)', '+0,054', '[0,011; 0,091]', '0,018', '0,216'],
  { grupo: 'Textura somada ao Perch' },
  ['CP precoce × H8 (SVM)', '+0,002', '[−0,010; 0,012]', '0,674', '1,000'], ['CP tardio × H8 (SVM)', '−0,006', '[−0,014; 0,003]', '0,188', '0,940'],
  ['CP precoce × H8 (logística)', '−0,013', '[−0,030; 0,010]', '0,246', '0,940'],
];
[[0, 13], [13, PARES.length]].forEach(([a, b], k) => {
  const s = apoio('As 22 comparações pareadas em campo (' + (k + 1) + ' de 2)', null);
  tabela(s, {
    x: MX, y: 1.25, cols: [5.4, 1.4, 2.4, 1.3, 1.633], fs: 12.5, hl: 0.37, hc: 0.4,
    cab: ['Comparação (A × B)', 'ΔAUC', 'IC95%', '*p*', '*p* (Holm)'], linhas: PARES.slice(a, b),
  });
  rodape(s, 'Fonte: o autor (2026), Tabela 23 da monografia. Holm sobre as 22; Perch nativo sempre com pós (0,912); classes comuns; *bootstrap* de arquivos.');
  notaApoio(s, 'Comparações pareadas', 'Slide de apoio com todas as comparações pareadas do protocolo de campo, agrupadas por tipo.');
});

{
  const s = apoio('Resultados completos no protocolo focal', '5 *folds*, 170 classes e 35.297 amostras; média ± desvio padrão nos *folds*.');
  tabela(s, {
    x: MX, y: 1.85, cols: [0.6, 2.4, 1.75, 1.75, 1.85, 1.3, 1.0], fs: 12, hl: 0.3, alin: ['left', 'left', 'center', 'center', 'center', 'center', 'center'],
    cab: ['Fase', 'Modelo', 'Acurácia', 'F1-macro', 'IC95% F1', 'Revocação', 'Top-5'],
    linhas: [ // tab:focal
      ['1ª', 'B0 maioria', '0,014 ± 0,000', '0,000 ± 0,000', '[0,000; 0,000]', '0,006', '–'],
      ['1ª', 'B0 estratificado', '0,011 ± 0,000', '0,007 ± 0,000', '[0,006; 0,007]', '0,006', '–'],
      ['1ª', 'C1', '0,227 ± 0,004', '0,187 ± 0,005', '[0,183; 0,192]', '0,192', '0,459'],
      ['1ª', 'C2', '0,345 ± 0,004', '0,269 ± 0,006', '[0,265; 0,275]', '0,255', '0,570'],
      ['1ª', 'H1', '0,347 ± 0,004', '0,306 ± 0,005', '[0,302; 0,314]', '0,287', '0,549'],
      ['1ª', 'H2', '0,801 ± 0,003', '0,781 ± 0,006', '[0,777; 0,788]', '0,769', '0,888'],
      ['1ª', 'E1', '0,813 ± 0,001', '0,787 ± 0,003', '[0,781; 0,792]', '0,787', '0,923'],
      { sep: true },
      ['2ª', 'C5s SVM', '0,339 ± 0,004', '0,295 ± 0,007', '[0,290; 0,302]', '0,274', '0,588'],
      ['2ª', 'C5s logística', '0,329 ± 0,005', '0,305 ± 0,007', '[0,301; 0,314]', '0,276', '0,587'],
      ['2ª', 'CP precoce SVM', '0,829 ± 0,004', '0,809 ± 0,006', '[0,804; 0,816]', '0,792', '0,943'],
      ['2ª', 'CP precoce logística', '0,831 ± 0,004', '0,819 ± 0,004', '[0,814; 0,824]', '0,811', '0,946'],
      ['2ª', 'H3 SVM', '0,836 ± 0,006', '0,814 ± 0,009', '[0,809; 0,820]', '0,801', '0,947'],
      { c: ['2ª', 'H3 logística', '0,835 ± 0,004', '**0,820 ± 0,005**', '[0,815; 0,826]', '0,814', '0,949'], realce: true },
      ['2ª', 'H3c SVM', '0,390 ± 0,006', '0,359 ± 0,012', '[0,354; 0,367]', '0,368', '0,644'],
      ['2ª', 'H3c logística', '0,380 ± 0,005', '0,353 ± 0,007', '[0,347; 0,358]', '0,375', '0,648'],
    ],
  });
  rodape(s, 'Fonte: o autor (2026), Tabela 7 da monografia. O E206 obteve F1-macro de 0,778 nas mesmas 170 classes.');
  notaApoio(s, 'Resultados focais completos', 'Slide de apoio com todas as métricas do protocolo focal, das duas fases.');
}

{
  const s = apoio('F1-macro por *fold* dos modelos da 2ª fase', 'Protocolo focal, 5 *folds* e 170 classes.');
  tabela(s, {
    x: MX, y: 1.95, cols: [2.9, 1.1, 1.1, 1.1, 1.1, 1.1], fs: 14, hl: 0.46,
    cab: ['Modelo', 'Fold 0', 'Fold 1', 'Fold 2', 'Fold 3', 'Fold 4'],
    linhas: [ // tab:folds
      ['C5s SVM', '0,289', '0,299', '0,287', '0,297', '0,303'], ['C5s logística', '0,303', '0,304', '0,304', '0,299', '0,318'],
      ['CP precoce SVM', '0,813', '0,803', '0,815', '0,812', '0,802'], ['CP precoce logística', '0,822', '0,812', '0,823', '0,821', '0,818'],
      ['H3 SVM', '0,817', '0,808', '0,826', '0,814', '0,803'], ['H3 logística', '0,825', '0,813', '0,823', '0,824', '0,817'],
      ['H3c SVM', '0,353', '0,374', '0,369', '0,354', '0,343'], ['H3c logística', '0,352', '0,363', '0,358', '0,348', '0,344'],
    ],
  });
  const x2 = MX + 9.0, w2 = SW - MX - x2;
  destaque(s, x2, 1.95, w2, '0,778', 'F1-macro do E206 nas 170 classes comuns, contra 0,787 do E1', { fsn: 36, hn: 0.75, hr: 1.2, fs: 15 });
  rodape(s, 'Fonte: o autor (2026), Tabela 24 e nota da Tabela 7 da monografia.');
  notaApoio(s, 'F1 por fold', 'Slide de apoio: estabilidade entre folds dos modelos da segunda fase no protocolo focal e o E206 nas 170 classes comuns.');
}

{
  const s = apoio('Os nove modelos do comitê reimplementado', null);
  tabela(s, {
    x: MX, y: 1.2, cols: [0.4, 1.7, 0.75, 2.05, 1.55, 0.6], fs: 11.5, hl: 0.37, alin: ['left', 'left', 'center', 'left', 'left', 'center'],
    cab: ['#', 'Arquitetura', 'Cabeça', 'Saídas', 'Professor', 'NS'],
    linhas: [ // tab:nove
      ['1', 'eca_nfnet_l0', 'SED', '234 espécies', 'Perch', '2'], ['2', 'eca_nfnet_l0', 'SED', '234 espécies', 'AudioProtoPNet', '2'],
      ['3', 'eca_nfnet_l0', 'MLP', '234 espécies', 'Perch', '2'], ['4', 'eca_nfnet_l0', 'SED', 'gêneros', 'Perch', '2'],
      ['5', 'regnety_032', 'SED', '234 espécies', 'Perch', '2'], ['6', 'regnety_032', 'SED', '234 espécies', 'Perch', '3'],
      ['7', 'efficientnetv2_s', 'SED', '234 espécies', 'Perch', '1'], ['8', 'efficientnetv2_s', 'SED', '234 espécies', 'Perch', '2'],
      ['9', 'efficientnet_b3', 'SED', '63 (anfíbios e insetos)', 'Perch', '0'],
    ],
  });
  const x2 = MX + 7.3, w2 = SW - MX - x2;
  tabela(s, {
    x: x2, y: 1.2, cols: [w2 - 1.2, 1.2], fs: 12, hl: 0.37,
    cab: ['Destilação: arquitetura (sementes)', '1 − cos'],
    linhas: [['eca_nfnet_l0 (1, 3 e 4)', '0,080'], ['efficientnetv2_s (1 e 2)', '0,083'], ['efficientnet_b3', '0,091'], ['regnety_032 (1 e 2)', '0,094 a 0,095']],
  });
  tabela(s, {
    x: x2, y: 3.4, cols: [1.65, 0.7, 0.75, 0.75, w2 - 3.85], fs: 12, hl: 0.37,
    cab: ['Comitê', 'Pós', 'Todas', 'Fusão', 'Insetos'],
    linhas: [['9 modelos', '0,919', '0,805', '0,926', '0,687'], ['8 (sem especialista)', '0,944', '0,825', '0,948', '0,696'], { c: ['7 de espécie', '0,946', '0,828', '0,949', '0,704'], realce: true }, ['3 melhores', '0,950', '0,840', '0,953', '0,722']],
  });
  T(s, 'O especialista aplica o *softmax* sobre só 63 classes e domina a média nas colunas de anfíbios e insetos, mesmo quase aleatório. O comitê de 7 é o número de referência do E2; o dos 3 melhores foi escolhido na validação e é otimista.',
    { x: MX, y: 5.0, w: 6.8, h: 1.4, fs: 13, cor: COR.texto, lsm: 1.05 });
  rodape(s, 'Fonte: o autor (2026), com base em Babych (2026). Tabelas 5, 9 e 12 da monografia; recorte Perch, exceto "Todas" e "Insetos".');
  notaApoio(s, 'Os nove modelos', 'Slide de apoio com a composição do comitê, a convergência da destilação e as variantes do comitê.');
}

{
  const s = apoio('Resultado de cada modelo do E2', 'Última etapa de treino de cada modelo, na validação Site-22.');
  tabela(s, {
    x: MX, y: 1.85, cols: [3.4, 1.1, 1.5, 1.5, 1.6, 1.5, 1.533], fs: 12.5, hl: 0.39, hc: 0.6,
    cab: ['Modelo', 'Etapa', 'Bruto (Perch)', 'Pós (Perch)', 'Fusão (Perch)', 'Bruto (todas)', 'Pós (todas)'],
    linhas: [ // tab:por-modelo
      ['efficientnetv2_s s1', 'NS1', '0,935', '0,952', '0,954', '0,804', '0,842'], ['regnety_032 s1', 'NS2', '0,942', '0,950', '0,953', '0,791', '0,836'],
      ['efficientnetv2_s s2', 'NS2', '0,931', '0,948', '0,950', '0,800', '0,832'], ['nfnet AudioProtoPNet s2', 'NS2', '0,933', '0,937', '0,942', '0,789', '0,815'],
      ['regnety_032 s2', 'NS3', '0,934', '0,931', '0,938', '0,790', '0,803'], ['nfnet s1', 'NS2', '0,916', '0,931', '0,937', '0,779', '0,803'],
      ['nfnet gênero s4', 'NS2', '0,924', '0,928', '0,934', '0,781', '0,799'], ['nfnet MLP s3', 'NS2', '0,909', '0,914', '0,925', '0,760', '0,807'],
      ['efficientnet_b3 especialista', 'sup.', '0,586', '0,588', '0,878', '0,568', '0,610'],
      { sep: true },
      ['Perch nativo', '–', '0,896', '0,911', '–', '–', '–'],
    ],
  });
  rodape(s, 'Fonte: o autor (2026), Tabela 11 da monografia. Época de maior AUC na própria validação, por isso otimista; Perch nativo no avaliador da reimplementação.');
  notaApoio(s, 'Modelos do E2', 'Slide de apoio com o resultado de cada um dos nove modelos do E2.');
}

{
  const s = apoio('Pós-processamento e fusão', 'Operações sem novo treino, com os parâmetros originais da solução vencedora.');
  tabela(s, {
    x: MX, y: 1.9, cols: [3.1, 5.4, 3.633], fs: 13, hl: 0.55, alin: ['left', 'left', 'left'],
    cab: ['Operação', 'Fórmula', 'Parâmetros'],
    linhas: [
      ['*Prior* de local', "p' = σ(logit p + λ a), com a = 1 se a espécie já foi vista no local", 'λ = 0,5; só trechos de treino'],
      ['Reforço pelo máximo do arquivo', "p' = (1 − α) p + α máx p no arquivo", 'α = 0,2'],
      ['Suavização temporal', 'convolução das janelas anterior, atual e seguinte', '[1/3; 1/3; 1/3] em anfíbios e insetos; [0,2; 0,6; 0,2] nas demais'],
      ['Suavização taxonômica', "p' = (1 − α) p + α média do gênero ou da classe", 'gênero α = 0,15; classe α = 0,05'],
      ['TTA', 'deslocamento da janela de atenção', '±2 quadros, só modelos SED'],
      ['Fusão por postos', 'média ponderada das posições normalizadas em cada classe', '0,8 do modelo e 0,2 do Perch nativo'],
    ],
  });
  T(s, 'Como a AUC depende só da ordenação, a fusão por postos combina modelos com escalas diferentes. O *prior* de local não altera a validação, porque seus locais não aparecem no treino.',
    { x: MX, y: 6.0, w: CW, h: 0.75, fs: 13, cor: COR.sec, lsm: 1.05 });
  rodape(s, 'Fonte: o autor (2026), com base em Babych (2026).');
  notaApoio(s, 'Pós-processamento e fusão', 'Slide de apoio com as fórmulas do pós-processamento e da fusão por postos.');
}

{
  const s = apoio('Custo de cada etapa', null);
  tabela(s, {
    x: MX, y: 1.3, cols: [6.5, 5.633], fs: 15, hl: 0.5, alin: ['left', 'left'],
    cab: ['Etapa', 'Tempo'],
    linhas: [ // tab:custo
      ['Destilação, por modelo', '3 h 35 min a 4 h 50 min'],
      ['Ajuste supervisionado, por modelo', '36 a 47 min'],
      ['*Noisy Student*, por modelo e iteração', '38 a 48 min'],
      ['Pseudorrótulos do comitê, por iteração', 'cerca de 2 h'],
      { c: ['Execução completa do E2 (9 modelos)', '**cerca de 61 h**'], realce: true },
      { sep: true },
      ['E1, treino por *fold* (1ª fase)', 'cerca de 1 h 50 min'],
      ['Textura do C5s (cerca de 100 mil janelas)', 'cerca de 15 min'],
      ['Treino do H8, com ou sem PL', '30 s (SVM) a 50 s (logística)'],
    ],
  });
  rodape(s, 'Fonte: o autor (2026). GPU RTX 4000 Ada de 20 GB.');
  notaApoio(s, 'Custo de cada etapa', 'Slide de apoio com o tempo de cada etapa do E2 e dos modelos adaptados.');
}

{
  const s = apoio('AUC por espécie no H8 final', 'Cinco menores AUC e as espécies sem gravação focal, na validação Site-22.');
  tabela(s, {
    x: MX, y: 1.95, cols: [3.3, 1.7, 2.3, 2.1, 1.2, 1.533], fs: 14, hl: 0.46, hc: 0.55,
    cab: ['Espécie', 'Grupo', 'Trechos (arquivos)', 'Gravações focais', 'H8', 'Perch nativo'],
    linhas: [ // tab:especies
      { grupo: 'Cinco menores AUC' },
      ['*Sapajus cay*', 'mamífero', '13 (5)', '1', '0,317', '–'],
      ['*Boana raniceps*', 'anfíbio', '1 (1)', '18', '0,341', '0,172'],
      ['*Caiman yacare*', 'réptil', '13 (8)', '1', '0,739', '–'],
      ['*Tigrisoma lineatum*', 'ave', '1 (1)', '86', '0,847', '1,000'],
      ['*Scinax acuminatus*', 'anfíbio', '5 (1)', '2', '0,869', '0,663'],
      { grupo: 'Sem gravação focal' },
      { c: ['*Pithecopus azureus*', 'anfíbio', '44 (8)', '0', '0,930', '0,670'], realce: true },
      ['*Adenomera guarani*', 'anfíbio', '26 (3)', '0', '0,911', '–'],
    ],
  });
  rodape(s, 'Fonte: o autor (2026). H8 com pós e fusão, Perch nativo com pós; "–": classe fora do Perch.');
  notaApoio(s, 'AUC por espécie', 'Slide de apoio com a tabela das espécies de menor AUC e das espécies sem gravação focal.');
}

// ================================================================== saída
(async () => {
  const arq = path.join(DIR, 'defesa_tcc.pptx');
  await pres.writeFile({ fileName: arq });
  // Regrava o zip sem entradas de pasta: elas atrapalham o envio para serviços na nuvem (Canva)
  const JSZip = require('jszip');
  const orig = await JSZip.loadAsync(fs.readFileSync(arq));
  const novoZip = new JSZip();
  for (const nome of Object.keys(orig.files)) {
    const f = orig.files[nome];
    if (!f.dir) novoZip.file(nome, await f.async('nodebuffer'), { createFolders: false });
  }
  fs.writeFileSync(arq, await novoZip.generateAsync({ type: 'nodebuffer', compression: 'DEFLATE' }));
  const md = ['# Roteiro de fala da defesa', '', 'Texto de apoio para cada slide (o mesmo das notas do .pptx). Tempo alvo: 30 minutos, cerca de 55 s por slide principal.', ''];
  ROTEIRO.forEach((r) => { md.push('## Slide ' + r.n + ': ' + r.titulo, '', r.texto, ''); });
  fs.writeFileSync(path.join(DIR, 'roteiro_fala.md'), md.join('\n'), 'utf8');
  console.log('ok', arq, 'principais:', numero, 'apoio:', ap);
})();
