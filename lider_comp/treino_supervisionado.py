"""Fase 2 — ajuste fino supervisionado e Noisy Student (um script, etapas por flags).

[writeup] lr 2e-4, 8–15 épocas, CE com alvo normalizado, one-cycle cosseno,
MixUp p 0,5, AdamW, batch 64. Dados: focais + LSS + USS pseudo-rotulados.

Injetores (cada focal recebe no máximo UM; LSS e PL nunca no mesmo focal):
  LSS: wave misturada a uma janela LSS; alvo = máx(focal, LSS normalizado p/ soma 0,5)
       + 2 janelas LSS limpas concatenadas a cada batch
  PL : wave misturada a uma janela USS; alvo = máx(focal, PL^potência com soma ≤ 0,75)
       USS amostrados pela soma dos máximos por classe do arquivo; no Site 22 o PL
       só mantém espécies que aparecem no LSS do Site 22.

Etapas:
  supervisionado : --init-destilado D.pt --razao-lss 0.25
  Noisy Student i: --init-destilado D.pt --pl saidas/pl/iterI --razao-lss 0.1875 --drop-path 0.15
  cabeça MLP     : --cabeca mlp  (destilação continua ativa: CE + cosseno com o Perch)
  gênero         : --espaco genero
  Amphibia/Insecta (estendido): --espaco estendido --classes-filtro Amphibia Insecta \
                   --extra-csv extras.csv --epocas 40

Validação: --divisao site22 | greedy | nenhuma. O score do writeup é a média das
duas divisões: treine uma vez com cada e tire a média; o modelo final usa 'nenhuma'.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from . import audio, dados, divisoes
from . import config as C
from .metricas import auc_macro
from .modelo import Modelo, carregar_destilado, perda_cosseno, salvar
from .utils import Cronometro, Otimizador, fixar_semente


# ---------------------------------------------------------------------------
# Espaços de rótulos
# ---------------------------------------------------------------------------
class EspacoRotulos:
    """Converte alvos das 234 classes para o espaço de saída do modelo.

    `mapa[k]` = índice de saída que representa a coluna k da submissão (-1 = não cobre).
    """

    def __init__(self, nome, classes_filtro=None, extras=()):
        self.nome = nome
        K = len(dados.classes())
        tx = dados.taxonomia()
        if nome == 'especie':
            self.n, self.mapa = K, np.arange(K)
            self.rotulos = list(tx.index)
        elif nome == 'genero':
            generos = sorted(tx['genero'].unique())
            gi = {g: i for i, g in enumerate(generos)}
            self.n, self.mapa, self.rotulos = len(generos), np.array([gi[g] for g in tx['genero']]), generos
        elif nome == 'estendido':
            comp = [c for c, cl in zip(tx.index, tx['class_name']) if cl in set(classes_filtro)]
            self.rotulos = comp + sorted(set(extras) - set(comp))
            pos = {r: i for i, r in enumerate(self.rotulos)}
            self.n = len(self.rotulos)
            self.mapa = np.array([pos.get(c, -1) for c in tx.index])
        else:
            raise ValueError(nome)
        self.pos = {r: i for i, r in enumerate(self.rotulos)}

    def __call__(self, alvo):
        """Alvo [234] -> alvo [n] (máximo das classes que caem no mesmo índice)."""
        out = np.zeros(self.n, np.float32)
        ok = self.mapa >= 0
        np.maximum.at(out, self.mapa[ok], alvo[ok])
        return out


def normalizar_soma(t, soma):
    s = t.sum()
    return t * (soma / s) if s > 0 else t


def limitar_soma(t, teto):
    s = t.sum()
    return t * (teto / s) if s > teto else t


def transformar_pl(p, H, mascara=None):
    q = p ** H['potencia_pl']
    if mascara is not None:
        q = q * mascara
    if H['top_k_pl']:
        corte = np.sort(q)[-H['top_k_pl']]
        q = np.where(q >= corte, q, 0)
    return limitar_soma(q, H['teto_pl'])


# ---------------------------------------------------------------------------
# Fontes injetadas
# ---------------------------------------------------------------------------
class FonteLSS:
    def __init__(self, df):
        self.df = df.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def carregar(self, k):
        r = self.df.iloc[k]
        x = audio.normalizar_absmax(audio.ler(r['caminho'], int(r['inicio'] * C.SR), C.AMOSTRAS))
        return x, r['alvo'].astype(np.float32)

    def sortear(self, rng):
        return self.carregar(int(rng.integers(len(self.df))))


class FontePL:
    """USS pseudo-rotulados; amostragem pelo peso do arquivo (soma dos máximos por classe)."""

    def __init__(self, pasta, mascara_s22):
        z = np.load(Path(pasta) / 'pseudo_rotulos.npz', allow_pickle=True)
        self.caminho = z['caminho'].astype(str)
        self.inicio, self.probs = z['inicio'], z['probs']
        self.s22 = np.array([dados.site(Path(c).name) == C.SITE_22 for c in self.caminho])
        self.mascara_s22 = mascara_s22
        w = z['peso_janela'].astype(np.float64)
        self.p = w / w.sum()
        print(f'PL {pasta}: {len(self.caminho)} janelas, {self.s22.mean():.0%} do Site 22, '
              f'{int(mascara_s22.sum())} espécies permitidas no Site 22')

    def sortear(self, rng, H):
        k = rng.choice(len(self.p), p=self.p)
        x = audio.normalizar_absmax(audio.ler(self.caminho[k], int(self.inicio[k]), C.AMOSTRAS))
        m = self.mascara_s22 if self.s22[k] else None
        return x, transformar_pl(self.probs[k].astype(np.float32), H, m)


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------
class DatasetFocal(Dataset):
    """Devolve (wave, alvo no espaço de saída, embedding do professor, tem_emb)."""

    def __init__(self, caminhos, alvos, H, espaco, lss=None, pl=None, emb=None):
        self.c, self.a = caminhos, alvos          # alvos já no espaço de saída
        self.H, self.esp, self.lss, self.pl = H, espaco, lss, pl
        self.emb = emb                            # dict caminho -> {chunk: vetor} (cabeça MLP)
        self.dim = len(next(iter(next(iter(emb.values())).values()))) if emb else 1

    def __len__(self):
        return len(self.c)

    def __getitem__(self, i):
        H, rng = self.H, np.random.default_rng()
        k = None
        if self.emb is not None and self.c[i] in self.emb:
            k = int(rng.choice(list(self.emb[self.c[i]])))
        x, k = audio.recorte_focal(self.c[i], rng, k)
        alvo = self.a[i].copy()
        u = rng.random()
        inj = None
        if self.pl is not None and u < H['razao_pl']:
            inj = self.pl.sortear(rng, H)
        elif self.lss is not None and u < (H['razao_pl'] if self.pl is not None else 0) + H['razao_lss']:
            xl, al = self.lss.sortear(rng)
            inj = (xl, normalizar_soma(al, H['soma_lss']))
        if inj is not None:
            lam = H['lambda_mistura']
            x = audio.normalizar_absmax((1 - lam) * x + lam * inj[0])
            alvo = np.maximum(alvo, self.esp(inj[1]))
        e = self.emb.get(self.c[i], {}).get(k) if self.emb is not None else None
        tem = e is not None
        e = np.zeros(self.dim, np.float32) if e is None else e.astype(np.float32)
        return (torch.from_numpy(x.astype(np.float32)), torch.from_numpy(alvo),
                torch.from_numpy(e), torch.tensor(tem))


class DatasetLSS(Dataset):
    def __init__(self, fonte, espaco, dim=1):
        self.f, self.esp, self.dim = fonte, espaco, dim

    def __len__(self):
        return len(self.f)

    def __getitem__(self, k):
        x, a = self.f.carregar(k)
        return (torch.from_numpy(x), torch.from_numpy(self.esp(a)),
                torch.zeros(self.dim), torch.tensor(False))


def _infinito(dl):
    while True:
        yield from dl


# ---------------------------------------------------------------------------
# MixUp, perda, avaliação
# ---------------------------------------------------------------------------
def mixup_focal(x, y, e, tem, p, rng):
    """[writeup] MixUp p 0,5 entre focais; [escolha] rótulo = máximo, λ ~ Beta(2, 2)."""
    if rng.random() >= p:
        return x, y, e, tem
    perm = torch.randperm(len(x))
    lam = float(rng.beta(2.0, 2.0))
    xm = lam * x + (1 - lam) * x[perm]
    xm = xm / xm.abs().amax(1, keepdim=True).clamp_min(1e-8)
    en = F.normalize(e, dim=-1)
    return xm, torch.maximum(y, y[perm]), lam * en + (1 - lam) * en[perm], tem & tem[perm]


def perda_ce(logits, alvo):
    """CE com alvo normalizado (soma 1) [writeup]."""
    s = alvo.sum(1, keepdim=True)
    ok = s.squeeze(1) > 0
    t = alvo[ok] / s[ok]
    return -(t * F.log_softmax(logits[ok].float(), dim=1)).sum(1).mean()


@torch.no_grad()
def avaliar(m, dl, device, espaco):
    """ROC-AUC macro nas janelas LSS de validação, nas colunas da submissão cobertas."""
    m.eval()
    ps, ys = [], []
    for x, y234 in dl:
        with torch.autocast(device, enabled=device == 'cuda'):
            p = torch.softmax(m(x.to(device)).float(), dim=1).cpu().numpy()
        ok = espaco.mapa >= 0
        ps.append(p[:, espaco.mapa[ok]])
        ys.append(y234.numpy()[:, ok])
    return auc_macro(np.concatenate(ys), np.concatenate(ps))


class DatasetLSSVal(Dataset):
    def __init__(self, fonte):
        self.f = fonte

    def __len__(self):
        return len(self.f)

    def __getitem__(self, k):
        x, a = self.f.carregar(k)
        return torch.from_numpy(x), torch.from_numpy(a)


# ---------------------------------------------------------------------------
def carregar_emb_focal(professor):
    z = np.load(C.CACHE / professor / 'focal.npz', allow_pickle=True)
    out = {}
    for c, s, e in zip(z['caminho'].astype(str), z['inicio'], z['emb']):
        out.setdefault(c, {})[int(s) // C.AMOSTRAS] = e
    return out


def main():
    H = dict(C.SUPERVISIONADO)
    ap = argparse.ArgumentParser()
    ap.add_argument('--backbone', default='nfnet')
    ap.add_argument('--perfil', choices=list(C.PERFIS_MEL), help='padrão: o do backbone')
    ap.add_argument('--cabeca', choices=['sed', 'mlp'], default='sed')
    ap.add_argument('--espaco', choices=['especie', 'genero', 'estendido'], default='especie')
    ap.add_argument('--init-destilado', type=Path, help='checkpoint da Fase 1')
    ap.add_argument('--sem-pretrained', action='store_true')
    ap.add_argument('--epocas', type=int, default=H['epocas'])
    ap.add_argument('--lr', type=float, default=H['lr'])
    ap.add_argument('--batch', type=int, default=H['batch'])
    ap.add_argument('--acumular', type=int, default=1, help='acumulação de gradiente (batch efetivo = batch x N)')
    ap.add_argument('--seed', type=int, default=C.SEED)
    ap.add_argument('--drop-path', type=float, default=0.0)
    ap.add_argument('--razao-lss', type=float, default=H['razao_lss'])
    ap.add_argument('--lss-limpos', type=int, default=H['lss_limpos_por_batch'])
    ap.add_argument('--pl', type=Path, help='pasta com pseudo_rotulos.npz (Noisy Student)')
    ap.add_argument('--razao-pl', type=float, default=H['razao_pl'])
    ap.add_argument('--teto-pl', type=float, default=H['teto_pl'])
    ap.add_argument('--potencia-pl', type=float, default=H['potencia_pl'])
    ap.add_argument('--divisao', choices=['site22', 'greedy', 'nenhuma'], default='site22')
    ap.add_argument('--classes-filtro', nargs='*', default=['Amphibia', 'Insecta'])
    ap.add_argument('--extra-csv', type=Path, help='estendido: colunas caminho,primary_label')
    ap.add_argument('--professor', default='perch', help='cache usado pela cabeça MLP')
    ap.add_argument('--peso-destilacao', type=float, default=1.0, help='[escolha] cabeça MLP')
    ap.add_argument('--workers', type=int, default=C.N_WORKERS)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--max-amostras', type=int, default=None, help='teste de fumaça')
    ap.add_argument('--saida', type=Path, required=True)
    a = ap.parse_args()
    H.update(razao_lss=a.razao_lss, razao_pl=a.razao_pl, teto_pl=a.teto_pl, potencia_pl=a.potencia_pl)
    fixar_semente(a.seed)
    rng = np.random.default_rng(a.seed)

    # --- espaço de rótulos e focais -------------------------------------------
    foc = dados.focais()
    extras = pd.read_csv(a.extra_csv, dtype={'primary_label': str}) if a.extra_csv else None
    if a.espaco == 'estendido':
        esp = EspacoRotulos('estendido', a.classes_filtro,
                            extras['primary_label'] if extras is not None else ())
        idx = dados.indice_classes()
        foc = foc[[esp.mapa[idx[c]] >= 0 for c in foc['primary_label']]]
    else:
        esp = EspacoRotulos(a.espaco)
    caminhos = list(foc['caminho'])
    alvos = [esp(t) for t in foc['alvo']]
    if extras is not None:
        for c, p in zip(extras['caminho'], extras['primary_label']):
            if p in esp.pos:
                t = np.zeros(esp.n, np.float32); t[esp.pos[p]] = 1
                caminhos.append(str(c)); alvos.append(t)
    if a.max_amostras:
        sel = rng.permutation(len(caminhos))[:a.max_amostras]
        caminhos, alvos = [caminhos[i] for i in sel], [alvos[i] for i in sel]
    print(f'espaço {a.espaco}: {esp.n} saídas, {int((esp.mapa >= 0).sum())} colunas da submissão; '
          f'{len(caminhos)} focais')

    # --- LSS -----------------------------------------------------------------------
    df_lss = dados.lss()
    valid = divisoes.carregar(a.divisao) if a.divisao != 'nenhuma' else np.zeros(len(df_lss), bool)
    lss_tr, lss_val = FonteLSS(df_lss[~valid]), FonteLSS(df_lss[valid])
    print(f'LSS: {len(lss_tr)} treino, {len(lss_val)} validação ({a.divisao})')
    tr_df = df_lss[~valid]
    s22 = tr_df[tr_df['site'] == C.SITE_22]
    mascara_s22 = (np.stack(s22['alvo'].values).max(0) > 0).astype(np.float32) if len(s22) \
        else np.ones(len(dados.classes()), np.float32)

    emb = carregar_emb_focal(a.professor) if a.cabeca == 'mlp' else None
    dim = emb and len(next(iter(next(iter(emb.values())).values())))
    pl = FontePL(a.pl, mascara_s22) if a.pl else None
    ds = DatasetFocal(caminhos, alvos, H, esp, lss_tr if a.razao_lss > 0 else None, pl, emb)
    dl = DataLoader(ds, a.batch, shuffle=True, num_workers=a.workers, drop_last=True,
                    pin_memory=True, persistent_workers=a.workers > 0)
    it_limpos = None
    if a.lss_limpos and len(lss_tr):
        it_limpos = _infinito(DataLoader(DatasetLSS(lss_tr, esp, ds.dim), a.lss_limpos, shuffle=True,
                                         num_workers=min(2, a.workers), drop_last=True))
    dl_val = DataLoader(DatasetLSSVal(lss_val), 64, num_workers=a.workers) if len(lss_val) else None

    # --- modelo ---------------------------------------------------------------------
    m = Modelo(a.backbone, esp.n, a.cabeca, a.perfil, not a.sem_pretrained, a.drop_path,
               dim_professor=dim if a.cabeca == 'mlp' else None)
    if a.init_destilado:
        carregar_destilado(m, a.init_destilado)
    m.to(a.device)
    amp = a.device == 'cuda'
    otim = Otimizador(m, a.lr, H['weight_decay'], len(dl), a.epocas, a.acumular, amp)
    crono = Cronometro(a.device)
    print(f'batch {a.batch} x {a.acumular} = {a.batch * a.acumular} (+{a.lss_limpos} LSS limpos por lote)')

    melhor = -1.0
    for ep in range(a.epocas):
        m.train()
        crono.iniciar()
        tot = 0.0
        for x, y, e, tem in tqdm(dl, desc=f'ep {ep + 1}/{a.epocas}', mininterval=30):
            x, y, e, tem = mixup_focal(x, y, e, tem, H['p_mixup'], rng)
            if it_limpos is not None:
                xl, yl, el, tl = next(it_limpos)
                x, y, e, tem = torch.cat([x, xl]), torch.cat([y, yl]), torch.cat([e, el]), torch.cat([tem, tl])
            x, y, e, tem = (t.to(a.device, non_blocking=True) for t in (x, y, e, tem))
            with torch.autocast(a.device, enabled=amp):
                logits, emb_est = m(x, com_emb=True)
                loss = perda_ce(logits, y)
                if emb_est is not None and tem.any():
                    loss = loss + a.peso_destilacao * perda_cosseno(emb_est[tem], e[tem])
            otim.passo(loss)
            tot += loss.item()
        otim.fim_epoca()
        auc = avaliar(m, dl_val, a.device, esp) if dl_val else float('nan')
        print(f'ep {ep + 1}: perda {tot / len(dl):.4f}  AUC LSS-val {auc:.4f}  [{crono.resumo()}]',
              flush=True)
        if dl_val is None or auc > melhor:
            melhor = auc
            salvar(m, a.saida, n_saida=esp.n, espaco=a.espaco, mapa=esp.mapa,
                   rotulos=esp.rotulos, classes=dados.classes(), divisao=a.divisao,
                   epoca=ep + 1, auc_val=auc, seed=a.seed, pl=str(a.pl) if a.pl else None)
    print(f'checkpoint: {a.saida} (AUC de validação {melhor:.4f}, divisão {a.divisao})')


if __name__ == '__main__':
    main()
