"""
Novas pontuações para o AUC-ROC nos soundscapes, sem treino novo.

O softmax faz as espécies de um trecho disputarem a mesma probabilidade. Aqui são
comparadas três pontuações, todas sem usar rótulos:
  atual       média das probabilidades dos checkpoints;
  CLR         log da probabilidade recentrado por trecho (aproxima o logit);
  CLR+arquivo CLR somado ao máximo da espécie nos trechos do mesmo arquivo.

Os arquivos são divididos de forma fixa em desenvolvimento e teste, por local.
A escolha de configuração usa só o desenvolvimento.

Dois modos:
  sem --logits: lê os probs_fold_*.npy do E206 e do E1 (grava em --dir-saida);
  com --logits: lê a saída de inferir_logits_soundscapes.py e compara as janelas.
                Use --multirrotulo em modelos treinados com BCE (não recentra).

Roda via:  python src/soundscapes/pos_processar_soundscapes.py   (raiz do repo)
"""

from pathlib import Path
import argparse
import math
import re
import sys

import numpy as np
import pandas as pd

# Garante que src/ esteja no sys.path (imports root-relative).
CAMINHO_SRC = Path(__file__).resolve().parents[1]
if str(CAMINHO_SRC) not in sys.path:
    sys.path.insert(0, str(CAMINHO_SRC))

from dataset_path import DS_METADATA_PATH
from classificador import protocolo_cv
from comparacao import comparar
from comparacao import comparar_soundscapes_206 as base
from comparacao import graficos_monografia as graficos
from soundscapes import avaliar_soundscapes as sound
from soundscapes import gerar_soundscapes

# ============================ PARÂMETROS ============================

DIR_SAIDA = base.DIR_COMPLETOS / 'pos_processamento'

# Soma ao log para evitar log(0). Resultado estável de 1e-12 a 1e-9.
EPS = 1e-12

# Peso fixo do máximo por arquivo (sem grade, para não ajustar nos dados de avaliação).
PESO_ARQUIVO = 1.0

SEED = 42

# Configuração atual da inferência, referência para trocar as janelas.
CONFIG_ATUAL = ('5', 'nenhuma')

# Ganho mínimo de AUC em desenvolvimento para trocar a configuração atual.
GANHO_MINIMO = 0.01

NOMES_PONTUACAO = ('atual', 'CLR', 'CLR+arquivo')
PADRAO_LOGITS = re.compile(r'logits_fold_(\d+)_n(\d+)_f(.+)\.npy$')


# ============================ PONTUAÇÕES ============================

def clr_comite(probs: np.ndarray, eps: float = EPS) -> np.ndarray:
    """CLR de (checkpoints, trechos, classes): log recentrado por trecho, médio nos checkpoints."""
    log_probs = np.log(probs.astype(np.float64) + eps)
    return (log_probs - log_probs.mean(axis=2, keepdims=True)).mean(axis=0)


def somar_maximo_arquivo(scores: np.ndarray, arquivos: np.ndarray, peso: float = PESO_ARQUIVO) -> np.ndarray:
    """Soma a cada trecho o máximo de cada espécie nos trechos do mesmo arquivo."""
    maximos = np.empty_like(scores)
    for arquivo in np.unique(arquivos):
        linhas = arquivos == arquivo
        maximos[linhas] = scores[linhas].max(axis=0)
    return scores + peso * maximos


def pontuacoes(probs: np.ndarray, arquivos: np.ndarray) -> dict:
    """As três pontuações, com todas as classes do modelo nas colunas."""
    clr = clr_comite(probs)
    return {'atual': probs.mean(axis=0).astype(np.float64), 'CLR': clr,
            'CLR+arquivo': somar_maximo_arquivo(clr, arquivos)}


def pontuacao_logits(logits: np.ndarray, multirrotulo: bool) -> np.ndarray:
    """Pontuação de (checkpoints, trechos, janelas, classes): média das janelas e dos checkpoints."""
    por_checkpoint = logits.astype(np.float64).mean(axis=2)
    if not multirrotulo:
        por_checkpoint = por_checkpoint - por_checkpoint.mean(axis=2, keepdims=True)
    return por_checkpoint.mean(axis=0)


# ============================ DIVISÃO ============================

def dividir_arquivos(trechos: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """Dentro de cada local, sorteia metade dos arquivos (arredondada para cima) para desenvolvimento."""
    arquivos = trechos[['filename', 'site']].drop_duplicates().sort_values(['site', 'filename'])
    rng = np.random.default_rng(seed)

    linhas = []
    for site, grupo in arquivos.groupby('site', sort=True):
        nomes = grupo['filename'].tolist()
        n_desenvolvimento = math.ceil(len(nomes) / 2)
        for posicao, indice in enumerate(rng.permutation(len(nomes))):
            conjunto = 'desenvolvimento' if posicao < n_desenvolvimento else 'teste'
            linhas.append({'filename': nomes[indice], 'site': site, 'conjunto': conjunto})
    return pd.DataFrame(linhas).sort_values('filename').reset_index(drop=True)


def mascara_conjunto(trechos: pd.DataFrame, divisao: pd.DataFrame, conjunto: str) -> np.ndarray:
    """Trechos dos arquivos de um conjunto."""
    nomes = set(divisao.loc[divisao['conjunto'] == conjunto, 'filename'])
    return trechos['filename'].isin(nomes).to_numpy()


# ============================ MÉTRICAS ============================

def colunas(scores: np.ndarray, classes: list, especies: list) -> np.ndarray:
    """Colunas das espécies pedidas, na ordem pedida."""
    return scores[:, [classes.index(e) for e in especies]]


def macro_com_desconhecidas(Y_conhecidas: np.ndarray, scores: np.ndarray, Y_desconhecidas: np.ndarray):
    """AUC macro nas espécies com positivos nos trechos; as desconhecidas valem o acaso."""
    def metrica(idx):
        auc = sound.auc_por_classe(Y_conhecidas[idx], scores[idx])
        y_d = Y_desconhecidas[idx]
        avaliaveis = (y_d.sum(axis=0) > 0) & (y_d.sum(axis=0) < len(y_d))
        return float((np.nansum(auc) + sound.AUC_ACASO * avaliaveis.sum())
                     / (np.isfinite(auc).sum() + avaliaveis.sum()))
    return metrica


def tabela_recortes(modelos: dict, trechos: pd.DataFrame, especies: list, recortes: dict,
                    linhas: np.ndarray) -> pd.DataFrame:
    """Tabela de AUC macro: uma linha por recorte, uma coluna por modelo e pontuação."""
    registros = []
    arquivos_todos = np.arange(linhas.sum())
    for nome, (lista, mascara_extra) in recortes.items():
        selecao = linhas if mascara_extra is None else linhas & mascara_extra
        registro = {'Recorte': nome}
        for modelo, (classes, scores) in modelos.items():
            for pontuacao in NOMES_PONTUACAO:
                coluna = f'{modelo} {pontuacao}'
                if not set(lista) <= set(classes):
                    registro[coluna] = '—'
                    continue
                Y = sound.matriz_rotulos(trechos[selecao], lista)
                registro[coluna] = f"{sound.auc_macro(Y, colunas(scores[pontuacao], classes, lista)[selecao]):.3f}"
        registros.append(registro)

    for modelo, (classes, scores) in modelos.items():
        conhecidas = [e for e in especies if e in classes]
        desconhecidas = [e for e in especies if e not in classes]
        Y_d = sound.matriz_rotulos(trechos[linhas], desconhecidas)
        Y_c = sound.matriz_rotulos(trechos[linhas], conhecidas)
        for pontuacao in NOMES_PONTUACAO:
            metrica = macro_com_desconhecidas(Y_c, colunas(scores[pontuacao], classes, conhecidas)[linhas], Y_d)
            registros_75 = next((r for r in registros if r['Recorte'].startswith('Todas')), None)
            if registros_75 is None:
                registros_75 = {'Recorte': f'Todas as espécies, desconhecidas = 0,5'}
                registros.append(registros_75)
            registros_75[f'{modelo} {pontuacao}'] = f"{metrica(arquivos_todos):.3f}"
    return pd.DataFrame(registros)


def comparacoes_pareadas(modelos: dict, trechos: pd.DataFrame, especies: list, comuns: list,
                         linhas: np.ndarray) -> pd.DataFrame:
    """ΔAUC pareado, sorteando arquivos, com Holm entre as comparações do conjunto."""
    parte = trechos[linhas]
    arquivos = parte['filename'].to_numpy()
    classes_e206, scores_e206 = modelos['E206']
    classes_e1, scores_e1 = modelos['E1']
    conhecidas = [e for e in especies if e in classes_e206]
    desconhecidas = [e for e in especies if e not in classes_e206]

    Y_conhecidas = sound.matriz_rotulos(parte, conhecidas)
    Y_comuns = sound.matriz_rotulos(parte, comuns)
    Y_desconhecidas = sound.matriz_rotulos(parte, desconhecidas)

    def e206(pontuacao, lista):
        return colunas(scores_e206[pontuacao], classes_e206, lista)[linhas]

    def e1(pontuacao):
        return colunas(scores_e1[pontuacao], classes_e1, comuns)[linhas]

    pares = {
        f'E206, {len(conhecidas)} espécies: CLR − atual': (
            base.macro(Y_conhecidas, e206('CLR', conhecidas)), base.macro(Y_conhecidas, e206('atual', conhecidas))),
        f'E206, {len(conhecidas)} espécies: CLR+arquivo − CLR': (
            base.macro(Y_conhecidas, e206('CLR+arquivo', conhecidas)), base.macro(Y_conhecidas, e206('CLR', conhecidas))),
        f'E206 − E1, {len(comuns)} espécies, atual': (
            base.macro(Y_comuns, e206('atual', comuns)), base.macro(Y_comuns, e1('atual'))),
        f'E206 − E1, {len(comuns)} espécies, CLR': (
            base.macro(Y_comuns, e206('CLR', comuns)), base.macro(Y_comuns, e1('CLR'))),
        f'E206 − E1, {len(comuns)} espécies, CLR+arquivo': (
            base.macro(Y_comuns, e206('CLR+arquivo', comuns)), base.macro(Y_comuns, e1('CLR+arquivo'))),
        'E206, todas as espécies: CLR+arquivo − atual': (
            macro_com_desconhecidas(Y_conhecidas, e206('CLR+arquivo', conhecidas), Y_desconhecidas),
            macro_com_desconhecidas(Y_conhecidas, e206('atual', conhecidas), Y_desconhecidas)),
    }

    resultados = [(nome, base.bootstrap(a, b, arquivos)) for nome, (a, b) in pares.items()]
    p_holm = comparar.holm(np.array([r['p'] for _, r in resultados]))
    return pd.DataFrame([{
        'Comparação': nome, 'A': f"{r['E206']:.3f}", 'B': f"{r['E1']:.3f}", 'Δ (A − B)': f"{r['delta']:+.3f}",
        'IC95% do Δ': f"[{r['inf']:+.3f}, {r['sup']:+.3f}]", 'p (Holm)': f"{p:.3g}",
    } for (nome, r), p in zip(resultados, p_holm)])


# ============================ MODO PROBABILIDADES ============================

def rodar_probabilidades(args, trechos: pd.DataFrame, divisao: pd.DataFrame):
    classes_e206, classes_e1 = base.ler_classes(args.metricas_e206), base.ler_classes(args.metricas_e1)
    probs_e206 = base.ler_probs(args.dir_e206, len(trechos), len(classes_e206))
    probs_e1 = base.ler_probs(args.dir_e1, len(trechos), len(classes_e1))
    base.conferir_csv(args.dir_e206, 'E206', probs_e206, classes_e206, trechos)
    base.conferir_csv(args.dir_e1, 'E1', probs_e1, classes_e1, trechos)

    arquivos = trechos['filename'].to_numpy()
    modelos = {'E206': (classes_e206, pontuacoes(probs_e206, arquivos)),
               'E1': (classes_e1, pontuacoes(probs_e1, arquivos))}

    especies = sorted({e for r in trechos['rotulo'] for e in r.split(';')})
    conhecidas = [e for e in especies if e in classes_e206]
    comuns = [e for e in conhecidas if e in classes_e1]

    taxonomia = pd.read_csv(DS_METADATA_PATH / 'taxonomy.csv', dtype=str).set_index('primary_label')
    taxon = {e: taxonomia['class_name'].get(e, '—') for e in especies}
    positivos = sound.matriz_rotulos(trechos, comuns).sum(axis=0)
    eh_dominante = (trechos['site'] == sound.SITE_DOMINANTE).to_numpy()

    def por_taxon(lista, nome):
        return [e for e in lista if taxon[e] == nome]

    suficientes = [e for e, n in zip(comuns, positivos) if n >= sound.MIN_POSITIVOS]
    recortes = {
        f'Conhecidas pelo E206 ({len(conhecidas)})': (conhecidas, None),
        f'Em comum ({len(comuns)})': (comuns, None),
        f'Em comum, ≥ {sound.MIN_POSITIVOS} positivos ({len(suficientes)})': (suficientes, None),
        f"Aves em comum ({len(por_taxon(comuns, 'Aves'))})": (por_taxon(comuns, 'Aves'), None),
        f"Anfíbios em comum ({len(por_taxon(comuns, 'Amphibia'))})": (por_taxon(comuns, 'Amphibia'), None),
        f"Mamíferos do E206 ({len(por_taxon(conhecidas, 'Mammalia'))})": (por_taxon(conhecidas, 'Mammalia'), None),
        f'Em comum, só {sound.SITE_DOMINANTE}': (comuns, eh_dominante),
        'Em comum, demais locais': (comuns, ~eh_dominante),
    }

    tudo = np.ones(len(trechos), dtype=bool)
    teste = mascara_conjunto(trechos, divisao, 'teste')

    print("[pos_processar] Bootstrap nos arquivos completos e no teste...")
    secoes = []
    for titulo, linhas in ((f"Todos os {trechos['filename'].nunique()} arquivos", tudo),
                           (f"Só teste ({trechos.loc[teste, 'filename'].nunique()} arquivos)", teste)):
        secoes.append(
            f"## {titulo}\n\n"
            + graficos._markdown(tabela_recortes(modelos, trechos, especies, recortes, linhas))
            + "\n### Comparações pareadas\n\n"
            + graficos._markdown(comparacoes_pareadas(modelos, trechos, especies, comuns, linhas))
        )

    # --- por espécie, nas conhecidas pelo E206 ---
    Y = sound.matriz_rotulos(trechos, conhecidas)
    scores_e206 = modelos['E206'][1]
    auc = {nome: sound.auc_por_classe(Y, colunas(scores_e206[nome], classes_e206, conhecidas))
           for nome in NOMES_PONTUACAO}
    por_especie = pd.DataFrame({
        'primary_label': conhecidas,
        'nome': [taxonomia['scientific_name'].get(e, e) for e in conhecidas],
        'taxon': [taxon[e] for e in conhecidas],
        'n_positivos': Y.sum(axis=0),
        'auc_atual': auc['atual'], 'auc_clr': auc['CLR'], 'auc_clr_arquivo': auc['CLR+arquivo'],
    }).sort_values('auc_clr_arquivo', ascending=False)

    args.dir_saida.mkdir(parents=True, exist_ok=True)
    por_especie.to_csv(args.dir_saida / 'auc_por_especie.csv', index=False)

    texto = (
        "# Pontuações nos soundscapes, sem treino novo\n\n"
        "A divisão de arquivos está em `divisao_arquivos.csv`. O peso do máximo por arquivo é fixo em "
        f"{PESO_ARQUIVO:.1f}.\n\n" + "\n".join(secoes) + "\n## Ressalvas\n\n"
        "- O CLR vem das probabilidades já médias nas janelas: é uma aproximação do logit.\n"
        "- O CLR+arquivo usa só os trechos rotulados de cada arquivo, não o áudio inteiro.\n"
        "- No conjunto de teste, as espécies sem positivos ficam fora da média.\n"
        "- O teste tem poucos arquivos: use o IC, não só o valor pontual.\n"
    )
    (args.dir_saida / 'resumo.md').write_text(texto, encoding='utf-8')
    print("\n" + texto)
    print(f"[pos_processar] Saídas em: {args.dir_saida}")


# ============================ MODO LOGITS ============================

def ler_logits(pasta: Path, folds: list = None) -> dict:
    """Agrupa os arquivos por configuração: {(n, f): {fold: caminho}}."""
    grupos = {}
    for caminho in sorted(Path(pasta).glob('logits_fold_*.npy')):
        achado = PADRAO_LOGITS.search(caminho.name)
        if achado is None:
            continue
        fold = int(achado.group(1))
        if folds is None or fold in folds:
            grupos.setdefault((achado.group(2), achado.group(3)), {})[fold] = caminho
    return grupos


def rodar_logits(args, trechos: pd.DataFrame, divisao: pd.DataFrame):
    grupos = ler_logits(args.logits, args.folds)
    if CONFIG_ATUAL not in grupos:
        print(f"[ERRO] Sem a configuração atual {CONFIG_ATUAL} em {args.logits}. "
              "Rode inferir_logits_soundscapes.py antes.")
        sys.exit(1)

    classes = protocolo_cv.ler_classes() if args.metricas is None else base.ler_classes(args.metricas)
    especies = sorted({e for r in trechos['rotulo'] for e in r.split(';')})
    conhecidas = [e for e in especies if e in classes]
    Y = sound.matriz_rotulos(trechos, conhecidas)
    arquivos = trechos['filename'].to_numpy()
    desenvolvimento = mascara_conjunto(trechos, divisao, 'desenvolvimento')
    teste = mascara_conjunto(trechos, divisao, 'teste')

    folds_atual = sorted(grupos[CONFIG_ATUAL])
    pontos = {}
    linhas = []
    for config, caminhos in sorted(grupos.items()):
        if sorted(caminhos) != folds_atual:
            print(f"[pos_processar] [Aviso] {config} ignorada: folds {sorted(caminhos)} ≠ {folds_atual}.")
            continue
        logits = np.stack([np.load(caminhos[k]) for k in folds_atual])
        if logits.shape[1] != len(trechos) or logits.shape[3] != len(classes):
            print(f"[ERRO] {config}: formato {logits.shape} incompatível com "
                  f"{len(trechos)} trechos e {len(classes)} classes.")
            sys.exit(1)
        scores = colunas(pontuacao_logits(logits, args.multirrotulo), classes, conhecidas)
        pontos[config] = scores
        linhas.append({
            'Janelas': config[0], 'Fração': config[1],
            'AUC desenvolvimento': sound.auc_macro(Y[desenvolvimento], scores[desenvolvimento]),
            'AUC desenvolvimento + arquivo': sound.auc_macro(
                Y[desenvolvimento], somar_maximo_arquivo(scores, arquivos)[desenvolvimento]),
        })

    # A escolha usa só o desenvolvimento; o teste é lido depois.
    tabela = pd.DataFrame(linhas).sort_values('AUC desenvolvimento', ascending=False).reset_index(drop=True)
    melhor = (str(tabela.loc[0, 'Janelas']), str(tabela.loc[0, 'Fração']))
    auc_atual = float(tabela.loc[(tabela['Janelas'] == CONFIG_ATUAL[0])
                                 & (tabela['Fração'] == CONFIG_ATUAL[1]), 'AUC desenvolvimento'].iloc[0])
    ganho = float(tabela.loc[0, 'AUC desenvolvimento']) - auc_atual
    escolhida = melhor if ganho >= GANHO_MINIMO else CONFIG_ATUAL

    def no_teste(config):
        return {'atual': sound.auc_macro(Y[teste], pontos[config][teste]),
                'arquivo': sound.auc_macro(Y[teste], somar_maximo_arquivo(pontos[config], arquivos)[teste])}

    resultado_atual, resultado_escolhida = no_teste(CONFIG_ATUAL), no_teste(escolhida)
    comparacao = ''
    if escolhida != CONFIG_ATUAL:
        r = base.bootstrap(base.macro(Y[teste], pontos[escolhida][teste]),
                           base.macro(Y[teste], pontos[CONFIG_ATUAL][teste]), arquivos[teste])
        comparacao = (f"\nEscolhida − atual, no teste: {r['delta']:+.3f}, "
                      f"IC95% [{r['inf']:+.3f}, {r['sup']:+.3f}].\n")

    tabela_fmt = tabela.copy()
    for coluna in ('AUC desenvolvimento', 'AUC desenvolvimento + arquivo'):
        tabela_fmt[coluna] = tabela_fmt[coluna].map('{:.3f}'.format)

    tipo = 'logit (multirrótulo)' if args.multirrotulo else 'logit recentrado'
    texto = (
        f"# Janelas de inferência nos soundscapes ({tipo})\n\n"
        f"- Espécies conhecidas: **{len(conhecidas)}** | checkpoints: **{len(folds_atual)}** (folds {folds_atual})\n"
        f"- Regra: trocar a configuração atual só com ganho ≥ {GANHO_MINIMO} em desenvolvimento.\n\n"
        "## Desenvolvimento\n\n" + graficos._markdown(tabela_fmt)
        + f"\nMelhor: janelas {melhor[0]}, fração {melhor[1]}; ganho de {ganho:+.3f}. "
        f"**Escolhida: janelas {escolhida[0]}, fração {escolhida[1]}.**\n\n"
        "## Teste\n\n" + graficos._markdown(pd.DataFrame([
            {'Configuração': 'atual', 'AUC': f"{resultado_atual['atual']:.3f}",
             'AUC + arquivo': f"{resultado_atual['arquivo']:.3f}"},
            {'Configuração': 'escolhida', 'AUC': f"{resultado_escolhida['atual']:.3f}",
             'AUC + arquivo': f"{resultado_escolhida['arquivo']:.3f}"},
        ])) + comparacao
    )
    args.dir_saida.mkdir(parents=True, exist_ok=True)
    (args.dir_saida / 'resumo_logits.md').write_text(texto, encoding='utf-8')
    print("\n" + texto)
    print(f"[pos_processar] Saídas em: {args.dir_saida}")


# ============================ MAIN ============================

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding='utf-8')

    parser = argparse.ArgumentParser(description="Novas pontuações nos soundscapes.")
    parser.add_argument('--dir-e206', type=Path, default=base.DIR_E206, help='Pasta soundscapes/ do E206.')
    parser.add_argument('--dir-e1', type=Path, default=base.DIR_E1, help='Pasta soundscapes/ do E1.')
    parser.add_argument('--metricas-e206', type=Path, default=base.METRICAS_E206)
    parser.add_argument('--metricas-e1', type=Path, default=base.METRICAS_E1)
    parser.add_argument('--dir-saida', type=Path, default=DIR_SAIDA, help='Pasta de saída.')
    parser.add_argument('--logits', type=Path, default=None, help='Pasta de inferir_logits_soundscapes.py.')
    parser.add_argument('--metricas', type=Path, default=None,
                        help='Modo --logits: metricas.json com as classes (padrão: TCC_ROTULOS_CV/todos.csv).')
    parser.add_argument('--multirrotulo', action='store_true', help='Modo --logits: modelo treinado com BCE.')
    parser.add_argument('--folds', type=int, nargs='+', default=None, help='Modo --logits: restringe os folds.')
    argumentos = parser.parse_args()

    trechos_todos = gerar_soundscapes.carregar_trechos()
    divisao_arquivos = dividir_arquivos(trechos_todos)
    argumentos.dir_saida.mkdir(parents=True, exist_ok=True)
    divisao_arquivos.to_csv(argumentos.dir_saida / 'divisao_arquivos.csv', index=False)
    print(f"[pos_processar] Divisão: {divisao_arquivos['conjunto'].value_counts().to_dict()} arquivos.")

    if argumentos.logits is None:
        rodar_probabilidades(argumentos, trechos_todos, divisao_arquivos)
    else:
        rodar_logits(argumentos, trechos_todos, divisao_arquivos)
