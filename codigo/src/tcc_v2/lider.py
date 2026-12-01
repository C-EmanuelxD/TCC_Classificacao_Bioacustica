"""
TCC v2, passo 0: ponte (somente leitura) para o código da replicação do vencedor.

Na VPS a pasta se chama `lider_comp/` e o pacote usa imports relativos
(`from . import config as C`), então basta pôr a pasta-mãe no sys.path e importar
`lider_comp.<módulo>`. Na máquina local a cópia se chama `codigo_lider/`: aí o
pacote é registrado como `lider_comp` via importlib (spec_from_file_location).

NADA em lider_comp/ é editado.

Assinaturas usadas (conferidas no código real em 07/11/2026):
    metricas.auc_macro(y, p)
    dados.classes() -> list[234]; dados.indice_classes(); dados.taxonomia() (DataFrame
        indexado pela classe, com 'class_name' e 'genero'); dados.focais() (DataFrame com
        'filename', 'caminho', 'alvo' = vetor 234, secundários 0,5); dados.lss() (DataFrame
        'filename', 'inicio' (s), 'caminho', 'site', 'alvo'); dados.site(nome_arquivo)
    pos_processamento.PosProcessador(df_lss).finetuned(p, site) / .perch(p);
        rank_blend(p_ft, p_perch, cobertas=None, w_ft=0.8, w_perch=0.2); rank_colunas(p)
    perch_nativo.PerchCache(npz): .cobertas (234 bool), .tab[(caminho, inicio_amostras)]
    config: SR=32000, AMOSTRAS=160000, POS_FT, POS_PERCH, PESO_FINETUNED, PESO_PERCH_NATIVO
    audio.ler(caminho, inicio_amostras, n), audio.normalizar_absmax(x), audio.FrontendMel

Verificação:
    python src/tcc_v2/lider.py
"""

from pathlib import Path
import importlib
import importlib.util
import sys

CAMINHO_SRC = Path(__file__).resolve().parents[1]
if str(CAMINHO_SRC) not in sys.path:
    sys.path.insert(0, str(CAMINHO_SRC))

from dataset_path import PATH_LIDER, PATH_LIDER_SAIDAS

NOME_PACOTE = 'lider_comp'


def _registrar_pacote():
    """Garante que `lider_comp` seja importável, qualquer que seja o nome da pasta."""
    if NOME_PACOTE in sys.modules:
        return
    if not (PATH_LIDER / '__init__.py').exists():
        raise FileNotFoundError(
            f"Pacote do lider não encontrado em {PATH_LIDER}. "
            "Defina TCC_LIDER_PATH (VPS: /workspace/pasta_mae/lider_comp).")
    if PATH_LIDER.name == NOME_PACOTE:
        pai = str(PATH_LIDER.parent)
        if pai not in sys.path:
            sys.path.insert(0, pai)
        importlib.import_module(NOME_PACOTE)
        return
    spec = importlib.util.spec_from_file_location(
        NOME_PACOTE, PATH_LIDER / '__init__.py', submodule_search_locations=[str(PATH_LIDER)])
    modulo = importlib.util.module_from_spec(spec)
    sys.modules[NOME_PACOTE] = modulo
    spec.loader.exec_module(modulo)


def importar(nome: str):
    """Módulo do lider pelo nome curto, ex.: importar('metricas')."""
    _registrar_pacote()
    return importlib.import_module(f'{NOME_PACOTE}.{nome}')


def cfg():
    """lider_comp.config (SR, AMOSTRAS, POS_FT, ...)."""
    return importar('config')


def saidas() -> Path:
    """Pasta saidas/ do lider (caches, PLs, divisões)."""
    return PATH_LIDER_SAIDAS


if __name__ == '__main__':
    m = importar('metricas')
    c = cfg()
    print(f"lider em {PATH_LIDER} | saidas em {PATH_LIDER_SAIDAS}")
    print(f"auc_macro={m.auc_macro.__name__} | SR={c.SR} | AMOSTRAS={c.AMOSTRAS} | "
          f"classes={len(importar('dados').classes())}")
