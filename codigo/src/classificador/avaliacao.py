from pathlib import Path
import sys
import json
import datetime
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay

CAMINHO_SRC = Path(__file__).resolve().parents[1]
if str(CAMINHO_SRC) not in sys.path:
    sys.path.insert(0, str(CAMINHO_SRC))

from dataset_path import PATH_SAIDA_AVALIACOES

# ============================ PARÂMETROS ============================
NOME_RESUMO = 'resumo.txt'
NOME_METRICAS = 'metricas.json'

# Protocolo unificado (5-fold): avaliacoes/cv/<ID_MODELO>/fold_<k>/
NOME_DIR_CV = 'cv'
NOME_PREDICOES = 'predicoes.csv'

# Quantas classes mais prováveis guardar por amostra (p/ top-k no comparar.py).
TOP_K_PREDICOES = 5


def pasta_cv(id_modelo: str, fold: int, raiz=PATH_SAIDA_AVALIACOES) -> Path:
    """
        Pasta fixa (sobrescrita a cada execução) de um modelo em um fold do
        protocolo unificado: <raiz>/cv/<id_modelo>/fold_<k>/.
    """
    pasta = Path(raiz) / NOME_DIR_CV / str(id_modelo) / f'fold_{int(fold)}'

    try:
        pasta.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        print(f"[ERRO] Não é possível criar/gravar em {pasta}: {e}")
        print("       Verifique a variável de ambiente TCC_SAIDA_AVALIACOES.")
        sys.exit(1)

    return pasta


def salvar_predicoes(pasta, caminhos, y_true, y_pred, scores=None, ids_classes=None):
    """
        Salva predicoes.csv (uma linha por amostra do teste) — base dos testes
        pareados (McNemar) e do top-k no comparar.py.

        Colunas: caminho_arq, y_true, y_pred e, se `scores` (N x C: probas ou
        decision_function) for informado, top5 (ids separados por ';',
        do mais provável ao menos) e score_true (score da classe real).

        ids_classes: id (rotulo_id) de cada coluna de `scores`; default 0..C-1.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)

    df = pd.DataFrame({
        'caminho_arq': list(caminhos),
        'y_true': y_true,
        'y_pred': y_pred,
    })

    if scores is not None:
        scores = np.asarray(scores, dtype=np.float64)
        if ids_classes is None:
            ids_classes = np.arange(scores.shape[1])
        ids_classes = np.asarray(ids_classes, dtype=np.int64)

        k = min(TOP_K_PREDICOES, scores.shape[1])
        ordem = np.argsort(-scores, axis=1)[:, :k]          # (N, k) colunas
        top_ids = ids_classes[ordem]                        # (N, k) rotulo_id
        df['top5'] = [';'.join(map(str, linha)) for linha in top_ids]

        coluna_de = {int(c): i for i, c in enumerate(ids_classes)}
        df['score_true'] = [
            float(scores[i, coluna_de[t]]) if t in coluna_de else np.nan
            for i, t in enumerate(y_true)
        ]

    caminho = Path(pasta) / NOME_PREDICOES
    try:
        df.to_csv(caminho, index=False)
    except Exception as e:
        print(f"[Aviso] Não foi possível salvar {caminho}: {e}")

    return caminho


def _proximo_numero(raiz: Path) -> int:
    """
        Retorna o próximo número de avaliação (1, 2, ...) escaneando as pastas
        existentes no padrão 'avaliacao_<NNN>_<timestamp>'.
    """
    maior = 0
    if raiz.exists():
        for pasta in raiz.iterdir():
            if pasta.is_dir() and pasta.name.startswith('avaliacao_'):
                try:
                    numero = int(pasta.name.split('_')[1])
                    maior = max(maior, numero)
                except (IndexError, ValueError):
                    continue
    return maior + 1


def criar_pasta_avaliacao(raiz=PATH_SAIDA_AVALIACOES) -> Path:
    """
        Cria a próxima pasta de avaliação: <raiz>/avaliacao_<NNN>_<YYYY-MM-DD_HH-MM-SS>.
        Retorna o caminho da pasta criada.

        Se não for possível criar/gravar em `raiz` (ex.: /avaliacoes sem
        permissão), encerra com mensagem clara de como corrigir.
    """
    raiz = Path(raiz)

    try:
        raiz.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        print(f"[ERRO] Não é possível criar/gravar na pasta de avaliações {raiz}: {e}")
        print("       Verifique a variável de ambiente TCC_SAIDA_AVALIACOES.")
        sys.exit(1)

    numero = _proximo_numero(raiz)
    timestamp = datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')

    pasta = raiz / f'avaliacao_{numero:03d}_{timestamp}'
    pasta.mkdir(parents=True, exist_ok=True)

    return pasta


def plotar_matriz_confusao(matriz, classes, caminho):
    """
        Salva o heatmap da matriz de confusão.
        Se a escrita falhar (memória/disco), apenas exibe o aviso no terminal.
    """
    try:
        disp = ConfusionMatrixDisplay(confusion_matrix=matriz, display_labels=classes)
        disp.plot(cmap='Blues', colorbar=True)
        plt.title('Matriz de Confusão')
        plt.tight_layout()
        plt.savefig(str(caminho), dpi=150)
    except Exception as e:
        print(f"[Aviso] Não foi possível salvar {caminho}: {e}")
    finally:
        plt.close()


def plotar_metricas_classes(metricas_por_classe, caminho):
    """
        Salva o gráfico de barras agrupado precision/recall/f1 por classe.
        Se a escrita falhar (memória/disco), apenas exibe o aviso no terminal.
    """
    try:
        classes = [m['classe'] for m in metricas_por_classe]
        x = np.arange(len(classes))
        largura = 0.25

        precisao = [m['precisao'] for m in metricas_por_classe]
        recall = [m['recall'] for m in metricas_por_classe]
        f1 = [m['f1'] for m in metricas_por_classe]

        fig, ax = plt.subplots(figsize=(max(8, 2 * len(classes)), 5))
        ax.bar(x - largura, precisao, largura, label='Precisão')
        ax.bar(x, recall, largura, label='Recall')
        ax.bar(x + largura, f1, largura, label='F1-Score')

        ax.set_xticks(x)
        ax.set_xticklabels(classes, rotation=45, ha='right')
        ax.set_ylim(0, 1.05)
        ax.set_ylabel('Valor')
        ax.set_title('Métricas por Classe')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)

        plt.tight_layout()
        plt.savefig(str(caminho), dpi=150)
    except Exception as e:
        print(f"[Aviso] Não foi possível salvar {caminho}: {e}")
    finally:
        plt.close()


def plotar_importancia_features(importancias, nomes, caminho, top_n=20):
    """
        Salva o gráfico de barras horizontais das top_n features mais importantes.
        Se a escrita falhar (memória/disco), apenas exibe o aviso no terminal.
    """
    try:
        indices = np.argsort(importancias)[::-1][:top_n]

        nomes_top = [nomes[i] for i in indices[::-1]]
        valores = importancias[indices][::-1]

        fig, ax = plt.subplots(figsize=(10, max(4, 0.35 * len(nomes_top))))
        ax.barh(nomes_top, valores, color='tab:green')
        ax.set_xlabel('Importância')
        ax.set_title(f'Top {top_n} Características mais Importantes (Random Forest)')
        ax.grid(axis='x', alpha=0.3)

        plt.tight_layout()
        plt.savefig(str(caminho), dpi=150)
    except Exception as e:
        print(f"[Aviso] Não foi possível salvar {caminho}: {e}")
    finally:
        plt.close()


def _formatar_parametros(parametros: dict) -> list:
    """
        Converte o dict de parâmetros em linhas 'chave = valor'.
    """
    if not parametros:
        return []

    return [f"  {chave} = {valor}" for chave, valor in parametros.items()]


def _metricas_para_json(metricas, acuracias_fold, nome_modelo, tempo, parametros=None):
    """
        Monta um dict serializável com todas as métricas e parâmetros.
    """
    dados = {
        'modelo': nome_modelo,
        'tempo_segundos': round(tempo, 2),
        'acuracias_fold': [round(a, 4) for a in acuracias_fold],
        'acuracia_media': round(float(np.mean(acuracias_fold)), 4),
        'acuracia_desvio': round(float(np.std(acuracias_fold)), 4),
        'accuracy': round(metricas['accuracy'], 4),
        'precision_macro': round(metricas['precision_macro'], 4),
        'recall_macro': round(metricas['recall_macro'], 4),
        'f1_macro': round(metricas['f1_macro'], 4),
        'por_classe': [
            {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()}
            for m in metricas['por_classe']
        ],
        'matriz_confusao': metricas['matriz_confusao'].tolist(),
        'classes': metricas['classes'],
    }

    if parametros is not None:
        dados['parametros'] = parametros

    return dados


def salvar_avaliacao(pasta, nome_modelo, metricas, acuracias_fold, tempo, parametros=None,
                     eh_cv=True):
    """
        Salva resumo.txt e metricas.json na pasta de avaliação, incluindo os
        parâmetros usados (folds, classificadores, etc.) quando informados.

        eh_cv:
          True  (default) -> fluxo de cross-validation clássico (escreve
                             "Acurácia por fold" e "média ± desvio").
          False           -> avaliação única sem folds (ex.: CNN no teste);
                             escreve apenas "Acurácia no teste".

        Se a escrita falhar (memória/disco), apenas exibe o aviso no terminal.

        Retorna o caminho da pasta.
    """
    pasta = Path(pasta)

    try:
        dados_json = _metricas_para_json(metricas, acuracias_fold, nome_modelo, tempo, parametros)

        with open(pasta / NOME_METRICAS, 'w', encoding='utf-8') as f:
            json.dump(dados_json, f, ensure_ascii=False, indent=2)

        linhas = []
        linhas.append(f"Modelo: {nome_modelo}")
        linhas.append(f"Tempo de treino/avaliação: {tempo:.2f}s")

        if parametros:
            linhas.append("")
            linhas.append("Parâmetros:")
            linhas.extend(_formatar_parametros(parametros))

        linhas.append("")
        if eh_cv:
            linhas.append("Acurácia por fold: " + ", ".join(f"{a:.4f}" for a in acuracias_fold))
            linhas.append(f"Acurácia média ± desvio: {np.mean(acuracias_fold):.4f} ± {np.std(acuracias_fold):.4f}")
        else:
            linhas.append(f"Acurácia no teste: {metricas['accuracy']:.4f}")
        linhas.append("")
        linhas.append(f"Acurácia (out-of-fold): {metricas['accuracy']:.4f}")
        linhas.append(f"Precisão (macro): {metricas['precision_macro']:.4f}")
        linhas.append(f"Recall (macro): {metricas['recall_macro']:.4f}")
        linhas.append(f"F1-Score (macro): {metricas['f1_macro']:.4f}")
        linhas.append("")
        linhas.append("Métricas por classe:")
        for m in metricas['por_classe']:
            linhas.append(
                f"  {m['classe']:<10} precisão={m['precisao']:.4f} recall={m['recall']:.4f} f1={m['f1']:.4f}"
            )

        with open(pasta / NOME_RESUMO, 'w', encoding='utf-8') as f:
            f.write("\n".join(linhas) + "\n")
    except Exception as e:
        print(f"[Aviso] Não foi possível salvar a avaliação em {pasta}: {e}")

    return pasta