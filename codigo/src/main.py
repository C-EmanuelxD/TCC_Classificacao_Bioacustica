import sys
import os

sys.stdout.reconfigure(encoding='utf-8')

# Garante que a pasta 'src' (que contém este arquivo) esteja no sys.path,
# independentemente de como o script for invocado.
pasta_src = os.path.dirname(os.path.abspath(__file__))
if pasta_src not in sys.path:
    sys.path.insert(0, pasta_src)

import pre_processamento.helpers as helpers
import extracao.extracao_lote as extracao_lote
from dataset_path import PATH_SAIDA_EXTRACAO

# Quantidade de labels (categorias) a processar
N_LABELS = 206

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Extração GLCM+LBP+Gabor (1416).")
    parser.add_argument('--n-labels', type=int, default=N_LABELS,
                        help=f'Quantas labels processar (padrão: {N_LABELS}). Piloto de tempo: '
                             f'--n-labels 10 (~146 áudios) com TCC_SAIDA_EXTRACAO=dataset_extracao_piloto.')
    args = parser.parse_args()

    helpers.MODO_NAO_BLOQUEANTE = True

    try:
        labels = extracao_lote.listar_labels()[:args.n_labels]

        total_audios = sum(len(extracao_lote.listar_audios_label(label)) for label in labels)

        print(f"Pipeline completo — processando {len(labels)} labels (primeiras alfabéticas):")
        for label in labels:
            print(f"  - {label}: {len(extracao_lote.listar_audios_label(label))} áudios")
        print(f"Total de áudios: {total_audios}")

        # Threads efetivas: o ThreadPoolExecutor não abre mais threads que tarefas.
        threads = min(extracao_lote.MAX_WORKERS, total_audios)
        print(f"Threads em uso: {threads} (MAX_WORKERS={extracao_lote.MAX_WORKERS} | "
              f"CPUs reportadas pelo sistema: {os.cpu_count()})")

        print("\nExtraindo vetores de características (brutos, sem normalização)...")
        extracao_lote.processar_labels(labels, PATH_SAIDA_EXTRACAO)

        print("\nExtração concluída. Vetores brutos salvos.")
        print("A normalização (StandardScaler) é aplicada por fold no cross-validation "
              "(ver APLICAR_SCALER em src/classificador/treino.py).")

    except Exception as e:
        raise RuntimeError(f"Erro ao executar o pipeline (Extração): {e}") from e