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
import extracao.normalizacao as normalizacao
from dataset_path import PATH_SAIDA_EXTRACAO

# Quantidade de labels (categorias) a processar
N_LABELS = 206

if __name__ == "__main__":
    helpers.MODO_NAO_BLOQUEANTE = True

    try:
        labels = extracao_lote.listar_labels()[:N_LABELS]

        total_audios = sum(len(extracao_lote.listar_audios_label(label)) for label in labels)

        print(f"Pipeline completo — processando {len(labels)} labels (primeiras alfabéticas):")
        for label in labels:
            print(f"  - {label}: {len(extracao_lote.listar_audios_label(label))} áudios")
        print(f"Total de áudios: {total_audios}")

        print("\n[1/2] Extraindo vetores de características...")
        extracao_lote.processar_labels(labels, PATH_SAIDA_EXTRACAO)

        print("\n[2/2] Normalizando vetores (StandardScaler entre amostras)...")
        normalizacao.ajustar_e_normalizar(PATH_SAIDA_EXTRACAO)

        print("\nPipeline completo concluído. Vetores normalizados e scaler.joblib salvo.")

    except Exception as e:
        raise RuntimeError(f"Erro ao executar o pipeline (Extração / Normalização): {e}") from e