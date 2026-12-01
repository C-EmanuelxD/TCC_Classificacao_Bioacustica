"""
Gera o dataset de composições RGB (3 canais: mel/harmônica/percussiva)
como imagens .png para o cenário 3 (CNN ponto-a-ponto).

Cada áudio vira uma única imagem inteira (sem janelas) em dataset_cnn_comp/.
As imagens são organizadas em subpastas por rótulo (pronto p/ ImageFolder):
    dataset_cnn_comp/<rotulo>/<stem>.png

Paralelismo: ProcessPoolExecutor (MAX_WORKERS=16) — o gargalo (filtros + STFT/HPSS)
é CPU-bound e segue o GIL; threads não escalam, processos sim.

Fluxo por áudio:
    librosa.load(sr=32000) -> padronizar 40s -> espectrogramas (mel+HPSS)
    -> matriz (H, W, 3) float32 dB -> normalizar [DB_MIN_COMP, DB_MAX_COMP]
    -> uint8 RGB (mel→R, harmônica→G, percussiva→B) -> cv2.imwrite PNG.

Roda via:  python src/cnn_ponto_ponto/gerar_dataset_comp.py   (raiz do repo)
"""

import sys
import os
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

# 1 thread BLAS por processo -> os N processos mapeiam 1:1 aos núcleos
# (evita oversubscription: cada processo não spawna múltiplas threads BLAS).
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

import numpy as np
import librosa
import cv2

# Garante que src/ esteja no sys.path (imports root-relative).
CAMINHO_SRC = Path(__file__).resolve().parents[1]
if str(CAMINHO_SRC) not in sys.path:
    sys.path.insert(0, str(CAMINHO_SRC))

import pre_processamento.helpers as helpers
import pre_processamento.espectrograma_gen as espectrograma_gen
from extracao.extracao_lote import listar_labels, listar_audios_label, _barra_progresso
from dataset_path import PATH_SAIDA_CNN_COMP

# ============================ PARÂMETROS ============================

# Quantas labels (pastas de train_audio) processar (primeiras alfabéticas).
N_LABELS = 206

# Número de PROCESSOS que processam/gravam os PNGs em paralelo.
# Usa ProcessPoolExecutor (não threads) porque o gargalo — filtros Butterworth
# (filtfilt) + STFT/HPSS do librosa — é CPU-bound e segue o GIL: threads não
# paralelizam de verdade (medido ~1 core efetivo). Com processos, escala
# ~linearmente com os núcleos (~10-14x em 16 cores).
# Ajuste conforme CPU da máquina (padrão 16 na VPS). Não afeta o resultado.
MAX_WORKERS = 16


def _processar_audio(caminho_audio: str, nome: str, rotulo: str,
                     diretorio_saida: Path) -> tuple:
    """
        Processa um áudio: gera a composição RGB e salva como PNG.

        Retorna (nome, True, None) em sucesso ou (nome, False, erro) em falha.
    """
    try:
        audio, _ = librosa.load(caminho_audio, sr=helpers.SR_PADRAO)
        audio_padronizado = helpers._padronizar_tempo_audio(audio)

        _, _, _, matriz = espectrograma_gen.gerar_espectrogramas(audio_padronizado)
        rgb = espectrograma_gen.matriz_para_rgb(matriz)

        destino = diretorio_saida / rotulo
        destino.mkdir(parents=True, exist_ok=True)

        caminho_png = destino / f"{nome}.png"
        # OpenCV espera BGR no disco; a matriz está em RGB.
        cv2.imwrite(str(caminho_png), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

        return nome, True, None
    except Exception as e:
        return nome, False, str(e)


def processar_labels(labels: list, diretorio_saida: Path = PATH_SAIDA_CNN_COMP,
                     max_workers: int = MAX_WORKERS):
    """
        Processa todos os áudios das labels em paralelo (ProcessPoolExecutor),
        exibindo barra de progresso geral e resumo por label.

        Retorna (processados, sucessos, falhas, erros).
    """
    tarefas = [
        (rotulo, caminho, nome)
        for rotulo in labels
        for caminho, nome in listar_audios_label(rotulo)
    ]

    total = len(tarefas)
    processados = 0
    sucessos = 0
    falhas = 0
    erros = []

    sucessos_por_label = {rotulo: 0 for rotulo in labels}
    falhas_por_label = {rotulo: 0 for rotulo in labels}

    inicio = time.time()

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futuros = {
            executor.submit(_processar_audio, caminho, nome, rotulo, diretorio_saida): (rotulo, nome)
            for rotulo, caminho, nome in tarefas
        }

        for futuro in as_completed(futuros):
            rotulo, nome = futuros[futuro]
            _, ok, erro = futuro.result()

            processados += 1
            sucessos += int(ok)
            falhas += int(not ok)
            sucessos_por_label[rotulo] += int(ok)
            falhas_por_label[rotulo] += int(not ok)

            if erro is not None:
                erros.append((nome, erro))

            sys.stdout.write(_barra_progresso(processados, total))
            sys.stdout.flush()

    print("\nResumo por label:")
    for rotulo in labels:
        print(f"  {rotulo}: {sucessos_por_label[rotulo]} ok | {falhas_por_label[rotulo]} falhas")

    decorrido = time.time() - inicio
    media = decorrido / processados if processados else 0.0

    print(f"\nFinalizado em {decorrido:.1f}s | {processados} processados | "
          f"{sucessos} sucessos | {falhas} falhas | média {media:.2f}s/áudio "
          f"(MAX_WORKERS={max_workers})")

    if erros:
        print(f"\n{len(erros)} erro(s):")
        for nome, erro in erros[:20]:
            print(f"  - {nome}: {erro}")
        if len(erros) > 20:
            print(f"  ... e mais {len(erros) - 20} erro(s).")

    return processados, sucessos, falhas, erros


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding='utf-8')

    helpers.MODO_NAO_BLOQUEANTE = True

    # Verifica/garante a pasta de saída ANTES de processar:
    # 1) tenta criar se não existir (mkdir parents=True, exist_ok=True);
    # 2) tenta escrever+apagar um arquivo temporário para confirmar permissões.
    # Se qualquer passo falhar, aborta com instrução clara (não processa nada).
    print(f"Verificando pasta de saída: {PATH_SAIDA_CNN_COMP}")
    try:
        PATH_SAIDA_CNN_COMP.mkdir(parents=True, exist_ok=True)
        if not PATH_SAIDA_CNN_COMP.is_dir():
            print(f"[ERRO] O caminho existe mas não é uma pasta: {PATH_SAIDA_CNN_COMP}")
            sys.exit(1)

        teste = PATH_SAIDA_CNN_COMP / '.teste_escrita'
        teste.write_text('ok')
        teste.unlink(missing_ok=True)
        print(f"OK: pasta gravável — {PATH_SAIDA_CNN_COMP}")
    except PermissionError as e:
        print(f"[ERRO] Sem permissão de escrita na pasta {PATH_SAIDA_CNN_COMP}: {e}")
        print("       Crie com: sudo mkdir -p /workspace/dataset/dataset_cnn_comp && "
              "sudo chown -R $USER /workspace/dataset/dataset_cnn_comp")
        sys.exit(1)
    except Exception as e:
        print(f"[ERRO] Não foi possível criar/acessar {PATH_SAIDA_CNN_COMP}: {e}")
        sys.exit(1)

    labels = listar_labels()[:N_LABELS]

    total_audios = sum(len(listar_audios_label(label)) for label in labels)

    print(f"Gerando composições RGB — processando {len(labels)} labels "
          f"(primeiras alfabéticas):")
    for label in labels:
        print(f"  - {label}: {len(listar_audios_label(label))} áudios")
    print(f"Total de áudios: {total_audios}")
    print(f"Saída: {PATH_SAIDA_CNN_COMP}")

    print("\nSalvando composições como PNG...")
    processar_labels(labels)

    # ------------------------------------------------------------------
    # Estratificação intra-classe (70/15/15) → CSVs em rotulos_cnn/
    # ------------------------------------------------------------------
    from cnn_ponto_ponto.estratificacao import executar_estratificacao
    executar_estratificacao()

    print(f"\nDica: a pasta {PATH_SAIDA_CNN_COMP} pode ser usada diretamente com "
          "torchvision.datasets.ImageFolder para treinar a CNN ponto-a-ponto.")
