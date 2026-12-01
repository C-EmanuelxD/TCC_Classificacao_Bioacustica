from pathlib import Path
import os
import sys
import time
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed

CAMINHO_SRC = Path(__file__).resolve().parents[1]
if str(CAMINHO_SRC) not in sys.path:
    sys.path.insert(0, str(CAMINHO_SRC))

import extracao.extrator as extrator
from dataset_path import DS_TRAIN_PATH, PATH_SAIDA_EXTRACAO

# ============================ PARÂMETROS ============================
N_LABELS = 5
# Teto de 16 threads: na VPS os.cpu_count() reporta 128 (host), e o
# pré-processamento (librosa) é limitado pelo GIL — mais threads só disputam
# CPU/memória. Mesmo teto do gerar_dataset_comp.py. Vale p/ main.py e lpq_rlbp.py.
MAX_WORKERS = min(os.cpu_count() or 1, 16)
NOME_ARQUIVO_SAIDA = 'caracteristicas.npz'


def _barra_progresso(atual: int, total: int, largura: int = 40) -> str:
    pct = (atual / total) if total else 0.0
    preenchido = int(largura * pct)
    barra = '#' * preenchido + '-' * (largura - preenchido)
    return f"\r[{barra}] {pct * 100:5.1f}% ({atual}/{total})"


def listar_labels() -> list:
    """
        Lista as labels (pastas de train_audio) em ordem alfabética.
    """
    raiz = Path(DS_TRAIN_PATH)
    return sorted(p.name for p in raiz.iterdir() if p.is_dir())


def listar_audios_label(label: str) -> list:
    """
        Lista os .ogg de uma label como (caminho, nome_sem_extensao).
    """
    pasta = Path(DS_TRAIN_PATH) / label
    return [(str(arquivo), arquivo.stem) for arquivo in sorted(pasta.glob('*.ogg'))]


def processar_audio(caminho_audio, nome, rotulo, diretorio_saida):
    """
        Processa um áudio: extrai o vetor de características e salva em
        diretorio_saida/<rotulo>_<nome>.npz (vetor + nomes + rotulo + audio).

        Retorna (nome, True, None) ou (nome, False, erro).
    """
    try:
        vetor = extrator.extrair_vetor_de_audio(caminho_audio)
        nomes = extrator.nomes_colunas()

        destino = Path(diretorio_saida)
        destino.mkdir(parents=True, exist_ok=True)

        np.savez_compressed(
            destino / f"{rotulo}_{nome}.npz",
            vetor=vetor,
            nomes=np.array(nomes),
            rotulo=rotulo,
            audio=caminho_audio,
        )

        return nome, True, None
    except Exception as e:
        return nome, False, str(e)


def processar_labels(labels: list, diretorio_saida=PATH_SAIDA_EXTRACAO, max_workers=MAX_WORKERS):
    """
        Processa todos os áudios das labels em paralelo (ThreadPoolExecutor),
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

    print(f"[Descritores] {extrator.resumo_descritores()}")

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futuros = {
            executor.submit(processar_audio, caminho, nome, rotulo, diretorio_saida): (rotulo, nome)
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

    labels = listar_labels()[:N_LABELS]

    print(f"Processando {N_LABELS} labels (primeiras alfabéticas):")
    for label in labels:
        print(f"  - {label}: {len(listar_audios_label(label))} áudios")

    total = sum(len(listar_audios_label(label)) for label in labels)
    print(f"Total de áudios: {total}")

    print(f"Salvando vetores em {PATH_SAIDA_EXTRACAO}...")
    processar_labels(labels)

    print("\nDica: a normalização (StandardScaler) agora é feita por fold no "
          "cross-validation (APLICAR_SCALER em src/classificador/treino.py). "
          "Rode um classificador em src/classificador/ para avaliar.")