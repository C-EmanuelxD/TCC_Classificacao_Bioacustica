from pathlib import Path
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import librosa
import numpy as np

CAMINHO_SRC = Path(__file__).resolve().parents[1]
if str(CAMINHO_SRC) not in sys.path:
    sys.path.insert(0, str(CAMINHO_SRC))

import pre_processamento.helpers as helpers
import pre_processamento.espectrograma_gen as espectrograma_gen
import pre_processamento.segmentacao as segmentacao

from dataset_path import DS_TRAIN_SOUNDSCAPE_PATH, PATH_SAIDA_RUIDO_SOUNDSCAPE

# ============================ CONSTANTES ============================
TAMANHO_LOTE = 30
NOME_ARQUIVO_ESPECTROGRAMAS = 'espectrogramas.npz'
NOME_ARQUIVO_JANELAS = 'janelas.npz'


def _garantir_diretorio(caminho) -> Path:
    """
        Garante que o diretório exista, criando se necessário.
    """
    caminho = Path(caminho)
    caminho.mkdir(parents=True, exist_ok=True)
    return caminho


def _barra_progresso(atual: int, total: int, sucessos: int, falhas: int, largura: int = 40) -> str:
    """
        Monta a string da barra de progresso para reescrever a linha no terminal.
    """
    pct = (atual / total) if total else 0.0
    preenchido = int(largura * pct)
    barra = '#' * preenchido + '-' * (largura - preenchido)

    return f"\r[{barra}] {pct * 100:5.1f}% ({atual}/{total}) | OK {sucessos} | Erros {falhas}"


def processar_um_audio(caminho_audio, nome, raiz_saida):
    """
        Processa um único áudio e salva:
        - raiz_saida/nome/spectrograms/espectrogramas.npz (mel, harmonic, percussive);
        - raiz_saida/nome/janelas/{mel,harmonic,percussive,composicao}/janelas.npz;
        - raiz_saida/nome/janelas/colunas.npz.

        Retorna (nome, True, None) em sucesso ou (nome, False, mensagem_erro).
        Erros são capturados para não derrubar o lote.
    """
    try:
        audio, _ = librosa.load(caminho_audio, sr=helpers.SR_PADRAO)
        audio_padronizado = helpers._padronizar_tempo_audio(audio)

        mel_db, harmonic_db, percussive_db, matriz = espectrograma_gen.gerar_espectrogramas(audio_padronizado)

        dir_espectrogramas = _garantir_diretorio(Path(raiz_saida) / nome / 'spectrograms')
        np.savez_compressed(
            dir_espectrogramas / NOME_ARQUIVO_ESPECTROGRAMAS,
            mel=mel_db.astype(np.float32),
            harmonic=harmonic_db.astype(np.float32),
            percussive=percussive_db.astype(np.float32),
        )

        janelas_por_tipo, colunas = segmentacao.segmentar_janelas_np(matriz)

        dir_raiz_janelas = _garantir_diretorio(Path(raiz_saida) / nome / 'janelas')

        np.savez_compressed(dir_raiz_janelas / 'colunas.npz', colunas=colunas)

        for tipo, lista_janelas in janelas_por_tipo.items():
            dir_tipo = _garantir_diretorio(dir_raiz_janelas / tipo)
            dados = {f'janela_{i}': janela.astype(np.float32) for i, janela in enumerate(lista_janelas)}
            np.savez_compressed(dir_tipo / NOME_ARQUIVO_JANELAS, **dados)

        mascara = segmentacao._gerar_mascara_binaria(mel_db)
        recortes_mascara, _ = segmentacao.recortar_mascara(mascara)
        segmentacao.salvar_mascara(recortes_mascara, dir_raiz_janelas / 'mascara')

        return nome, True, None
    except Exception as e:
        return nome, False, str(e)


def processar_lote(lista_audios, raiz_saida, lote=TAMANHO_LOTE):
    """
        Processa a lista de (caminho, nome) em lotes de `lote` áudios,
        usando multithreading (ThreadPoolExecutor com max_workers=lote).

        Exibe uma barra de progresso no terminal, atualizada a cada áudio.

        Retorna (processados, sucessos, falhas, erros), onde erros é a lista
        de (nome, mensagem) dos áudios que falharam.
    """
    processados = 0
    sucessos = 0
    falhas = 0
    erros = []

    total = len(lista_audios)

    for inicio in range(0, total, lote):
        fatia = lista_audios[inicio:inicio + lote]

        with ThreadPoolExecutor(max_workers=lote) as executor:
            futuros = [
                executor.submit(processar_um_audio, caminho, nome, raiz_saida)
                for caminho, nome in fatia
            ]

            for futuro in as_completed(futuros):
                nome, ok, erro = futuro.result()
                processados += 1
                sucessos += int(ok)
                falhas += int(not ok)

                if erro is not None:
                    erros.append((nome, erro))

                sys.stdout.write(_barra_progresso(processados, total, sucessos, falhas))
                sys.stdout.flush()

    sys.stdout.write("\n")
    sys.stdout.flush()

    return processados, sucessos, falhas, erros


def listar_soundscapes() -> list:
    """
        Lista os .ogg de train_soundscapes como (caminho, nome_sem_extensao).
    """
    raiz = Path(DS_TRAIN_SOUNDSCAPE_PATH)
    return [(str(arquivo), arquivo.stem) for arquivo in sorted(raiz.glob('*.ogg'))]


if __name__ == "__main__":
    helpers.MODO_NAO_BLOQUEANTE = True

    inicio = time.time()

    print(f"Listando áudios de {DS_TRAIN_SOUNDSCAPE_PATH}...")
    lista = listar_soundscapes()
    print(f"Total de soundscapes: {len(lista)}")

    raiz_saida = PATH_SAIDA_RUIDO_SOUNDSCAPE
    _garantir_diretorio(raiz_saida)

    print(f"Salvando em {raiz_saida} com lotes de {TAMANHO_LOTE}...")
    processados, sucessos, falhas, erros = processar_lote(lista, raiz_saida)

    decorrido = time.time() - inicio
    media = decorrido / processados if processados else 0.0

    print(f"\nFinalizado em {decorrido:.1f}s | {processados} processados | "
          f"{sucessos} sucessos | {falhas} falhas | média {media:.2f}s/áudio")

    if erros:
        print(f"\n{len(erros)} erro(s):")
        for nome, erro in erros[:20]:
            print(f"  - {nome}: {erro}")
        if len(erros) > 20:
            print(f"  ... e mais {len(erros) - 20} erro(s).")