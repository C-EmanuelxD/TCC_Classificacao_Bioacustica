from pathlib import Path
import sys
import numpy as np

CAMINHO_SRC = Path(__file__).resolve().parents[1]
if str(CAMINHO_SRC) not in sys.path:
    sys.path.insert(0, str(CAMINHO_SRC))

import extracao.glcm as glcm
import extracao.lbp as lbp
import extracao.gabor as gabor
import extracao.agregacao as agregacao
import pre_processamento.helpers as helpers
import pre_processamento.espectrograma_gen as espectrograma_gen
import pre_processamento.segmentacao as segmentacao

from dataset_path import PATH_SAIDA_RUIDO_SOUNDSCAPE

# ============================ PARÂMETROS ============================
# Tipos de espectrograma usados na extração (pastas dentro de janelas/)
TIPOS = ['mel', 'harmonic', 'percussive', 'mascara']

# Faixa fixa de dB usada na normalização -> uint8 [0, 255]
DB_MIN = -120.0
DB_MAX = 0.0

NOME_ARQUIVO_JANELAS = 'janelas.npz'
NOME_ARQUIVO_SAIDA = 'caracteristicas.npz'


def _carregar_janelas(diretorio_soundscape: Path, tipo: str) -> list:
    """
        Carrega as janelas de um tipo (janelas/<tipo>/janelas.npz),
        ordenadas numericamente (janela_0, janela_1, ...).
    """
    npz = np.load(diretorio_soundscape / 'janelas' / tipo / NOME_ARQUIVO_JANELAS)

    chaves = sorted(
        [k for k in npz.files if k.startswith('janela_')],
        key=lambda k: int(k.split('_')[-1])
    )

    return [npz[k] for k in chaves]


def _para_uint8(janela: np.ndarray) -> np.ndarray:
    """
        Converte a janela para uint8 [0, 255].
        Janelas float (dB) usam a faixa fixa [DB_MIN, DB_MAX];
        janelas já uint8 (máscara) são retornadas como estão.
    """
    if janela.dtype == np.uint8:
        return janela

    normalizada = (janela - DB_MIN) / (DB_MAX - DB_MIN) * 255.0
    return np.uint8(np.clip(normalizada, 0, 255))


def _caracteristicas_janela(imagem_uint8: np.ndarray) -> np.ndarray:
    """
        Vetor de características de uma janela: [GLCM, LBP, Gabor].
    """
    return np.concatenate([
        glcm.extrair_glcm(imagem_uint8),
        lbp.extrair_lbp(imagem_uint8),
        gabor.extrair_gabor(imagem_uint8),
    ])


def _limites_blocos() -> list:
    """
        Blocos de colunas de cada descritor no vetor da janela:
        [(nome, inicio, fim), ...].
    """
    n_glcm = len(glcm.nome_colunas_glcm())
    n_lbp = lbp.PONTOS + 2
    n_gabor = len(gabor.nome_colunas_gabor())

    return [
        ('glcm', 0, n_glcm),
        ('lbp', n_glcm, n_glcm + n_lbp),
        ('gabor', n_glcm + n_lbp, n_glcm + n_lbp + n_gabor),
    ]


def resumo_descritores() -> str:
    """
        Texto informativo com o tamanho do vetor de características e os
        descritores ativos (na ordem dos blocos), ex.: "1416 (glcm + lbp + gabor)".
    """
    blocos = _limites_blocos()
    tamanho = len(nomes_colunas())
    descritores = " + ".join(nome for nome, _, _ in blocos)
    return f"Vetor de características: {tamanho} ({descritores})"


def extrair_vetor_de_janelas(janelas_por_tipo: dict) -> np.ndarray:
    """
        Extrai o vetor final de características a partir das janelas em memória.

        janelas_por_tipo: dict com chaves em TIPOS, cada uma contendo a lista
        de N_JANELAS janelas (np.ndarray float dB ou uint8).

        Para cada tipo monta a matriz (janelas x características), agrega por
        bloco em max/media/desvio e concatena os tipos -> (len(TIPOS) * por_tipo,).
    """
    blocos = _limites_blocos()

    vetores_por_tipo = []

    for tipo in TIPOS:
        janelas = janelas_por_tipo[tipo]
        janelas_uint8 = [_para_uint8(janela) for janela in janelas]

        matriz_glcm_lbp = np.array([
            np.concatenate([glcm.extrair_glcm(janela), lbp.extrair_lbp(janela)])
            for janela in janelas_uint8
        ])

        matriz_gabor = gabor.extrair_gabor_lote(janelas_uint8)

        matriz = np.concatenate([matriz_glcm_lbp, matriz_gabor], axis=1)

        vetores_por_tipo.append(agregacao.agregar(matriz, blocos))

    return np.concatenate(vetores_por_tipo).astype(np.float32)


def extrair_vetor_audio(diretorio_soundscape) -> np.ndarray:
    """
        Extrai o vetor final de características de um áudio já processado em
        disco (estrutura do pipeline_lote): janelas/<tipo>/janelas.npz.

        Carrega as janelas dos 4 tipos e delega para extrair_vetor_de_janelas.
    """
    diretorio_soundscape = Path(diretorio_soundscape)

    janelas_por_tipo = {
        tipo: _carregar_janelas(diretorio_soundscape, tipo)
        for tipo in TIPOS
    }

    return extrair_vetor_de_janelas(janelas_por_tipo)


def extrair_vetor_de_audio(caminho_audio) -> np.ndarray:
    """
        Executa o pipeline completo de um áudio até o vetor de características:
        carregar -> padronizar 40s -> espectrogramas -> janelas -> máscara -> extração.
    """
    import librosa

    audio, _ = librosa.load(caminho_audio, sr=helpers.SR_PADRAO)
    audio_padronizado = helpers._padronizar_tempo_audio(audio)

    mel_db, _, _, matriz = espectrograma_gen.gerar_espectrogramas(audio_padronizado)

    janelas_por_tipo, _ = segmentacao.segmentar_janelas_np(matriz)

    mascara = segmentacao._gerar_mascara_binaria(mel_db)
    recortes_mascara, _ = segmentacao.recortar_mascara(mascara)

    dados_janelas = {
        'mel': janelas_por_tipo['mel'],
        'harmonic': janelas_por_tipo['harmonic'],
        'percussive': janelas_por_tipo['percussive'],
        'mascara': recortes_mascara,
    }

    return extrair_vetor_de_janelas(dados_janelas)


def nomes_colunas() -> list:
    """
        Nomes das colunas do vetor final, na mesma ordem:
        <tipo>_<descritor>..._<estatistica>.
    """
    blocos = _limites_blocos()
    nomes_descritores = {
        'glcm': glcm.nome_colunas_glcm(),
        'lbp': lbp.nome_colunas_lbp(),
        'gabor': gabor.nome_colunas_gabor(),
    }

    nomes = []

    for tipo in TIPOS:
        for nome_bloco, inicio, fim in blocos:
            for estatistica in agregacao.ESTATISTICAS:
                for nome_feat in nomes_descritores[nome_bloco]:
                    nomes.append(f'{tipo}_{nome_feat}_{estatistica}')

    return nomes


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding='utf-8')

    raiz = Path(PATH_SAIDA_RUIDO_SOUNDSCAPE)

    if len(sys.argv) > 1:
        alvo = Path(sys.argv[1])
    else:
        pastas = sorted(p for p in raiz.iterdir() if p.is_dir())
        if not pastas:
            raise FileNotFoundError(f"Nenhum soundscape processado em {raiz}. "
                                    f"Rode o pipeline_lote.py primeiro.")
        alvo = pastas[0]

    print(f"Extraindo características de: {alvo}")

    vetor = extrair_vetor_audio(alvo)
    nomes = nomes_colunas()

    n_por_tipo = len(vetor) // len(TIPOS)

    print(f"Vetor final: shape={vetor.shape} | dtype={vetor.dtype}")
    print(f"NaN no vetor: {np.isnan(vetor).sum()}")
    for tipo in TIPOS:
        inicio = TIPOS.index(tipo) * n_por_tipo
        print(f"  {tipo:<12} cols {inicio}-{inicio + n_por_tipo - 1} ({n_por_tipo} features)")

    np.savez_compressed(
        alvo / NOME_ARQUIVO_SAIDA,
        vetor=vetor,
        nomes=np.array(nomes),
    )
    print(f"Salvo em {alvo / NOME_ARQUIVO_SAIDA}")
