from pathlib import Path
import sys
import numpy as np
import cv2

CAMINHO_SRC = Path(__file__).resolve().parents[1]
if str(CAMINHO_SRC) not in sys.path:
    sys.path.insert(0, str(CAMINHO_SRC))

import pre_processamento.helpers as helpers

from dataset_path import PATH_SAIDA

# ============================ CONSTANTES ============================
N_JANELAS = 5
FRACAO_JANELA = 1 / 3
LIMIAR_MASCARA = 10

# Conteúdo do 4º tipo de janela ('mascara'):
#   'MASCARA' -> máscara binária (0/255).
#   'ROI'     -> máscara binária aplicada sobre o mel em cinza (0-255),
#                preservando as intensidades originais da região de interesse.
TIPO_MASCARA = 'ROI'

# Nome do 4º tipo nas colunas do vetor de características (segue TIPO_MASCARA):
#   'ROI' -> 'roi'; 'MASCARA' -> 'mascara'.
NOME_TIPO_MASCARA = 'roi' if TIPO_MASCARA == 'ROI' else 'mascara'

# Controle de exibição
MOSTRAR_IMAGEM = True

# Recorte e salvamento das janelas
SALVAR_JANELAS = True
NOME_BASE_JANELA = 'janela'


def _normalizar_para_uint8(imagem_float: np.ndarray) -> np.ndarray:
    minimo = np.min(imagem_float)
    maximo = np.max(imagem_float)

    if maximo - minimo == 0:
        return np.zeros(imagem_float.shape, dtype=np.uint8)

    normalizada = (imagem_float - minimo) / (maximo - minimo) * 255.0
    return np.uint8(normalizada)


def _gerar_mascara_binaria(mel_db: np.ndarray) -> np.ndarray:
    img_uint8 = _normalizar_para_uint8(mel_db)
    return helpers._criar_mascara_binaria(img_uint8, LIMIAR_MASCARA)


def recortar_mascara(mascara: np.ndarray):
    largura = mascara.shape[1]
    janelas = _calcular_janelas_fixas(largura)
    colunas = np.array(janelas, dtype=np.int32).reshape(-1, 2)
    recortes = [mascara[:, esq:dir + 1].copy() for esq, dir in janelas]
    return recortes, colunas


def gerar_recortes_mascara(mel_db: np.ndarray) -> list:
    """
        Gera os recortes do 4º tipo conforme TIPO_MASCARA:
          'MASCARA' -> máscara binária (0/255);
          'ROI'     -> máscara aplicada sobre o mel em cinza (0-255),
                       preservando as intensidades originais.
    """
    img_uint8 = _normalizar_para_uint8(mel_db)
    mascara_binaria = helpers._criar_mascara_binaria(img_uint8, LIMIAR_MASCARA)

    if TIPO_MASCARA == 'ROI':
        imagem = cv2.bitwise_and(img_uint8, img_uint8, mask=mascara_binaria)
    else:
        imagem = mascara_binaria

    recortes, _ = recortar_mascara(imagem)
    return recortes


def _calcular_janelas_fixas(largura: int) -> list:
    """
        Calcula N_JANELAS janelas de largura = round(largura * FRACAO_JANELA),
        distribuídas uniformemente (sobreposição ~50% entre consecutivas),
        cobrindo [0, largura-1].
    """
    largura_janela = int(round(largura * FRACAO_JANELA))
    passo = (largura - largura_janela) // (N_JANELAS - 1)
    janelas = []

    for i in range(N_JANELAS):
        esquerda = i * passo
        direita = esquerda + largura_janela - 1
        if i == N_JANELAS - 1:
            direita = largura - 1
        janelas.append((esquerda, direita))

    return janelas


def segmentar_janelas_np(matriz_espectrogramas: np.ndarray):
    """
        Recorta N_JANELAS janelas fixas de cada canal da matriz de espectrogramas
        (shape H x W x 3: mel, harmonic, percussive) + composição 3 canais.

        Retorna (janelas_por_tipo, colunas):
        - janelas_por_tipo: dict com chaves 'mel', 'harmonic', 'percussive',
          'composicao' — cada uma contendo uma lista de N_JANELAS arrays;
        - colunas: np.ndarray (N_JANELAS, 2) com [coluna_esquerda, coluna_direita].
    """
    largura = matriz_espectrogramas.shape[1]
    janelas = _calcular_janelas_fixas(largura)
    colunas = np.array(janelas, dtype=np.int32).reshape(-1, 2)

    tipos = [('mel', 0), ('harmonic', 1), ('percussive', 2)]

    janelas_por_tipo = {}
    for nome, canal in tipos:
        janelas_por_tipo[nome] = [
            matriz_espectrogramas[:, esq:dir + 1, canal].copy()
            for esq, dir in janelas
        ]

    janelas_por_tipo['composicao'] = [
        matriz_espectrogramas[:, esq:dir + 1, :].copy()
        for esq, dir in janelas
    ]

    return janelas_por_tipo, colunas


def _marcar_janelas(imagem: np.ndarray, janelas: list) -> np.ndarray:
    """
        Desenha linhas verticais nas bordas de cada janela de recorte:
        verde = borda esquerda, vermelho = borda direita.
    """
    colorida = cv2.cvtColor(imagem, cv2.COLOR_GRAY2BGR)

    altura, largura = imagem.shape

    for esquerda, direita in janelas:
        cv2.line(colorida, (esquerda, 0), (esquerda, altura - 1), (0, 255, 0), 2)
        cv2.line(colorida, (direita, 0), (direita, altura - 1), (0, 0, 255), 2)

    return colorida


def recortar_e_salvar_janelas(imagem_filtrada_cinza: np.ndarray, janelas: list, diretorio: Path = None) -> list:
    """
        Recorta cada janela da imagem colorida filtrada (convertida para cinza),
        sobrescrevendo o diretório anterior, e salva como janela_{i}.png.

        Retorna a lista de caminhos salvos.
    """
    if diretorio is None:
        diretorio = Path(PATH_SAIDA) / 'janelas'

    diretorio = helpers._limpar_e_garantir_diretorio(diretorio)

    caminhos = []

    for i, (esquerda, direita) in enumerate(janelas):
        recorte = imagem_filtrada_cinza[:, esquerda:direita + 1].copy()

        caminho = diretorio / f"{NOME_BASE_JANELA}_{i}.png"
        cv2.imwrite(str(caminho), recorte)

        caminhos.append(caminho)

    return caminhos


def recortar_e_salvar_janelas_coloridas(imagem_colorida: np.ndarray, janelas: list, diretorio: Path) -> list:
    """
        Recorta janelas de uma imagem 3-canais (H x W x 3) e salva como PNGs coloridos.
        Retorna a lista de caminhos salvos.
    """
    diretorio = helpers._limpar_e_garantir_diretorio(diretorio)

    caminhos = []

    for i, (esquerda, direita) in enumerate(janelas):
        recorte = imagem_colorida[:, esquerda:direita + 1, :].copy()

        caminho = diretorio / f"{NOME_BASE_JANELA}_{i}.png"
        cv2.imwrite(str(caminho), cv2.cvtColor(recorte, cv2.COLOR_RGB2BGR))

        caminhos.append(caminho)

    return caminhos


def salvar_mascara(recortes: list, diretorio: Path, limpar: bool = False) -> list:
    """
        Salva recortes da máscara (uint8 0/255) como janelas.npz + PNGs.
        Se limpar=True, limpa o diretório antes (uso do demo).
        Retorna lista de caminhos salvos.
    """
    if limpar:
        diretorio = helpers._limpar_e_garantir_diretorio(diretorio)
    else:
        diretorio.mkdir(parents=True, exist_ok=True)

    dados = {f'janela_{i}': recorte for i, recorte in enumerate(recortes)}
    np.savez_compressed(diretorio / 'janelas.npz', **dados)

    caminhos = [diretorio / 'janelas.npz']
    for i, recorte in enumerate(recortes):
        caminho = diretorio / f"{NOME_BASE_JANELA}_{i}.png"
        cv2.imwrite(str(caminho), recorte)
        caminhos.append(caminho)

    return caminhos


def executar_segmentacao(caminho_saida=PATH_SAIDA):
    """
        Orquestra o fluxo de segmentação do demo:
        carrega os 3 espectrogramas (PNG), calcula janelas fixas,
        salva recortes em pastas por tipo (mel/harmonic/percussive/composicao)
        e marca bordas no mel.

        Retorna (imagem_marcada, caminhos_salvos, imagem_mel, janelas).
    """
    caminho_saida = Path(caminho_saida)
    diretorio_janelas = caminho_saida / 'janelas'

    arquivos = {
        'mel': 'mel_spectrograma.png',
        'harmonic': 'harmonic_mel_spec.png',
        'percussive': 'percussive_mel_spec.png',
    }

    imagens = {}
    for tipo, arquivo in arquivos.items():
        caminho = caminho_saida / arquivo
        print(f"Carregando {caminho}...")
        imagens[tipo] = helpers._carregar_imagem_cinza(caminho)

    janelas = _calcular_janelas_fixas(imagens['mel'].shape[1])

    print(f"Total de janelas fixas: {len(janelas)}")
    for i, (esquerda, direita) in enumerate(janelas):
        print(f"  Janela {i + 1}: colunas {esquerda} a {direita}")

    caminhos_salvos = []

    if SALVAR_JANELAS:
        for tipo, imagem in imagens.items():
            destino = diretorio_janelas / tipo
            print(f"Salvando {len(janelas)} janelas em {destino}...")
            caminhos_salvos += recortar_e_salvar_janelas(imagem, janelas, diretorio=destino)

        composicao = np.stack([imagens['mel'], imagens['harmonic'], imagens['percussive']], axis=-1)
        destino_comp = diretorio_janelas / 'composicao'
        print(f"Salvando {len(janelas)} janelas composição em {destino_comp}...")
        caminhos_salvos += recortar_e_salvar_janelas_coloridas(composicao, janelas, diretorio=destino_comp)

        mascara = helpers._criar_mascara_binaria(imagens['mel'], LIMIAR_MASCARA)
        recortes_mascara, _ = recortar_mascara(mascara)
        destino_masc = diretorio_janelas / 'mascara'
        print(f"Salvando máscara em {destino_masc} (npz + png)...")
        caminhos_salvos += salvar_mascara(recortes_mascara, destino_masc, limpar=True)

    print("Marcando janelas de recorte na imagem mel...")
    imagem_marcada = _marcar_janelas(imagens['mel'], janelas)

    return imagem_marcada, caminhos_salvos, imagens['mel'], janelas


def _exibir_mosaico_janelas(imagem_filtrada_cinza: np.ndarray, janelas: list, colunas: int = 4, largura_mini: int = 160, altura_mini: int = 100):
    """
        Monta um mosaico com todas as janelas recortadas em um único quadro
        e exibe via helpers._exibir_imagem.
    """
    if not janelas:
        print("Nenhuma janela para exibir no mosaico.")
        return

    recortes = [imagem_filtrada_cinza[:, esquerda:direita + 1].copy() for esquerda, direita in janelas]

    linhas = int(np.ceil(len(recortes) / colunas))
    mosaico = np.zeros((linhas * altura_mini, colunas * largura_mini, 3), dtype=np.uint8)

    for i, recorte in enumerate(recortes):
        mini = cv2.resize(recorte, (largura_mini, altura_mini))
        colorida = cv2.cvtColor(mini, cv2.COLOR_GRAY2BGR)

        linha = (i // colunas) * altura_mini
        coluna = (i % colunas) * largura_mini

        mosaico[linha:linha + altura_mini, coluna:coluna + largura_mini] = colorida

    helpers._exibir_imagem(mosaico, "Mosaico das Janelas")


def exibir_resultado_segmentacao(imagem_marcada: np.ndarray, imagem_filtrada_cinza: np.ndarray, janelas: list):
    """
        Exibe o resultado da segmentação em quadros:
        imagem marcada com as bordas e mosaico das janelas em quadro único.
    """
    if MOSTRAR_IMAGEM:
        helpers._exibir_imagem(imagem_marcada, "Janelas de Recorte")

    _exibir_mosaico_janelas(imagem_filtrada_cinza, janelas)


if __name__ == "__main__":
    imagem_marcada, _, imagem_mel, janelas = executar_segmentacao()

    exibir_resultado_segmentacao(imagem_marcada, imagem_mel, janelas)