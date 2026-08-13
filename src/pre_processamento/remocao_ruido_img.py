from pathlib import Path
import scipy
import librosa
import numpy as np
import matplotlib.pyplot as plt
import random as rand
import soundfile as sf
import cv2

import pre_processamento.helpers as helpers

from dataset_path import PATH_SAIDA

def remover_ruido_vertical(img_final):

    TRESHOLD_CORTE = 20

    # imagem_cinza = cv2.imread(f'{PATH_SAIDA}/mel_spectrograma.png', cv2.IMREAD_GRAYSCALE)
    # if imagem_cinza is None:
    #     raise ValueError("Imagem não encontrada.")

    #kernel_horizontal = np.ones((20, 40), np.uint8)

    kernel_vertical = np.ones((60, 1), np.uint8)
    
                          
    #ruido_fundo_h = cv2.morphologyEx(imagem_cinza, cv2.MORPH_OPEN, kernel_horizontal)
    ruido_fundo_v = cv2.morphologyEx(img_final, cv2.MORPH_OPEN, kernel_vertical)
    
    #ruido_total = cv2.add(ruido_fundo_h, ruido_fundo_v)

    img_limpa = cv2.subtract(img_final, ruido_fundo_v)

    _, img_final = cv2.threshold(img_limpa, TRESHOLD_CORTE, 255, cv2.THRESH_TOZERO)


    nome_janela_1 = 'Original'
    nome_janela_4 = 'Imagem Final Limpa'

    cv2.namedWindow(nome_janela_1, cv2.WINDOW_NORMAL)
    cv2.namedWindow(nome_janela_4, cv2.WINDOW_NORMAL)

    # 6.2 Definimos o tamanho desejado (Largura x Altura)
    # Ajuste esses valores conforme necessário para a sua tela
    largura = 800
    altura = 600

    # 6.3 Forçamos o redimensionamento de cada janela
    cv2.resizeWindow(nome_janela_1, largura, altura)
    cv2.resizeWindow(nome_janela_4, largura, altura)

    # 6.4 Por fim, mostramos as imagens dentro dessas janelas formatadas
    cv2.imshow(nome_janela_1, img_final)
    cv2.imshow(nome_janela_4, img_final)
    
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    cv2.destroyAllWindows()

    return img_final

def remover_fundo_mediana():
    imagem_cinza = cv2.imread(f'{PATH_SAIDA}/mel_spectrograma.png', cv2.IMREAD_GRAYSCALE)
    if imagem_cinza is None: return None

    img_float = np.float32(imagem_cinza)

    fundo_frequencia = np.median(img_float, axis=1, keepdims=True)

    img_sem_fundo_freq = img_float - fundo_frequencia
    img_sem_fundo_freq[img_sem_fundo_freq < 0] = 0

    fundo_tempo = np.median(img_sem_fundo_freq, axis=0, keepdims=True)

    img_limpa = img_sem_fundo_freq - fundo_tempo
    img_limpa[img_limpa < 0] = 0

    img_final = np.uint8(img_limpa)

    _, img_final = cv2.threshold(img_final, 10, 255, cv2.THRESH_TOZERO)

    nome_janela_1 = 'Original'
    nome_janela_4 = 'Imagem Final Limpa'

    cv2.namedWindow(nome_janela_1, cv2.WINDOW_NORMAL)
    cv2.namedWindow(nome_janela_4, cv2.WINDOW_NORMAL)


    largura = 800
    altura = 600


    cv2.resizeWindow(nome_janela_1, largura, altura)
    cv2.resizeWindow(nome_janela_4, largura, altura)


    cv2.imshow(nome_janela_1, imagem_cinza)
    cv2.imshow(nome_janela_4, img_final)
    
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    cv2.destroyAllWindows()

    img_final_sem_ruido = remover_ruido_vertical(img_final)

    return img_final_sem_ruido

def aplicar_mascara_colorida_bitwise(img_final_cinza):
    # 1. Carrega a imagem original COLORIDA
    img_colorida = cv2.imread(f'{PATH_SAIDA}/mel_spectrograma.png', cv2.IMREAD_COLOR)
    if img_colorida is None: 
        print("Erro: Imagem colorida não encontrada.")
        return None

    # 2. Verifica as resoluções
    altura_col, largura_col = img_colorida.shape[:2]
    altura_masc, largura_masc = img_final_cinza.shape

    print(f"Shape Colorida: {largura_col}x{altura_col}")
    print(f"Shape Máscara: {largura_masc}x{altura_masc}")

    # 3. Se os shapes forem diferentes, redimensiona a MÁSCARA
    if (altura_col, largura_col) != (altura_masc, largura_masc):
        print("Aviso: Resoluções diferentes. Redimensionando a máscara...")
        # INTER_NEAREST é o melhor para máscaras binárias, para não gerar cinzas nas bordas
        img_final_cinza = cv2.resize(img_final_cinza, (largura_col, altura_col), interpolation=cv2.INTER_NEAREST)

    # 4. Transforma em máscara binária estrita
    _, mascara_binaria = cv2.threshold(img_final_cinza, 0, 255, cv2.THRESH_BINARY)

    # 5. Aplica o 'AND' lógico
    img_colorida_limpa = cv2.bitwise_and(img_colorida, img_colorida, mask=mascara_binaria)

    kernel_dilatacao = np.ones((3, 3), np.uint8) # Um kernel pequeno 3x3
    mascara_binaria = cv2.dilate(mascara_binaria, kernel_dilatacao, iterations=1)

    img_colorida_limpa = cv2.bitwise_and(img_colorida, img_colorida, mask=mascara_binaria)

    # 6. Exibição
    cv2.namedWindow('Colorida Original', cv2.WINDOW_NORMAL)
    cv2.namedWindow('Máscara', cv2.WINDOW_NORMAL)
    cv2.namedWindow('Colorida Limpa', cv2.WINDOW_NORMAL)

    # Ajustando tamanho para visualização
    cv2.resizeWindow('Colorida Original', 800, 600)
    cv2.resizeWindow('Máscara', 800, 600)
    cv2.resizeWindow('Colorida Limpa', 800, 600)

    cv2.imshow('Colorida Original', img_colorida)
    cv2.imshow('Máscara', mascara_binaria)
    cv2.imshow('Colorida Limpa', img_colorida_limpa)
    
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    return img_colorida_limpa