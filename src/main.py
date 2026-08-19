import sys
import os
import random
import librosa
import numpy as np
import cv2
from pathlib import Path

pasta_atual = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(pasta_atual, "src"))

import pre_processamento.espectrograma_gen as spec
import pre_processamento.remocao_ruido_img as ruido
import pre_processamento.helpers as helper_pre
import pre_processamento.segmentacao as seg
import pre_processamento.gianna_segmentation as gianna
import pre_processamento.limpeza_janelas as limpeza
from dataset_path import DS_TRAIN_PATH

if __name__ == "__main__":
    try:
        print("Sorteando um áudio aleatório do dataset...")

        subpastas = [p for p in Path(DS_TRAIN_PATH).iterdir() if p.is_dir()]

        audios = []
        while not audios:
            subpasta = random.choice(subpastas)
            audios = list(subpasta.glob('*.ogg'))

        audio_sorteado = random.choice(audios)

        print(f"Subpasta sorteada: {subpasta.name}")
        print(f"Áudio sorteado: {audio_sorteado.name}")
        print(f"Caminho completo: {audio_sorteado}")

        audio, _ = librosa.load(str(audio_sorteado), sr=32000)
        print(audio)

        print("Padronizando tempo...")
        audio_padronizado = helper_pre._padronizar_tempo_audio(audio)

        duracao_segundos = librosa.get_duration(y=audio_padronizado, sr=32000)
        print(f"Audio padronizado com {duracao_segundos} segundos.")

        print("Gerando e salvando espectrogramas...")

        mel_spec, harmonica_spec, percussiva_spec, _ = spec.criar_espectrogramas(audio_padronizado)

        print("Removendo ruido da imagem...")

        img = ruido.remover_fundo_mediana()

        img_colorida_final = ruido.aplicar_mascara_colorida_bitwise(img)

        print("Obtendo a imagem original final cinza...")

        img_final_cinza = cv2.cvtColor(img_colorida_final, cv2.COLOR_BGR2GRAY)

        print("Calculando limiares globais de Giannakopoulos (histograma da imagem inteira)...")

        limite_energia, limite_centroide = gianna.calcular_limiares_globais(img_final_cinza)
        print(f"Limiar de energia: {limite_energia:.2f} | Limiar de centroide: {limite_centroide:.2f}")

        print("Segmentando a imagem em janelas...")

        somas, picos, janelas, _ = seg.segmentar_janelas(img_final_cinza)
        print(f"Total de picos/janelas encontrados: {len(janelas)}")

        janelas_img = seg.recortar_janelas(img_final_cinza, janelas)

        print(f"Salvando {len(janelas)} janelas em {seg.DIRETORIO_JANELAS}...")

        caminhos_salvos = seg.recortar_e_salvar_janelas(img_final_cinza, janelas)
        for caminho in caminhos_salvos:
            print(f"  Salvo: {caminho}")

        print("Classificando janelas (gate de Giannakopoulos + morfologia + energia)...")

        resultados, threshold_x = limpeza.classificar_janelas(janelas_img, limite_energia, limite_centroide)

        print(f"Threshold X ({limpeza.PERCENTUAL_ENERGIA * 100:.0f}% da energia máxima): {threshold_x:.0f}")
        print()
        print(f"{'Janela':<20} {'Energia':<12} {'Status':<18}")
        print("-" * 52)

        for nome, _, energia, status in resultados:
            print(f"{nome:<20} {energia:<12.0f} {status:<18}")

        mantidas = sum(1 for _, _, _, status in resultados if status == 'MANTIDA')
        removidas = len(resultados) - mantidas

        print()
        print(f"Total: {len(resultados)} janelas | Mantidas: {mantidas} | Removidas: {removidas}")

        print("Exibindo janelas classificadas na tela...")

        for i, (nome, imagem_limpa, energia, status) in enumerate(resultados):
            limpeza._exibir_janela_rotulada(imagem_limpa, f"Janela {i} - {nome}", status, energia, threshold_x)

        limpeza._exibir_visao_geral(resultados)

    except Exception as e:
        raise RuntimeError(
            f"Erro ao executar o pipeline (Carregamento de áudio / Padronização / Espectrograma / "
            f"Ruído / Segmentação / Classificação): {e}"
        ) from e