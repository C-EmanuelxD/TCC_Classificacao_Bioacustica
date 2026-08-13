import sys
import os
import librosa
import numpy as np

pasta_atual = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(pasta_atual, "src"))

import pre_processamento.espectrograma_gen as spec
import pre_processamento.remocao_ruido_img as ruido
import pre_processamento.helpers as helper_pre
from dataset_path import DS_AUDIOS_TESTE

if __name__ == "__main__":
    try:
        print("Carregando áudio teste pela biblioteca librosa")

        audio_teste1 = DS_AUDIOS_TESTE.get('23158', {})['iNat1261183']
        print(audio_teste1)
        audio, _ = librosa.load(audio_teste1, sr=32000)
        print(audio)

        print("Padronizando tempo...")
        audio_padronizado = helper_pre._padronizar_tempo_audio(audio)

        duracao_segundos = librosa.get_duration(y=audio_padronizado, sr=32000)
        print(f"Audio padronizado com {duracao_segundos} segundos.")

        print("Gerando e salvando espectrogramas...")

        mel_spec, harmonica_spec, percussiva_spec, _ = spec.criar_espectrogramas(audio_padronizado)

        print("Removendo ruido da imagem...")

        img = ruido.remover_fundo_mediana()

        ruido.aplicar_mascara_colorida_bitwise(img)

    except Exception as e:
        raise RuntimeError(
            f"Erro ao executar as operações (Carregamento de áudio / Padronização / Espectrograma): {e}"
        ) from e




