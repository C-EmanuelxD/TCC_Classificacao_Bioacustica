"""Gera as imagens da apresentação da defesa a partir dos áudios reais da base.

Uso (da raiz D:\\TCC_inovado), com o Python do .venv_controle (librosa, matplotlib, PIL, cv2):
    .venv_controle/Scripts/python.exe apresentacao/gerar_imagens.py

Saídas em apresentacao/imagens/:
    capa_faixa.jpg      paisagem sonora de 60 s (S19), mapa de cores verde, para capa e divisórias
    tira_60s.jpg        a mesma paisagem sonora em magma (slide do monitoramento acústico)
    campo_5s.jpg        trecho de campo de 5 s (S19, 45 a 50 s), mel da 2ª fase (128 x 384)
    focal_5s.jpg        trecho de 5 s de uma gravação focal, mesmo mel
    onda_focal.png      forma de onda do mesmo trecho focal
    fase1_*.png         visões da 1ª fase (mel, percussiva, harmônica e ROI) em 40 s
    dados_slides.json   contagens por espécie (corte de 20) e metadados dos trechos usados
"""
import json
import sys
from pathlib import Path

import cv2
import librosa
import numpy as np
import pandas as pd
import soundfile as sf
from matplotlib import colormaps
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

sys.stdout.reconfigure(encoding='utf-8')

RAIZ = Path(__file__).resolve().parent.parent
DS = RAIZ / 'dataset'
SAIDA = Path(__file__).resolve().parent / 'imagens'
SR = 32000

# 2ª fase: mesmo frontend do vencedor (Final/lider_comp/config.py e audio.FrontendMel)
N_FFT, HOP_E2, MELS_E2, TOP_DB_E2 = 2048, 417, 128, 80.0

PAISAGEM = DS / 'train_soundscapes' / 'BC2026_Train_0063_S19_20241214_190000.ogg'
TRECHO_CAMPO = (45, 50)          # 10 classes rotuladas nesse trecho
FOCAL = DS / 'train_audio' / 'rufnig1' / 'XC141508.ogg'   # Antrostomus rufus, rating 5, Xeno-canto

VERDE = LinearSegmentedColormap.from_list(
    'pantanal', ['#0F2A24', '#123a31', '#17614c', '#1BAF7A', '#8fe0bd', '#e9fbf2'])
MAGMA = colormaps['magma']


def ler(caminho, ini=None, fim=None):
    x, sr = sf.read(str(caminho), dtype='float32', always_2d=True)
    x = x.mean(axis=1)
    if sr != SR:
        x = librosa.resample(x, orig_sr=sr, target_sr=SR)
    if ini is not None:
        x = x[int(ini * SR):int(fim * SR)]
    return x


def mel_db(x, hop, n_mels, top_db, power=1.0):
    """Mel de magnitude em dB, como o FrontendMel (0 a 16 kHz, faixa dinâmica top_db)."""
    s = np.abs(librosa.stft(x, n_fft=N_FFT, hop_length=hop, center=True)) ** power
    fb = librosa.filters.mel(sr=SR, n_fft=N_FFT, n_mels=n_mels, fmin=0, fmax=16000)
    m = np.maximum(fb @ s, 1e-10)
    d = (20 if power == 1 else 10) * np.log10(m)
    return np.maximum(d, d.max() - top_db)


def salvar(matriz, nome, largura, altura, cmap, faixa=None, gama=1.0):
    """Normaliza, aplica o mapa de cores, põe as frequências baixas embaixo e redimensiona."""
    lo, hi = faixa if faixa else (matriz.min(), matriz.max())
    z = np.clip((matriz - lo) / (hi - lo + 1e-9), 0, 1) ** gama
    rgb = (cmap(z[::-1])[..., :3] * 255).astype(np.uint8)
    img = Image.fromarray(rgb).resize((largura, altura), Image.BICUBIC)
    if nome.endswith('.jpg'):
        img.save(SAIDA / nome, quality=90, subsampling=0, optimize=True)
    else:
        img.save(SAIDA / nome, optimize=True)
    print('ok', nome, matriz.shape)


def onda(x, nome, largura=1800, altura=300, cor=(42, 120, 214)):
    """Forma de onda em envoltória (mín./máx. por coluna), fundo branco."""
    img = np.full((altura, largura, 3), 255, np.uint8)
    blocos = np.array_split(x / (np.abs(x).max() + 1e-9), largura)
    meio = altura / 2
    for i, b in enumerate(blocos):
        y0 = int(meio - b.max() * meio * 0.92)
        y1 = int(meio - b.min() * meio * 0.92)
        img[max(0, y0):min(altura, y1 + 1), i] = cor
    Image.fromarray(img).save(SAIDA / nome, optimize=True)
    print('ok', nome)


def melhor_trecho(x, dur=5.0):
    """Trecho de 5 s com maior energia média (passo de 0,5 s)."""
    n = int(dur * SR)
    passos = range(0, max(1, len(x) - n), SR // 2)
    energia = [np.mean(x[i:i + n] ** 2) for i in passos]
    i = list(passos)[int(np.argmax(energia))]
    return x[i:i + n], i / SR


def fase1(x_focal):
    """Visões da 1ª fase com o código original (Final/codigo/src/pre_processamento)."""
    sys.path.insert(0, str(RAIZ / 'Final' / 'codigo' / 'src'))
    import os
    os.environ.setdefault('TCC_DATASET_PATH', str(DS))
    from pre_processamento import helpers
    from pre_processamento.espectrograma_gen import gerar_espectrogramas
    audio = helpers._padronizar_tempo_audio(x_focal.astype(np.float32))
    mel, harm, perc, _ = gerar_espectrogramas(audio)
    print('fase 1: matriz', mel.shape)
    # ROI: mesmas operações de remocao_ruido_img.remover_fundo_mediana e remover_ruido_vertical
    cinza = np.uint8(np.clip((mel + 120) / 120 * 255, 0, 255))
    f = np.float32(cinza)
    f = np.maximum(f - np.median(f, axis=1, keepdims=True), 0)
    f = np.maximum(f - np.median(f, axis=0, keepdims=True), 0)
    roi = np.uint8(f)
    _, roi = cv2.threshold(roi, 10, 255, cv2.THRESH_TOZERO)
    fundo_v = cv2.morphologyEx(roi, cv2.MORPH_OPEN, np.ones((60, 1), np.uint8))
    roi = cv2.subtract(roi, fundo_v)
    _, roi = cv2.threshold(roi, 20, 255, cv2.THRESH_TOZERO)
    mascara = roi > 0
    mel_roi = np.where(mascara, mel, -120.0)
    for m, nome in ((mel, 'fase1_mel.jpg'), (perc, 'fase1_perc.jpg'),
                    (harm, 'fase1_harm.jpg'), (mel_roi, 'fase1_roi.jpg')):
        salvar(m, nome, 2000, 420, MAGMA, faixa=(-120, 0))
    return mel.shape


def contagens():
    t = pd.read_csv(DS / 'train.csv')
    vc = t.primary_label.astype(str).value_counts()
    k = vc[vc >= 20].sort_values(ascending=False)
    cls = t.drop_duplicates('primary_label').set_index(t.drop_duplicates('primary_label').primary_label.astype(str))['class_name']
    return {
        'contagens': [int(v) for v in k.values],
        'grupos': [cls[i] for i in k.index],
        'n_classes': int(len(k)), 'n_amostras': int(k.sum()),
        'min': int(k.min()), 'max': int(k.max()), 'mediana': float(k.median()),
    }


def main():
    SAIDA.mkdir(exist_ok=True)
    # paisagem sonora inteira: faixa decorativa (mais resolução que o frontend) e tira em magma
    p = ler(PAISAGEM)
    d = mel_db(p, hop=320, n_mels=160, top_db=80.0)
    salvar(d, 'capa_faixa.jpg', 4000, 760, VERDE, gama=1.25)
    salvar(d, 'tira_60s.jpg', 3600, 560, MAGMA)
    # trecho de campo e trecho focal, exatamente no mel da 2ª fase (128 x 384)
    c = ler(PAISAGEM, *TRECHO_CAMPO)
    salvar(mel_db(c / (np.abs(c).max() + 1e-8), HOP_E2, MELS_E2, TOP_DB_E2), 'campo_5s.jpg', 1600, 640, MAGMA)
    xf = ler(FOCAL)
    trecho, ini = melhor_trecho(xf)
    salvar(mel_db(trecho / (np.abs(trecho).max() + 1e-8), HOP_E2, MELS_E2, TOP_DB_E2), 'focal_5s.jpg', 1600, 640, MAGMA)
    onda(trecho, 'onda_focal.png')
    forma = fase1(xf)

    tx = pd.read_csv(DS / 'taxonomy.csv')
    tx['primary_label'] = tx.primary_label.astype(str)
    lab = pd.read_csv(DS / 'train_soundscapes_labels.csv').drop_duplicates()
    linha = lab[(lab.filename == PAISAGEM.name) & (lab.start == '00:00:45')].iloc[0]
    ids = linha.primary_label.split(';')
    especies = tx.set_index('primary_label').loc[ids][['scientific_name', 'class_name']].reset_index()
    dados = contagens()
    dados.update({
        'paisagem': PAISAGEM.name, 'trecho_campo': TRECHO_CAMPO,
        'especies_trecho': especies.to_dict(orient='records'),
        'focal': str(FOCAL.relative_to(DS)), 'focal_inicio_s': ini,
        'focal_duracao_s': round(len(xf) / SR, 1), 'fase1_forma': list(forma),
        'paisagem_duracao_s': round(len(p) / SR, 1),
    })
    (SAIDA / 'dados_slides.json').write_text(json.dumps(dados, ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps({k: v for k, v in dados.items() if k not in ('contagens', 'grupos')}, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
