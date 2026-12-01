"""Checa o ambiente antes de gastar GPU na VPS.

    python -m lider_comp.verificar_ambiente            # caminhos, dados, pacotes, GPU, disco
    python -m lider_comp.verificar_ambiente --vram     # + forward/backward com batch 64 de cada backbone

Nada é escrito; cada linha diz OK / AVISO / ERRO.
"""
import argparse
import importlib
import shutil
import sys

from . import config as C

ok_geral = True


def linha(estado, msg):
    global ok_geral
    ok_geral &= estado != 'ERRO'
    print(f'[{estado:5}] {msg}', flush=True)


def pacotes():
    for nome in ['numpy', 'pandas', 'scipy', 'sklearn', 'soundfile', 'librosa', 'tqdm', 'torch', 'timm']:
        try:
            m = importlib.import_module(nome)
            linha('OK', f'{nome} {getattr(m, "__version__", "")}')
        except ImportError:
            linha('ERRO', f'{nome} não instalado (pip install -r lider_comp/requirements.txt)')


def caminhos():
    linha('OK' if C.DATASET.exists() else 'ERRO', f'dataset: {C.DATASET}')
    for nome, p in [('train.csv', C.TRAIN_CSV), ('taxonomy.csv', C.TAXONOMY_CSV),
                    ('train_soundscapes_labels.csv', C.LSS_CSV), ('sample_submission.csv', C.SAMPLE_SUB)]:
        linha('OK' if p.exists() else 'ERRO',
              f'{nome}: {p}' + ('' if p.exists() else ' (defina TCC_METADADOS_PATH)'))
    pastas = sorted(C.TRAIN_AUDIO.glob('*')) if C.TRAIN_AUDIO.exists() else []
    n_audio = sum(1 for _ in C.TRAIN_AUDIO.rglob('*.ogg')) if pastas else 0
    linha('OK' if len(pastas) == 206 and n_audio == 35549 else 'AVISO',
          f'train_audio: {len(pastas)} pastas, {n_audio} .ogg (esperado 206 / 35549)')
    n_ss = len(list(C.TRAIN_SOUNDSCAPES.glob('*.ogg'))) if C.TRAIN_SOUNDSCAPES.exists() else 0
    linha('OK' if n_ss == 10658 else ('ERRO' if n_ss == 0 else 'AVISO'),
          f'train_soundscapes: {n_ss} .ogg (esperado 10658)')
    try:
        from . import dados
        linha('OK', f'classes: {len(dados.classes())}; LSS: {len(dados.lss())} janelas; '
                    f'USS: {len(dados.uss())} arquivos')
    except Exception as e:  # noqa: BLE001
        linha('ERRO', f'leitura dos metadados: {e}')
    for nome in ['site22', 'greedy']:
        p = C.DIVISOES / f'{nome}.csv'
        linha('OK' if p.exists() else 'AVISO', f'divisão {nome}: ' + ('ok' if p.exists() else 'rode python -m lider_comp.divisoes'))
    for fonte in ['focal', 'lss', 'uss']:
        p = C.CACHE / 'perch' / f'{fonte}.npz'
        linha('OK' if p.exists() else 'AVISO', f'cache Perch {fonte}: ' + ('ok' if p.exists() else 'ainda não extraído'))


def recursos():
    livre = shutil.disk_usage(C.SAIDAS if C.SAIDAS.exists() else C.RAIZ).free / 2 ** 30
    linha('OK' if livre > 30 else 'AVISO', f'disco livre em {C.SAIDAS}: {livre:.0f} GB (recomendado > 30 GB)')
    linha('OK', f'CPUs: {__import__("os").cpu_count()} -> workers do DataLoader: {C.N_WORKERS}')
    import torch
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        linha('OK', f'GPU: {p.name}, {p.total_memory / 2 ** 30:.1f} GB; torch {torch.__version__}, CUDA {torch.version.cuda}')
    else:
        linha('ERRO', f'CUDA indisponível (torch {torch.__version__}); confira o build cu124')


def vram(batch):
    import torch
    from .modelo import BACKBONES, Modelo
    if not torch.cuda.is_available():
        linha('AVISO', 'sem GPU: teste de VRAM pulado')
        return
    total = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
    for nome in ['nfnet', 'regnety032', 'effv2s', 'effb3']:
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        try:
            m = Modelo(nome, 234, pretrained=False, drop_path=0.15).cuda().train()
            x = torch.randn(batch + 2, C.AMOSTRAS, device='cuda')
            with torch.autocast('cuda'):
                loss = m(x).float().logsumexp(1).mean()
            loss.backward()
            pico = torch.cuda.max_memory_allocated() / 2 ** 30
            estado = 'OK' if pico < 0.9 * total else 'AVISO'
            linha(estado, f'{nome} ({BACKBONES[nome][1]}): batch {batch}+2 usa {pico:.1f} GB'
                          + ('' if estado == 'OK' else ' -> use --batch 32 --acumular 2'))
        except torch.cuda.OutOfMemoryError:
            linha('AVISO', f'{nome}: sem memória com batch {batch} -> use --batch 32 --acumular 2')
        finally:
            m = x = loss = None  # noqa: F841


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--vram', action='store_true')
    ap.add_argument('--batch', type=int, default=C.SUPERVISIONADO['batch'])
    a = ap.parse_args()
    print(f'python {sys.version.split()[0]}')
    pacotes()
    caminhos()
    recursos()
    if a.vram:
        vram(a.batch)
    print('\nTudo certo.' if ok_geral else '\nHá ERROs acima: corrija antes de treinar.')
    sys.exit(0 if ok_geral else 1)


if __name__ == '__main__':
    main()
