"""Modelos: CNN com cabeça SED ou MLP, e o estudante da destilação.

Fase 1: backbone + projeção linear imitam o embedding do professor (cosseno).
Fase 2: a projeção sai (SED) ou continua ativa como perda auxiliar (MLP) [writeup].
"""
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config as C
from .audio import FrontendMel

# Backbones do ensemble final [writeup] e o perfil mel de cada um.
BACKBONES = {
    'regnety032': ('regnety_032.ra_in1k', '128x384'),
    'nfnet': ('eca_nfnet_l0.ra2_in1k', '128x384'),
    'effv2s': ('tf_efficientnetv2_s.in21k_ft_in1k', '160x512'),
    'effb3': ('tf_efficientnet_b3.ns_jft_in1k', '128x384'),
    'effb0': ('tf_efficientnet_b0.ns_jft_in1k', '128x384'),   # leve, para testes
}


def resolver(backbone, perfil=None):
    nome, perfil_padrao = BACKBONES.get(backbone, (backbone, C.PERFIL_PADRAO))
    return nome, perfil or perfil_padrao


def criar_backbone(backbone, pretrained=True, drop_path=0.0):
    nome, _ = resolver(backbone)
    return timm.create_model(nome, pretrained=pretrained, in_chans=1,
                             num_classes=0, global_pool='', drop_path_rate=drop_path)


def pool_global(f):
    """[B, C, F, T] -> [B, 2C] (média e máximo no tempo após média na frequência)."""
    x = f.mean(dim=2)
    return torch.cat([x.mean(-1), x.amax(-1)], dim=1)


class CabecaSED(nn.Module):
    """[B, C, F, T] -> (logits do clipe, logits de atenção por quadro, logits por quadro)."""

    def __init__(self, c, n_classes, p_drop=0.3):
        super().__init__()
        self.fc = nn.Sequential(nn.Dropout(p_drop), nn.Conv1d(c, c, 1), nn.ReLU(), nn.Dropout(p_drop))
        self.att = nn.Conv1d(c, n_classes, 1)
        self.cla = nn.Conv1d(c, n_classes, 1)

    def forward(self, f):
        x = f.mean(dim=2)
        x = F.max_pool1d(x, 3, 1, 1) + F.avg_pool1d(x, 3, 1, 1)
        x = self.fc(x)
        att, cla = torch.tanh(self.att(x)), self.cla(x)           # [B, K, T]
        clipe = (torch.softmax(att, dim=-1) * cla).sum(-1)
        return clipe, att, cla


class CabecaMLP(nn.Module):
    def __init__(self, c, n_classes, p_drop=0.3):
        super().__init__()
        self.mlp = nn.Sequential(nn.Dropout(p_drop), nn.Linear(2 * c, 1024), nn.GELU(),
                                 nn.Dropout(p_drop), nn.Linear(1024, n_classes))

    def forward(self, f):
        return self.mlp(pool_global(f))


class Modelo(nn.Module):
    """CNN do ensemble. `cabeca` = 'sed' | 'mlp'. Com `dim_professor`, mantém a projeção
    da destilação (usada pela cabeça MLP como perda auxiliar)."""

    def __init__(self, backbone, n_saida, cabeca='sed', perfil=None, pretrained=True,
                 drop_path=0.0, dim_professor=None):
        super().__init__()
        self.nome_backbone, self.tipo_cabeca = backbone, cabeca
        _, self.perfil = resolver(backbone, perfil)
        self.frontend = FrontendMel(self.perfil)
        self.backbone = criar_backbone(backbone, pretrained, drop_path)
        c = self.backbone.num_features
        self.cabeca = CabecaSED(c, n_saida) if cabeca == 'sed' else CabecaMLP(c, n_saida)
        self.proj = nn.Linear(2 * c, dim_professor) if dim_professor else None

    def forward(self, wave, com_emb=False):
        f = self.backbone(self.frontend(wave))
        logits = self.cabeca(f)[0] if self.tipo_cabeca == 'sed' else self.cabeca(f)
        if com_emb:
            return logits, (self.proj(pool_global(f)) if self.proj is not None else None)
        return logits

    def quadros(self, wave):
        """Só SED: (att, cla) por quadro, [B, K, T], para o delta TTA."""
        _, att, cla = self.cabeca(self.backbone(self.frontend(wave)))
        return att, cla


class EstudanteDestilacao(nn.Module):
    """Backbone + pooling global + projeção linear para a dimensão do professor."""

    def __init__(self, backbone, dim_professor, perfil=None, pretrained=True):
        super().__init__()
        self.nome_backbone = backbone
        _, self.perfil = resolver(backbone, perfil)
        self.frontend = FrontendMel(self.perfil)
        self.backbone = criar_backbone(backbone, pretrained)
        self.proj = nn.Linear(2 * self.backbone.num_features, dim_professor)

    def forward(self, wave):
        return self.proj(pool_global(self.backbone(self.frontend(wave))))


def perda_cosseno(estudante, professor):
    """[writeup] cosseno: converge mais rápido e melhor que MSE não normalizado."""
    return (1 - F.cosine_similarity(estudante.float(), professor.float(), dim=-1)).mean()


def carregar_destilado(modelo, caminho_ckpt):
    """Copia backbone (e projeção, se o modelo tiver uma) do checkpoint da destilação."""
    ck = torch.load(caminho_ckpt, map_location='cpu', weights_only=False)
    if ck.get('perfil') and ck['perfil'] != modelo.perfil:
        raise ValueError(f'perfil mel do checkpoint ({ck["perfil"]}) != do modelo ({modelo.perfil})')
    sd = ck['modelo']
    alvo = {k: v for k, v in sd.items() if k.startswith('backbone.')}
    if modelo.proj is not None:
        alvo.update({k: v for k, v in sd.items() if k.startswith('proj.')})
    faltando, _ = modelo.load_state_dict(alvo, strict=False)
    faltando = [k for k in faltando if k.startswith(('backbone.', 'proj.'))]
    print(f'destilado carregado de {caminho_ckpt}: {len(alvo)} tensores, {len(faltando)} faltando')


def salvar(modelo, caminho, **extra):
    caminho.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'modelo': modelo.state_dict(), 'backbone': modelo.nome_backbone,
                'perfil': modelo.perfil, 'cabeca': getattr(modelo, 'tipo_cabeca', None), **extra}, caminho)


def carregar_modelo(caminho, device='cpu'):
    """-> (modelo em eval, metadados do checkpoint)."""
    ck = torch.load(caminho, map_location='cpu', weights_only=False)
    sd = ck['modelo']
    dim = sd['proj.weight'].shape[0] if 'proj.weight' in sd else None
    m = Modelo(ck['backbone'], ck['n_saida'], ck['cabeca'], ck['perfil'], pretrained=False,
               dim_professor=dim)
    m.load_state_dict(sd)
    return m.to(device).eval(), ck
