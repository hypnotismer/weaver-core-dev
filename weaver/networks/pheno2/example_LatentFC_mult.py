"""Linear probe with a frozen pretrained FC and one shared learnable scale."""

import math
import os

import torch
from torch import nn

from utils.import_tools import import_module
from utils.logger import _logger

_base = import_module(
    os.path.join(os.path.dirname(__file__), 'example_LatentFC.py'),
    name='_latent_fc_base',
)


class SharedPositiveScale(nn.Module):
    """c = c0 * exp(a); c0 is the initial value and a is the only new parameter."""

    def __init__(self, c0):
        super().__init__()
        if not math.isfinite(c0) or c0 <= 0:
            raise ValueError('scale_init must be finite and positive')
        self.register_buffer('c0', torch.tensor(c0, dtype=torch.float32))
        self.a = nn.Parameter(torch.zeros((), dtype=torch.float32))

    def effective_scale(self):
        return self.c0 * self.a.exp()

    def forward(self, hidden):
        return hidden * self.effective_scale()


def get_model(data_config, **kwargs):
    c0 = float(kwargs.pop('scale_init', 29.081205368041992))
    if kwargs.get('head', 'dual') not in ('cls', 'aux'):
        raise ValueError('pl_mult supports head=cls or aux')
    kwargs['fc_params'] = [(512, 0.1)]
    model, model_info = _base.get_model(data_config, **kwargs)
    linear, activation, dropout = model.fc_layers[0]
    linear.requires_grad_(False)
    model.fc_layers[0] = nn.Sequential(
        linear, activation, SharedPositiveScale(c0), dropout,
    )
    _logger.info('LatentFCMult: frozen pretrained FC, scale c0=%s * exp(a), a=0', c0)
    return model, model_info


def get_train_fn(data_config, **kwargs):
    train = _base.get_train_fn(data_config, **kwargs)

    def train_with_scale(model, loss_func, opt, scheduler, train_loader, dev, epoch,
                         *, tb_helper=None, **options):
        result = train(model, loss_func, opt, scheduler, train_loader, dev, epoch,
                       tb_helper=tb_helper, **options)
        head = model.module if hasattr(model, 'module') else model
        with torch.no_grad():
            scale = head.fc_layers[0][2].effective_scale().item()
        _logger.info('Epoch #%d: hidden scale c=%.9g', epoch, scale)
        if tb_helper is not None:
            tb_helper.write_scalars([('HiddenScale/train (epoch)', scale, epoch)])
        return result

    return train_with_scale


get_loss = _base.get_loss
get_evaluate_fn = _base.get_evaluate_fn
get_save_fn = _base.get_save_fn
