import os

import torch

from utils.import_tools import import_module
from utils.logger import _logger

_body = import_module(
    os.path.join(os.path.dirname(__file__), 'example_SophonSharedBody.py'),
    name='_sophon_shared_body',
)


class LatentFC(torch.nn.Module):
    """Downstream FC on frozen latents. Same stack as the Sophon ffn_layers.

    Both columns are loaded. ``head`` chooses the FC input:

    - cls:  latent_cls (128). clsblock, and official Sophon.
    - aux:  latent_aux (128). auxblock. ``*_state_re.pt`` renames this head
      to cls_blocks; the export keeps the name latent_aux.
    - dual: concat(latent_cls, latent_aux) (256).
    """

    def __init__(self, input_dim, num_classes, fc_params, eval_kw, head):
        super().__init__()
        self.head = head
        self.fc_layers = _body.ffn_layers(
            input_dim=input_dim, output_dim=num_classes, fc_params=fc_params, bias_last=True)
        self.eval_kw = eval_kw

    def forward(self, *inputs):
        # HEAD=cls loads only latent_cls. Official Sophon parquets have no latent_aux.
        if self.head == 'dual':
            if len(inputs) != 2:
                raise RuntimeError('dual head needs latent_cls and latent_aux')
            x = torch.cat([inputs[0], inputs[1]], dim=-1)
        elif self.head == 'aux':
            x = inputs[-1]
        elif self.head == 'cls':
            x = inputs[0]
        else:
            raise RuntimeError('head must be cls, aux or dual, got %s' % self.head)
        if x.ndim > 2:
            x = x.flatten(1)
        return _body.apply_sequential(self.fc_layers, x)


def get_model(data_config, **kwargs):
    for key in ('use_amp', 'for_inference', 'freeze_mode', 'label_cls_nodes', 'label_stored'):
        kwargs.pop(key, None)
    eval_kw = kwargs.pop('eval_kw', {})
    num_classes = kwargs.pop('num_classes')
    fc_params = kwargs.pop('fc_params', [])
    latent_dim = int(kwargs.pop('latent_dim', 128))
    head = kwargs.pop('head', 'dual')
    if kwargs:
        raise RuntimeError('Unknown network options: %s' % sorted(kwargs))
    if head not in ('cls', 'aux', 'dual'):
        raise RuntimeError('head must be cls, aux or dual, got %s' % head)

    input_dim = latent_dim * (2 if head == 'dual' else 1)
    _logger.info('LatentFC head=%s input_dim=%d fc_params=%s', head, input_dim, fc_params)
    model = LatentFC(input_dim, num_classes, fc_params, eval_kw, head)
    model_info = {
        'input_names': list(data_config.input_names),
        'input_shapes': {k: (1, latent_dim) for k in data_config.input_names},
        'output_names': ['softmax'],
        'dynamic_axes': {**{k: {0: 'N'} for k in data_config.input_names}, 'softmax': {0: 'N'}},
    }
    return model, model_info


def get_loss(data_config, **kwargs):
    return _body.get_loss(data_config, **kwargs)


def get_train_fn(data_config, **kwargs):
    return _body.get_train_fn(data_config, **kwargs)


def get_evaluate_fn(data_config, **kwargs):
    return _body.get_evaluate_fn(data_config, **kwargs)


def get_save_fn(data_config, **kwargs):
    return _body.get_save_fn(data_config, **kwargs)
