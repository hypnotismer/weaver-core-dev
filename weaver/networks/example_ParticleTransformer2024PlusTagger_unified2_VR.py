"""GloParT with a continuous jet-radius input and the original hybrid loss."""

import copy
import os

import torch
from torch import nn

from utils.import_tools import import_module
from utils.logger import _logger

_baseline = import_module(os.path.join(os.path.dirname(__file__),
                                     'example_ParticleTransformer2024PlusTagger_unified2.py'), 'GloParTBaseVR')
get_loss = _baseline.get_loss
get_train_fn = _baseline.get_train_fn
get_evaluate_fn = _baseline.get_evaluate_fn


class ParticleTransformerTaggerWithRadius(nn.Module):
    def __init__(self, main, fc_params, num_nodes, num_cls_nodes, eval_kw):
        super().__init__()
        self.main = main
        self.num_nodes = num_nodes
        self.num_cls_nodes = num_cls_nodes
        self.eval_kw = eval_kw
        self.for_inference = main.part.for_inference
        dim = main.part.norm.normalized_shape[0] + 1
        layers = []
        for out_dim, drop in fc_params:
            layers.append(nn.Sequential(nn.Linear(dim, out_dim), nn.ReLU(), nn.Dropout(drop)))
            dim = out_dim
        layers.append(nn.Linear(dim, num_nodes))
        self.fc = nn.Sequential(*layers)

    def no_weight_decay(self):
        return {'main.' + name for name in self.main.no_weight_decay()}

    def forward(self, *args):
        if len(args) != 10:
            raise ValueError('VR GloParT expects nine particle inputs followed by jet_features (R)')
        embedding = self.main(*args[:9])
        radius = args[9].flatten(start_dim=1)
        with torch.autocast('cuda', enabled=self.main.use_amp):
            output = self.fc(torch.cat([embedding, radius], dim=1))
            if self.for_inference:
                cls, reg = output.split([self.num_cls_nodes, self.num_nodes - self.num_cls_nodes], dim=1)
                output = torch.cat([torch.softmax(cls, dim=1), reg], dim=1)
        return output


def get_model(data_config, **kwargs):
    names = ('cpf_features', 'cpf_vectors', 'cpf_mask', 'npf_features', 'npf_vectors', 'npf_mask',
             'sv_features', 'sv_vectors', 'sv_mask', 'jet_features')
    if tuple(data_config.input_names) != names or len(data_config.input_dicts['jet_features']) != 1:
        raise ValueError('VR YAML must contain the nine particle groups followed by one R feature')
    if kwargs.get('finetune_kw') is not None:
        raise ValueError('Use the VR hybrid training entrypoint without finetune_kw')
    num_cls = kwargs.pop('num_cls_nodes', data_config.options['labels']['num_classes'])
    reg_kw = kwargs.get('reg_kw', {})
    n_targets = len(data_config.label_names) - 1
    split = reg_kw.get('composed_split_reg')
    n_reg = n_targets + num_cls * sum(split) if split is not None else (
        n_targets * num_cls if reg_kw.get('split_reg', False) else n_targets)
    num_nodes = kwargs.pop('num_nodes', num_cls + n_reg)
    if num_cls != data_config.options['labels']['num_classes'] or num_nodes != num_cls + n_reg:
        raise ValueError('Output dimensions disagree with the YAML classes/regression layout')
    fc_params = kwargs.pop('fc_params', [(2048, 0.1)])
    eval_kw = dict(kwargs.get('eval_kw') or {})
    main, _ = _baseline.get_model(data_config, num_nodes=num_nodes, num_cls_nodes=num_cls,
                                 fc_params=None, **kwargs)
    model = ParticleTransformerTaggerWithRadius(main, fc_params, num_nodes, num_cls, eval_kw)
    _logger.info('VR GloParT: %d classification and %d regression outputs', num_cls, n_reg)
    info = {
        'input_names': list(names),
        'input_shapes': {k: (1,) + s[1:] for k, s in data_config.input_shapes.items()},
        'output_names': ['output'],
        'dynamic_axes': {k: {0: 'N', **({2: 'n_' + k.split('_')[0]} if k != 'jet_features' else {})}
                         for k in names},
    }
    info['dynamic_axes']['output'] = {0: 'N'}
    return model, info


def get_save_fn(data_config, **kwargs):
    def save(args, config, scores, labels, observers):
        # Keep the baseline score/regression writer and supply explicit node names.
        args = copy.copy(args)
        args.network_option = list(args.network_option)
        options = dict(args.network_option)
        names = config.options['labels']['class_names']
        if 'label_cls_nodes' not in options:
            args.network_option.append(('label_cls_nodes', repr(names)))
        if 'label_stored' not in options:
            args.network_option.append(('label_stored', repr(names)))
        return _baseline.save_hybrid(args, config, scores, labels, observers)
    return save
