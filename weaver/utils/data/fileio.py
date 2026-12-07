import math
import awkward as ak
import numpy as np
import numba as nb
import tqdm
import re
import traceback
from .tools import _concat
from ..logger import _logger


def _attach_source_entry_idx(table, start, requested_branches):
    """Add a missing ``entry_idx`` column with zero-based source-file row numbers.

    Only add the column when requested, and preserve an existing column.
    ``start`` is the row offset of the loaded slice in its source file;
    numbering is local to each file and is assigned before any selection.
    This changes the in-memory table only, not the file on disk.
    """
    if 'entry_idx' not in requested_branches or 'entry_idx' in ak.fields(table):
        return table
    n = len(table)
    idx0 = 0 if start is None else int(start)
    return ak.with_field(table, np.arange(idx0, idx0 + n, dtype=np.int64), 'entry_idx')


def _read_hdf5(filepath, branches, load_range=None):
    import tables
    tables.set_blosc_max_threads(4)
    with tables.open_file(filepath) as f:
        outputs = {k: getattr(f.root, k)[:] for k in branches}
    if load_range is None:
        load_range = (0, 1)
    start = math.trunc(load_range[0] * len(outputs[branches[0]]))
    stop = max(start + 1, math.trunc(load_range[1] * len(outputs[branches[0]])))
    for k, v in outputs.items():
        outputs[k] = v[start:stop]
    return ak.Array(outputs)


@nb.njit
def retreive_length(target, builder):
    for t in target:
        for i, e in enumerate(list(t)[::-1]):
            if e!=0:
                t_end = len(t) - i
                break
        builder.integer(t_end)
    return builder
@nb.njit
def construct_jagged(target, length, builder):
    for t, l in zip(target, length):
        builder.begin_list()
        for i, e in enumerate(t[:l]):
            builder.real(e)
        builder.end_list()
    return builder

def _read_root(filepath, branches, load_range=None, treename=None):
    '''
    specific_vars = {
        "'ggHH_kl_1_kt_1' in filepath": {'event_class': 0},
        "'ggHH_kl_0_kt_1' in filepath": {'event_class': 1},
        "'ggHH_kl_2p45_kt_1' in filepath": {'event_class': 2},
        "'ggHH_kl_5_kt_1' in filepath": {'event_class': 3},
    }
    specific_vars_included = {}
    '''
    '''
    # for training with v4 and v5
    specific_vars = {
        # keywords: variable list
        "'BulkGravitonToHHTo4QTau' not in filepath and 'Spin0ToTT_VariableMass_W' not in filepath": {
            'label_H_ss': 0.,
            'label_H_leptauehadtau': 0.,
            'label_H_leptaumhadtau': 0.,
            'label_H_hadtauhadtau': 0.,
        },
        "'GluGluToBulkGravitonToHHTo4B' in filepath": {
            'label_H_ww2qsame': 0.,
            'label_H_ww2qsep': 0.,
            'label_H_ww3q_0c': 0.,
            'label_H_ww3q_1c': 0.,
            'label_H_ww3q_2c': 0.,
            'label_H_ww4q_0c': 0.,
            'label_H_ww4q_1c': 0.,
            'label_H_ww4q_2c': 0.,
            'label_H_wwevqq_0c': 0.,
            'label_H_wwevqq_1c': 0.,
            'label_H_wwhadtauvqq_0c': 0.,
            'label_H_wwhadtauvqq_1c': 0.,
            'label_H_wwleptauevqq_0c': 0.,
            'label_H_wwleptauevqq_1c': 0.,
            'label_H_wwleptaumvqq_0c': 0.,
            'label_H_wwleptaumvqq_1c': 0.,
            'label_H_wwmvqq_0c': 0.,
            'label_H_wwmvqq_1c': 0.,
            'label_Top_bc': 0.,
            'label_Top_bcq': 0.,
            'label_Top_bev': 0.,
            'label_Top_bhadtauv': 0.,
            'label_Top_bleptauev': 0.,
            'label_Top_bleptaumv': 0.,
            'label_Top_bmv': 0.,
            'label_Top_bq': 0.,
            'label_Top_bqq': 0.,
            'label_W_cq': 0.,
            'label_W_cq_b': 0.,
            'label_W_cq_c': 0.,
            'label_W_ev': 0.,
            'label_W_ev_b': 0.,
            'label_W_ev_c': 0.,
            'label_W_hadtauv': 0.,
            'label_W_hadtauv_b': 0.,
            'label_W_hadtauv_c': 0.,
            'label_W_leptauev': 0.,
            'label_W_leptauev_b': 0.,
            'label_W_leptauev_c': 0.,
            'label_W_leptaumv': 0.,
            'label_W_leptaumv_b': 0.,
            'label_W_leptaumv_c': 0.,
            'label_W_mv': 0.,
            'label_W_mv_b': 0.,
            'label_W_mv_c': 0.,
            'label_W_qq': 0.,
            'label_W_qq_b': 0.,
            'label_W_qq_c': 0.,
        },
        # "'BulkGravitonToHHTo4W_MX-600to6000_MH-15to250_JHUVariableWMass2DMesh' in filepath": {
        #     'label_H_wxwx4q_0c': 'label_H_ww4q_0c',
        #     'label_H_wxwx4q_1c': 'label_H_ww4q_1c',
        #     'label_H_wxwx4q_2c': 'label_H_ww4q_2c',
        #     'label_H_wxwx3q_0c': 'label_H_ww3q_0c',
        #     'label_H_wxwx3q_1c': 'label_H_ww3q_1c',
        #     'label_H_wxwx3q_2c': 'label_H_ww3q_2c',
        #     'label_H_wxwxevqq_0c': 'label_H_wwevqq_0c',
        #     'label_H_wxwxevqq_1c': 'label_H_wwevqq_1c',
        #     'label_H_wxwxmvqq_0c': 'label_H_wwmvqq_0c',
        #     'label_H_wxwxmvqq_1c': 'label_H_wwmvqq_1c',
        #     'label_H_wxwxleptauevqq_0c': 'label_H_wwleptauevqq_0c',
        #     'label_H_wxwxleptauevqq_1c': 'label_H_wwleptauevqq_1c',
        #     'label_H_wxwxleptaumvqq_0c': 'label_H_wwleptaumvqq_0c',
        #     'label_H_wxwxleptaumvqq_1c': 'label_H_wwleptaumvqq_1c',
        #     'label_H_wxwxhadtauvqq_0c': 'label_H_wwhadtauvqq_0c',
        #     'label_H_wxwxhadtauvqq_1c': 'label_H_wwhadtauvqq_1c',
        #     'label_H_w0w04q_0c': 0.,
        #     'label_H_w0w04q_1c': 0.,
        #     'label_H_w0w04q_2c': 0.,
        #     'label_H_w0w03q_0c': 0.,
        #     'label_H_w0w03q_1c': 0.,
        #     'label_H_w0w03q_2c': 0.,
        #     'label_H_w0w0evqq_0c': 0.,
        #     'label_H_w0w0evqq_1c': 0.,
        #     'label_H_w0w0mvqq_0c': 0.,
        #     'label_H_w0w0mvqq_1c': 0.,
        #     'label_H_w0w0leptauevqq_0c': 0.,
        #     'label_H_w0w0leptauevqq_1c': 0.,
        #     'label_H_w0w0leptaumvqq_0c': 0.,
        #     'label_H_w0w0leptaumvqq_1c': 0.,
        #     'label_H_w0w0hadtauvqq_0c': 0.,
        #     'label_H_w0w0hadtauvqq_1c': 0.,
        # },
        # "'BulkGravitonToHHTo4W_MX-600to6000_MH-15to250_JHUVariableWMass2DMesh' not in filepath": {
        #     'label_H_wxwx4q_0c': 0.,
        #     'label_H_wxwx4q_1c': 0.,
        #     'label_H_wxwx4q_2c': 0.,
        #     'label_H_wxwx3q_0c': 0.,
        #     'label_H_wxwx3q_1c': 0.,
        #     'label_H_wxwx3q_2c': 0.,
        #     'label_H_wxwxevqq_0c': 0.,
        #     'label_H_wxwxevqq_1c': 0.,
        #     'label_H_wxwxmvqq_0c': 0.,
        #     'label_H_wxwxmvqq_1c': 0.,
        #     'label_H_wxwxleptauevqq_0c': 0.,
        #     'label_H_wxwxleptauevqq_1c': 0.,
        #     'label_H_wxwxleptaumvqq_0c': 0.,
        #     'label_H_wxwxleptaumvqq_1c': 0.,
        #     'label_H_wxwxhadtauvqq_0c': 0.,
        #     'label_H_wxwxhadtauvqq_1c': 0.,
        #     'label_H_w0w04q_0c': 'label_H_ww4q_0c',
        #     'label_H_w0w04q_1c': 'label_H_ww4q_1c',
        #     'label_H_w0w04q_2c': 'label_H_ww4q_2c',
        #     'label_H_w0w03q_0c': 'label_H_ww3q_0c',
        #     'label_H_w0w03q_1c': 'label_H_ww3q_1c',
        #     'label_H_w0w03q_2c': 'label_H_ww3q_2c',
        #     'label_H_w0w0evqq_0c': 'label_H_wwevqq_0c',
        #     'label_H_w0w0evqq_1c': 'label_H_wwevqq_1c',
        #     'label_H_w0w0mvqq_0c': 'label_H_wwmvqq_0c',
        #     'label_H_w0w0mvqq_1c': 'label_H_wwmvqq_1c',
        #     'label_H_w0w0leptauevqq_0c': 'label_H_wwleptauevqq_0c',
        #     'label_H_w0w0leptauevqq_1c': 'label_H_wwleptauevqq_1c',
        #     'label_H_w0w0leptaumvqq_0c': 'label_H_wwleptaumvqq_0c',
        #     'label_H_w0w0leptaumvqq_1c': 'label_H_wwleptaumvqq_1c',
        #     'label_H_w0w0hadtauvqq_0c': 'label_H_wwhadtauvqq_0c',
        #     'label_H_w0w0hadtauvqq_1c': 'label_H_wwhadtauvqq_1c',
        # },
        "'QCD_Pt_170toInf_ptBinned_TuneCP5_13TeV_pythia8' in filepath": {
            'sample_isQCD_real': 1.,
        },
        "'QCD_Pt_170toInf_ptBinned_TuneCP5_13TeV_pythia8' not in filepath": {
            'sample_isQCD_real': 0.,
        },
    }
    specific_vars_included = {
        "True": ['label_H_ww4q_0c', 'label_H_ww4q_1c', 'label_H_ww4q_2c', 'label_H_ww3q_0c', 'label_H_ww3q_1c', 'label_H_ww3q_2c', 'label_H_wwevqq_0c', 'label_H_wwevqq_1c', 'label_H_wwmvqq_0c', 'label_H_wwmvqq_1c', 'label_H_wwleptauevqq_0c', 'label_H_wwleptauevqq_1c', 'label_H_wwleptaumvqq_0c', 'label_H_wwleptaumvqq_1c', 'label_H_wwhadtauvqq_0c', 'label_H_wwhadtauvqq_1c'],
    }
    '''
    '''
    # for training with v6
    specific_vars = {
        # keywords: variable list
        "'ChargedHiggs_HplusToBC_HminusToBC' not in filepath": {
            'label_H_bc': 0.,
        },
        "'QCD_Pt_170toInf_ptBinned_TuneCP5_13TeV_pythia8' in filepath": {
            'sample_isQCD_real': 1.,
        },
        "'QCD_Pt_170toInf_ptBinned_TuneCP5_13TeV_pythia8' not in filepath": {
            'sample_isQCD_real': 0.,
        },
        ### seprarate HWW and XWW
        # "'BulkGravitonToHHTo4W_MX-600to6000_MH-15to250_JHUVariableWMass2DMesh' in filepath": {
        #     'label_H_wxwx4q_0c': 'label_H_ww4q_0c', 'label_H_wxwx4q_1c': 'label_H_ww4q_1c', 'label_H_wxwx4q_2c': 'label_H_ww4q_2c','label_H_wxwx3q_0c': 'label_H_ww3q_0c', 'label_H_wxwx3q_1c': 'label_H_ww3q_1c', 'label_H_wxwx3q_2c': 'label_H_ww3q_2c', 'label_H_wxwxevqq_0c': 'label_H_wwevqq_0c', 'label_H_wxwxevqq_1c': 'label_H_wwevqq_1c', 'label_H_wxwxmvqq_0c': 'label_H_wwmvqq_0c', 'label_H_wxwxmvqq_1c': 'label_H_wwmvqq_1c', 'label_H_wxwxleptauevqq_0c': 'label_H_wwleptauevqq_0c', 'label_H_wxwxleptauevqq_1c': 'label_H_wwleptauevqq_1c', 'label_H_wxwxleptaumvqq_0c': 'label_H_wwleptaumvqq_0c', 'label_H_wxwxleptaumvqq_1c': 'label_H_wwleptaumvqq_1c', 'label_H_wxwxhadtauvqq_0c': 'label_H_wwhadtauvqq_0c', 'label_H_wxwxhadtauvqq_1c': 'label_H_wwhadtauvqq_1c', 
        #     'label_H_w0w04q_0c': 0., 'label_H_w0w04q_1c': 0., 'label_H_w0w04q_2c': 0., 'label_H_w0w03q_0c': 0., 'label_H_w0w03q_1c': 0., 'label_H_w0w03q_2c': 0., 'label_H_w0w0evqq_0c': 0., 'label_H_w0w0evqq_1c': 0., 'label_H_w0w0mvqq_0c': 0., 'label_H_w0w0mvqq_1c': 0., 'label_H_w0w0leptauevqq_0c': 0., 'label_H_w0w0leptauevqq_1c': 0., 'label_H_w0w0leptaumvqq_0c': 0., 'label_H_w0w0leptaumvqq_1c': 0., 'label_H_w0w0hadtauvqq_0c': 0., 'label_H_w0w0hadtauvqq_1c': 0.,
        # },
        # "'BulkGravitonToHHTo4W_MX-600to6000_MH-15to250_JHUVariableWMass2DMesh' not in filepath": {
        #     'label_H_wxwx4q_0c': 0., 'label_H_wxwx4q_1c': 0., 'label_H_wxwx4q_2c': 0., 'label_H_wxwx3q_0c': 0., 'label_H_wxwx3q_1c': 0., 'label_H_wxwx3q_2c': 0., 'label_H_wxwxevqq_0c': 0., 'label_H_wxwxevqq_1c': 0., 'label_H_wxwxmvqq_0c': 0., 'label_H_wxwxmvqq_1c': 0., 'label_H_wxwxleptauevqq_0c': 0., 'label_H_wxwxleptauevqq_1c': 0., 'label_H_wxwxleptaumvqq_0c': 0., 'label_H_wxwxleptaumvqq_1c': 0., 'label_H_wxwxhadtauvqq_0c': 0., 'label_H_wxwxhadtauvqq_1c': 0.,
        #     'label_H_w0w04q_0c': 'label_H_ww4q_0c', 'label_H_w0w04q_1c': 'label_H_ww4q_1c', 'label_H_w0w04q_2c': 'label_H_ww4q_2c', 'label_H_w0w03q_0c': 'label_H_ww3q_0c', 'label_H_w0w03q_1c': 'label_H_ww3q_1c', 'label_H_w0w03q_2c': 'label_H_ww3q_2c', 'label_H_w0w0evqq_0c': 'label_H_wwevqq_0c', 'label_H_w0w0evqq_1c': 'label_H_wwevqq_1c', 'label_H_w0w0mvqq_0c': 'label_H_wwmvqq_0c', 'label_H_w0w0mvqq_1c': 'label_H_wwmvqq_1c', 'label_H_w0w0leptauevqq_0c': 'label_H_wwleptauevqq_0c', 'label_H_w0w0leptauevqq_1c': 'label_H_wwleptauevqq_1c', 'label_H_w0w0leptaumvqq_0c': 'label_H_wwleptaumvqq_0c', 'label_H_w0w0leptaumvqq_1c': 'label_H_wwleptaumvqq_1c', 'label_H_w0w0hadtauvqq_0c': 'label_H_wwhadtauvqq_0c', 'label_H_w0w0hadtauvqq_1c': 'label_H_wwhadtauvqq_1c',
        # },
        ### new: separate HWW, XWW and XWW*
        "'BulkGravitonToHHTo4W_MX-600to6000_MH-15to250_JHUVariableWMass2DMesh' in filepath": {
            'alpha_dau_bal': 'abs(fj_gendau1_mass - fj_gendau2_mass) / (fj_gendau1_mass + fj_gendau2_mass)',
            'label_H_wxwxunbal4q_0c': '(alpha_dau_bal >= 0.1) & (label_H_ww4q_0c > 0)', 'label_H_wxwxunbal4q_1c': '(alpha_dau_bal >= 0.1) & (label_H_ww4q_1c > 0)', 'label_H_wxwxunbal4q_2c': '(alpha_dau_bal >= 0.1) & (label_H_ww4q_2c > 0)', 'label_H_wxwxunbal3q_0c': '(alpha_dau_bal >= 0.1) & (label_H_ww3q_0c > 0)', 'label_H_wxwxunbal3q_1c': '(alpha_dau_bal >= 0.1) & (label_H_ww3q_1c > 0)', 'label_H_wxwxunbal3q_2c': '(alpha_dau_bal >= 0.1) & (label_H_ww3q_2c > 0)', 'label_H_wxwxunbalevqq_0c': '(alpha_dau_bal >= 0.1) & (label_H_wwevqq_0c > 0)', 'label_H_wxwxunbalevqq_1c': '(alpha_dau_bal >= 0.1) & (label_H_wwevqq_1c > 0)', 'label_H_wxwxunbalmvqq_0c': '(alpha_dau_bal >= 0.1) & (label_H_wwmvqq_0c > 0)', 'label_H_wxwxunbalmvqq_1c': '(alpha_dau_bal >= 0.1) & (label_H_wwmvqq_1c > 0)', 'label_H_wxwxunballeptauevqq_0c': '(alpha_dau_bal >= 0.1) & (label_H_wwleptauevqq_0c > 0)', 'label_H_wxwxunballeptauevqq_1c': '(alpha_dau_bal >= 0.1) & (label_H_wwleptauevqq_1c > 0)', 'label_H_wxwxunballeptaumvqq_0c': '(alpha_dau_bal >= 0.1) & (label_H_wwleptaumvqq_0c > 0)', 'label_H_wxwxunballeptaumvqq_1c': '(alpha_dau_bal >= 0.1) & (label_H_wwleptaumvqq_1c > 0)', 'label_H_wxwxunbalhadtauvqq_0c': '(alpha_dau_bal >= 0.1) & (label_H_wwhadtauvqq_0c > 0)', 'label_H_wxwxunbalhadtauvqq_1c': '(alpha_dau_bal >= 0.1) & (label_H_wwhadtauvqq_1c > 0)', 
            'label_H_wxwxbal4q_0c': '(alpha_dau_bal < 0.1) & (label_H_ww4q_0c > 0)', 'label_H_wxwxbal4q_1c': '(alpha_dau_bal < 0.1) & (label_H_ww4q_1c > 0)', 'label_H_wxwxbal4q_2c': '(alpha_dau_bal < 0.1) & (label_H_ww4q_2c > 0)', 'label_H_wxwxbal3q_0c': '(alpha_dau_bal < 0.1) & (label_H_ww3q_0c > 0)', 'label_H_wxwxbal3q_1c': '(alpha_dau_bal < 0.1) & (label_H_ww3q_1c > 0)', 'label_H_wxwxbal3q_2c': '(alpha_dau_bal < 0.1) & (label_H_ww3q_2c > 0)', 'label_H_wxwxbalevqq_0c': '(alpha_dau_bal < 0.1) & (label_H_wwevqq_0c > 0)', 'label_H_wxwxbalevqq_1c': '(alpha_dau_bal < 0.1) & (label_H_wwevqq_1c > 0)', 'label_H_wxwxbalmvqq_0c': '(alpha_dau_bal < 0.1) & (label_H_wwmvqq_0c > 0)', 'label_H_wxwxbalmvqq_1c': '(alpha_dau_bal < 0.1) & (label_H_wwmvqq_1c > 0)', 'label_H_wxwxballeptauevqq_0c': '(alpha_dau_bal < 0.1) & (label_H_wwleptauevqq_0c > 0)', 'label_H_wxwxballeptauevqq_1c': '(alpha_dau_bal < 0.1) & (label_H_wwleptauevqq_1c > 0)', 'label_H_wxwxballeptaumvqq_0c': '(alpha_dau_bal < 0.1) & (label_H_wwleptaumvqq_0c > 0)', 'label_H_wxwxballeptaumvqq_1c': '(alpha_dau_bal < 0.1) & (label_H_wwleptaumvqq_1c > 0)', 'label_H_wxwxbalhadtauvqq_0c': '(alpha_dau_bal < 0.1) & (label_H_wwhadtauvqq_0c > 0)', 'label_H_wxwxbalhadtauvqq_1c': '(alpha_dau_bal < 0.1) & (label_H_wwhadtauvqq_1c > 0)', 
            'label_H_w0w04q_0c': 0., 'label_H_w0w04q_1c': 0., 'label_H_w0w04q_2c': 0., 'label_H_w0w03q_0c': 0., 'label_H_w0w03q_1c': 0., 'label_H_w0w03q_2c': 0., 'label_H_w0w0evqq_0c': 0., 'label_H_w0w0evqq_1c': 0., 'label_H_w0w0mvqq_0c': 0., 'label_H_w0w0mvqq_1c': 0., 'label_H_w0w0leptauevqq_0c': 0., 'label_H_w0w0leptauevqq_1c': 0., 'label_H_w0w0leptaumvqq_0c': 0., 'label_H_w0w0leptaumvqq_1c': 0., 'label_H_w0w0hadtauvqq_0c': 0., 'label_H_w0w0hadtauvqq_1c': 0.,
        },
        "'BulkGravitonToHHTo4W_MX-600to6000_MH-15to250_JHUVariableWMass2DMesh' not in filepath": {
            'alpha_dau_bal': -99.,
            'label_H_wxwxunbal4q_0c': 0., 'label_H_wxwxunbal4q_1c': 0., 'label_H_wxwxunbal4q_2c': 0., 'label_H_wxwxunbal3q_0c': 0., 'label_H_wxwxunbal3q_1c': 0., 'label_H_wxwxunbal3q_2c': 0., 'label_H_wxwxunbalevqq_0c': 0., 'label_H_wxwxunbalevqq_1c': 0., 'label_H_wxwxunbalmvqq_0c': 0., 'label_H_wxwxunbalmvqq_1c': 0., 'label_H_wxwxunballeptauevqq_0c': 0., 'label_H_wxwxunballeptauevqq_1c': 0., 'label_H_wxwxunballeptaumvqq_0c': 0., 'label_H_wxwxunballeptaumvqq_1c': 0., 'label_H_wxwxunbalhadtauvqq_0c': 0., 'label_H_wxwxunbalhadtauvqq_1c': 0.,
            'label_H_wxwxbal4q_0c': 0., 'label_H_wxwxbal4q_1c': 0., 'label_H_wxwxbal4q_2c': 0., 'label_H_wxwxbal3q_0c': 0., 'label_H_wxwxbal3q_1c': 0., 'label_H_wxwxbal3q_2c': 0., 'label_H_wxwxbalevqq_0c': 0., 'label_H_wxwxbalevqq_1c': 0., 'label_H_wxwxbalmvqq_0c': 0., 'label_H_wxwxbalmvqq_1c': 0., 'label_H_wxwxballeptauevqq_0c': 0., 'label_H_wxwxballeptauevqq_1c': 0., 'label_H_wxwxballeptaumvqq_0c': 0., 'label_H_wxwxballeptaumvqq_1c': 0., 'label_H_wxwxbalhadtauvqq_0c': 0., 'label_H_wxwxbalhadtauvqq_1c': 0.,
            'label_H_w0w04q_0c': 'label_H_ww4q_0c', 'label_H_w0w04q_1c': 'label_H_ww4q_1c', 'label_H_w0w04q_2c': 'label_H_ww4q_2c', 'label_H_w0w03q_0c': 'label_H_ww3q_0c', 'label_H_w0w03q_1c': 'label_H_ww3q_1c', 'label_H_w0w03q_2c': 'label_H_ww3q_2c', 'label_H_w0w0evqq_0c': 'label_H_wwevqq_0c', 'label_H_w0w0evqq_1c': 'label_H_wwevqq_1c', 'label_H_w0w0mvqq_0c': 'label_H_wwmvqq_0c', 'label_H_w0w0mvqq_1c': 'label_H_wwmvqq_1c', 'label_H_w0w0leptauevqq_0c': 'label_H_wwleptauevqq_0c', 'label_H_w0w0leptauevqq_1c': 'label_H_wwleptauevqq_1c', 'label_H_w0w0leptaumvqq_0c': 'label_H_wwleptaumvqq_0c', 'label_H_w0w0leptaumvqq_1c': 'label_H_wwleptaumvqq_1c', 'label_H_w0w0hadtauvqq_0c': 'label_H_wwhadtauvqq_0c', 'label_H_w0w0hadtauvqq_1c': 'label_H_wwhadtauvqq_1c',
        },
    }
    specific_vars_included = {
        # "True": ['label_H_ww4q_0c', 'label_H_ww4q_1c', 'label_H_ww4q_2c', 'label_H_ww3q_0c', 'label_H_ww3q_1c', 'label_H_ww3q_2c', 'label_H_wwevqq_0c', 'label_H_wwevqq_1c', 'label_H_wwmvqq_0c', 'label_H_wwmvqq_1c', 'label_H_wwleptauevqq_0c', 'label_H_wwleptauevqq_1c', 'label_H_wwleptaumvqq_0c', 'label_H_wwleptaumvqq_1c', 'label_H_wwhadtauvqq_0c', 'label_H_wwhadtauvqq_1c'],
        "True": ['label_H_ww4q_0c', 'label_H_ww4q_1c', 'label_H_ww4q_2c', 'label_H_ww3q_0c', 'label_H_ww3q_1c', 'label_H_ww3q_2c', 'label_H_wwevqq_0c', 'label_H_wwevqq_1c', 'label_H_wwmvqq_0c', 'label_H_wwmvqq_1c', 'label_H_wwleptauevqq_0c', 'label_H_wwleptauevqq_1c', 'label_H_wwleptaumvqq_0c', 'label_H_wwleptaumvqq_1c', 'label_H_wwhadtauvqq_0c', 'label_H_wwhadtauvqq_1c', 'fj_gendau1_mass', 'fj_gendau2_mass'],
    }
    # for training with v7 and on
    specific_vars = {}
    specific_vars_included = {}
    # configuration for pheno dataset
    specific_vars = {
        "filepath.endswith('40ifb_part0.root') or re.search(r'mixed_ntuple/ntuples_\d*[1267].root$', filepath)": {'file_no': 0},
        "filepath.endswith('40ifb_part1.root') or re.search(r'mixed_ntuple/ntuples_\d*[3489].root$', filepath)": {'file_no': 1},
        "filepath.endswith('20ifb.root') or re.search(r'mixed_ntuple/ntuples_\d*[05].root$', filepath)": {'file_no': 2},
    }
    '''
    '''
    # for training with v10
    specific_vars = {
        "not 'Spin0ToTT' in filepath and not 'DiH1OrHpm' in filepath and not 'TTtoLNu2Q_TuneCP5_13p6TeV' in filepath and not 'infer_UL17/BulkGravTo' in filepath": {'fj_gen_pid': 0, 'fj_gendau1_pid': 0},
    }
    specific_vars_included = {}
    '''
    # for CLIP's fine-tuning test
    
    specific_vars = {
        "'ggHH_kl_1_kt_1' in filepath": {'event_class': 0},
        "'ggHH_kl_0_kt_1' in filepath": {'event_class': 1},
        "'ggHH_kl_2p45_kt_1' in filepath": {'event_class': 2},
        "'ggHH_kl_5_kt_1' in filepath": {'event_class': 3},
        "'train_hyy4q_fixmassrat_0p2' in filepath": {'jet_label': 10000},
        "'train_hyy4q_fixmassrat_0p4' in filepath": {'jet_label': 10001},
        "'train_hyy4q_fixmassrat_0p6432' in filepath": {'jet_label': 10002},
        "'train_hyy4q_fixmassrat_0p8' in filepath": {'jet_label': 10003},
        "'BulkGravitonToHHTo4Glu_MX-600to6000_MH-15to250' in filepath": {'event_label': 1000},
        "'TTToSemiLeptonic_TuneCP5_13TeV-powheg-pythia8' in filepath": {'event_label': 2000},
        "'WJetsToLNu_Pt-600ToInf_MatchEWPDG20_TuneCP5_13TeV-amcatnloFXFX-pythia8' in filepath": {'event_label': 6000},
        "'WJetsToLNu_Pt-400To600_MatchEWPDG20_TuneCP5_13TeV-amcatnloFXFX-pythia8' in filepath": {'event_label': 5000},
        "'WJetsToLNu_Pt-250To400_MatchEWPDG20_TuneCP5_13TeV-amcatnloFXFX-pythia8' in filepath": {'event_label': 4000},
        "'WJetsToLNu_Pt-100To250_MatchEWPDG20_TuneCP5_13TeV-amcatnloFXFX-pythia8' in filepath": {'event_label': 3000},
        "'WplusH_HToGG_WToLNu_M-125_TuneCP5_13TeV-powheg-pythia8_infer' in filepath": {'event_label': 1000},
        "'WminusH_HToGG_WToLNu_M-125_TuneCP5_13TeV-powheg-pythia8_infer' in filepath": {'event_label': 1000},
        "'TTToSemiLeptonic_TuneCP5_13TeV-powheg-pythia8_infer' in filepath": {'event_label': 2000},
        "'WJetsToLNu_Pt-600ToInf_MatchEWPDG20_TuneCP5_13TeV-amcatnloFXFX-pythia8_infer' in filepath": {'event_label': 6000},
        "'WJetsToLNu_Pt-400To600_MatchEWPDG20_TuneCP5_13TeV-amcatnloFXFX-pythia8_infer' in filepath": {'event_label': 5000},
        "'WJetsToLNu_Pt-250To400_MatchEWPDG20_TuneCP5_13TeV-amcatnloFXFX-pythia8_infer' in filepath": {'event_label': 4000},
        "'WJetsToLNu_Pt-100To250_MatchEWPDG20_TuneCP5_13TeV-amcatnloFXFX-pythia8_infer' in filepath": {'event_label': 3000},
        "'WZR_012j_NLO_WToLNu_100_infer' in filepath": {'event_label': 1000},
        "'WZR_012j_NLO_WToLNu_ZRTo3Glu_M-250_13TeV-pythia8_infer' in filepath": {'event_label': 1000},
    }
    specific_vars_included = {}
    
    #specific_vars = {}
    #specific_vars_included = {}

    def remove_branch(branches, filepath):
        # Only skip stored branches whose values a matching rule will supply.
        for expr, new_branch_dict in specific_vars.items():
            if eval(expr):
                branches = list(set(branches) - set(new_branch_dict.keys()))
        for expr, new_branch_list in specific_vars_included.items():
            if eval(expr):
                branches = list(set(branches) | set(new_branch_list))
        return branches

    def add_new_branch(outputs, filepath, nent, requested_branches):
        for expr, new_branch_dict in specific_vars.items():
            if eval(expr):
                for b, v in new_branch_dict.items():
                    if isinstance(v, (int, float)):
                        outputs[b] = np.zeros(nent, dtype=type(v)) + v
                    elif isinstance(v, str):
                        outputs[b] = ak.values_astype(ak.numexpr.evaluate(v, outputs), np.float32)
        if 'event_label' in requested_branches and 'event_label' not in outputs.fields:
            outputs['event_label'] = np.zeros(nent, dtype=np.int32)

    _branches = branches.copy()
    _branches = remove_branch(_branches, filepath)

    import uproot
    with uproot.open(filepath, object_cache=None, array_cache=None) as f:
        if treename is None:
            tree_keys = {}
            for k, v in f.items():
                if getattr(v, 'classname', '') != 'TTree':
                    continue
                name, sep, cycle = k.rpartition(';')
                logical_name = name if sep else k
                cycle = int(cycle) if sep and cycle.isdigit() else -1
                if logical_name not in tree_keys or cycle > tree_keys[logical_name][0]:
                    tree_keys[logical_name] = (cycle, k)
            if len(tree_keys) == 1:
                # Multiple ROOT cycles can share the same logical tree name; use the newest one.
                treename = next(iter(tree_keys.values()))[1]
            elif len(tree_keys) == 0:
                raise RuntimeError('No TTree found in file %s' % filepath)
            else:
                raise RuntimeError(
                    'Need to specify `treename` as more than one logical trees are found in file %s: %s' %
                    (filepath, str(sorted(tree_keys))))
        tree = f[treename]
        if load_range is not None:
            start = math.trunc(load_range[0] * tree.num_entries)
            stop = max(start + 1, math.trunc(load_range[1] * tree.num_entries))
        else:
            start, stop = None, None
        outputs = tree.arrays(filter_name=_branches, entry_start=start, entry_stop=stop)

    nent = len(outputs)
    add_new_branch(outputs, filepath, nent, branches)
    # print('//', filepath, ak.fields(outputs))
    return _attach_source_entry_idx(outputs, start, branches)


def _read_awkd(filepath, branches, load_range=None):
    import awkward0
    with awkward0.load(filepath) as f:
        outputs = {k: f[k] for k in branches}
    if load_range is None:
        load_range = (0, 1)
    start = math.trunc(load_range[0] * len(outputs[branches[0]]))
    stop = max(start + 1, math.trunc(load_range[1] * len(outputs[branches[0]])))
    for k, v in outputs.items():
        outputs[k] = ak.from_awkward0(v[start:stop])
    return ak.Array(outputs)


def _read_parquet(filepath, branches, load_range=None):
    branches = list(branches)
    columns = branches
    # Read a stored entry_idx if present; otherwise add source-file row numbers below.
    if 'entry_idx' in branches:
        import pyarrow.parquet as pq
        if 'entry_idx' not in pq.read_schema(filepath).names:
            columns = [b for b in branches if b != 'entry_idx']
    outputs = ak.from_parquet(filepath, columns=columns)
    n_full = len(outputs)
    if load_range is not None:
        start = math.trunc(load_range[0] * n_full)
        stop = max(start + 1, math.trunc(load_range[1] * n_full))
        outputs = outputs[start:stop]
    else:
        start = 0
    return _attach_source_entry_idx(outputs, start, branches)


def _read_files(filelist, branches, load_ranges=None, show_progressbar=False, **kwargs):
    import os
    branches = list(branches)
    table = []
    if show_progressbar:
        filelist = tqdm.tqdm(filelist)
    for i_file, filepath in enumerate(filelist):
        ext = os.path.splitext(filepath)[1]
        load_range = None if load_ranges is None else load_ranges[i_file]
        if ext not in ('.h5', '.root', '.awkd', '.parquet'):
            raise RuntimeError('File %s of type `%s` is not supported!' % (filepath, ext))
        try:
            if ext == '.h5':
                a = _read_hdf5(filepath, branches, load_range=load_range)
            elif ext == '.root':
                a = _read_root(filepath, branches, load_range=load_range, treename=kwargs.get('treename', None))
            elif ext == '.awkd':
                a = _read_awkd(filepath, branches, load_range=load_range)
            elif ext == '.parquet':
                a = _read_parquet(filepath, branches, load_range=load_range)
        except Exception as e:
            a = None
            _logger.error('When reading file %s:', filepath)
            _logger.error(traceback.format_exc())
        if a is not None:
            table.append(a)
    table = _concat(table)  # ak.Array
    if len(table) == 0:
        raise RuntimeError(f'Zero entries loaded when reading files {filelist} with `load_ranges`={load_ranges}.')
    return table


def _read_files_concurrent(filelist, branches, load_ranges=None, show_progressbar=False, **kwargs):
    import concurrent.futures
    from tqdm import tqdm
    import os
    branches = list(branches)
    table = []
    args_list = []
    for i_file, filepath in enumerate(filelist):
        args_list.append((filepath, branches, None if load_ranges is None else load_ranges[i_file]))
    
    def _read_file(args):
        filepath, branches, load_range = args
        ext = os.path.splitext(filepath)[1]
        if ext not in ('.h5', '.root', '.awkd', '.parquet'):
            raise RuntimeError('File %s of type `%s` is not supported!' % (filepath, ext))
        try:
            if ext == '.h5':
                a = _read_hdf5(filepath, branches, load_range=load_range)
            elif ext == '.root':
                a = _read_root(filepath, branches, load_range=load_range, treename=kwargs.get('treename', None))
            elif ext == '.awkd':
                a = _read_awkd(filepath, branches, load_range=load_range)
            elif ext == '.parquet':
                a = _read_parquet(filepath, branches, load_range=load_range)
        except Exception as e:
            a = None
            _logger.error('When reading file %s:', filepath)
            _logger.error(traceback.format_exc())
        return a

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(_read_file, args) for args in args_list]
        for future in tqdm(concurrent.futures.as_completed(futures), total=len(futures)):
            table.append(future.result())
    
    table = [a for a in table if a is not None]
    table = _concat(table)  # ak.Array
    if len(table) == 0:
        raise RuntimeError(f'Zero entries loaded when reading files {filelist} with `load_ranges`={load_ranges}.')
    return table


def _write_root(file, table, treename='Events', compression=-1, step=1048576):
    import uproot
    if compression == -1:
        compression = uproot.LZ4(4)
    with uproot.recreate(file, compression=compression) as fout:
        tree = fout.mktree(treename, {k: v.dtype for k, v in table.items()})
        start = 0
        while start < len(list(table.values())[0]) - 1:
            tree.extend({k: v[start:start + step] for k, v in table.items()})
            start += step
