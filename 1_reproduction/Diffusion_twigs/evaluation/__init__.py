from .stability import get_edm_metric, get_2D_edm_metric
from .cal_geometry import get_sub_geometry_metric
from .rdkit_metric import get_rdkit_rmsd


def get_moses_metrics(*args, **kwargs):
    from .mose_metric import get_moses_metrics as implementation
    return implementation(*args, **kwargs)


def get_fcd_metric(*args, **kwargs):
    from .mose_metric import get_fcd_metric as implementation
    return implementation(*args, **kwargs)
