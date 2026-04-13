from .bce_loss import BCELoss
from .auc_loss import AUCExpLoss, AUCSquareLoss
from .pauc_loss import OPAUCLoss, TPAUCLoss, InsRelaxedPAUCLoss
from .ecl_loss import ECLLoss
from .cs_loss import CSExpLoss, CSSquareLoss
from .hyber_loss import HyberLoss
from .wauc_loss import WAUCGauLoss, WAUCLogLoss
from .wauc_finite_diff_loss import WAUCFiniteDiffLogisticLoss


def get_loss_fn(loss_type, *args, **kwargs):
    return globals()[loss_type](*args, **kwargs)
