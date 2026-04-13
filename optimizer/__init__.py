from .minmax_optimizer import MinMaxPAUCOptimizer
from .bilevel_optimizer import BiLevelOptimizer
from .sgd_optimizer import SGDOptimizer
from .finite_diff_optimizer import FiniteDiffOptimizer


def get_optimizer(optimizer_type, *args, **kwargs):
    return globals()[optimizer_type](*args, **kwargs)
