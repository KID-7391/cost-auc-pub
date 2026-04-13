from .resnet import resnet18
# from .mlp import MLP
from .mlp import DAE

def generate_net(args):
    if not args.model_type in globals().keys():
        raise NotImplementedError("there has no %s" % (args.model_type))

    return globals()[args.model_type](args)

__all__ = ['generate_net']
