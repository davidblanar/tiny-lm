import math
import torch
from torch import nn


class WarmupCosineLR(torch.optim.lr_scheduler.LRScheduler):
    def __init__(self, optimizer, warmup_steps, total_steps, min_lr, last_epoch=-1):
        # Set attributes before super().__init__(), because it calls get_lr()
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.min_lr = min_lr
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        step = self.last_epoch  # Incremented each time scheduler.step() is called
        lrs = []
        # Iterate over every optim group
        for base_lr in self.base_lrs:
            if step < self.warmup_steps:
                # Still warming up -> linear ramp-up
                lr = base_lr * (step + 1) / self.warmup_steps
            elif step >= self.total_steps:
                # Beyond total_steps we don't decay the LR anymore
                lr = self.min_lr
            else:
                # Apply cosine decay
                progress = (step - self.warmup_steps) / (self.total_steps - self.warmup_steps)
                lr = self.min_lr + 0.5 * (base_lr - self.min_lr) * (1 + math.cos(math.pi * progress))
            lrs.append(lr)
        return lrs


def configure_optimizer(model, learning_rate):
    """
    Configure optimizer. Create 2 groups of params - some will have
    weight decay (regularization) applied and some not.

    Biases, LayerNorm and Embedding weights are exluded from weight decay.
    """
    # The reasons are as follows:
    # 1. Decaying biases offers almost no regularization.
    # 2. Embeddings are lookup tables. For rare tokens, their weights would
    #    get shrunk to zero between the infrequent updates.
    # 3. Weight decay pulls parameters toward 0, but the natural value
    #    for LayerNorm's gain is 1, so decaying it keeps shrinking
    #    the signal for no benefit, because these few per-channel
    #    parameters can't overfit.
    decay = set()
    no_decay = set()
    # Iterate over all modules in the model
    for module_name, module in model.named_modules():
        # Then over each parameter in the module
        for param_name, param in module.named_parameters():
            full_param_name = '%s.%s' % (module_name, param_name) if module_name else param_name
            if param_name.endswith('bias'):
                no_decay.add(full_param_name)
            elif param_name.endswith('weight') and isinstance(module, nn.Linear):
                decay.add(full_param_name)
            elif param_name.endswith('weight') and isinstance(module, (nn.LayerNorm, nn.Embedding)):
                no_decay.add(full_param_name)

    # Validate that we considered every parameter
    param_dict = {param_name: param for param_name, param in model.named_parameters()}
    inter_params = decay & no_decay
    union_params = decay | no_decay
    assert len(inter_params) == 0, "parameters %s made it into both decay/no_decay sets!" % (str(inter_params), )
    assert len(param_dict.keys() - union_params) == 0, "parameters %s were not separated into either decay/no_decay set!" \
                                                % (str(param_dict.keys() - union_params), )

    optim_groups = [
        {"params": [param_dict[pn] for pn in sorted(list(decay))], "weight_decay": model.config.weight_decay},
        {"params": [param_dict[pn] for pn in sorted(list(no_decay))], "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=[0.9, 0.95])
    return optimizer


def build_optimizer(model, train_config, n_steps):
    optimizer = configure_optimizer(model, train_config.learning_rate)
    scheduler = WarmupCosineLR(optimizer,
                               warmup_steps=max(1, int(n_steps * train_config.warmup_ratio)),
                               total_steps=n_steps,
                               min_lr=train_config.learning_rate * train_config.min_lr_ratio)
    return optimizer, scheduler
