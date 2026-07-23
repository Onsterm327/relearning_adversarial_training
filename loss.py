import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


def pgd_attack(model, x_natural, loss_fn, epsilon, step_size, perturb_steps, norm='linf'):
    """
    Shared PGD adversarial example generator.

    Args:
        model: the model under attack (should be in eval mode).
        x_natural: clean input images.
        loss_fn: callable that takes logits and returns a scalar loss.
        epsilon, step_size, perturb_steps, norm: attack hyper-parameters.

    Returns:
        x_adv: adversarial examples (detached, no grad).
    """
    if norm == 'linf':
        x_adv = x_natural.detach() + torch.FloatTensor(*x_natural.shape).uniform_(-epsilon, epsilon).cuda()
    else:
        x_adv = x_natural.detach() + 0.001 * torch.randn(x_natural.shape).cuda().detach()

    for _ in range(perturb_steps):
        x_adv.requires_grad_()
        with torch.enable_grad():
            loss = loss_fn(model(x_adv))
        grad = torch.autograd.grad(loss, [x_adv])[0]
        if norm == 'linf':
            x_adv = x_adv.detach() + step_size * torch.sign(grad.detach())
            x_adv = torch.min(torch.max(x_adv, x_natural - epsilon), x_natural + epsilon)
        elif norm == 'l2':
            g_norm = torch.norm(grad.view(grad.shape[0], -1), dim=1).view(-1, 1, 1, 1)
            scaled_grad = grad.detach() / (g_norm.detach() + 1e-10)
            x_adv = x_natural + (x_adv.detach() + step_size * scaled_grad - x_natural).view(
                x_natural.size(0), -1).renorm(p=2, dim=0, maxnorm=epsilon).view_as(x_natural)
        x_adv = torch.clamp(x_adv, 0.0, 1.0)

    return torch.clamp(x_adv, 0.0, 1.0).detach()


class SmoothCrossEntropyLoss(torch.nn.Module):
    """Cross entropy loss with label smoothing."""

    def __init__(self, smoothing=0.0, reduction='mean'):
        super(SmoothCrossEntropyLoss, self).__init__()
        self.smoothing = smoothing
        self.confidence = 1.0 - smoothing
        self.reduction = reduction

    def forward(self, x, target):
        logprobs = torch.nn.functional.log_softmax(x, dim=-1)
        nll_loss = -logprobs.gather(dim=-1, index=target.unsqueeze(1))
        nll_loss = nll_loss.squeeze(1)
        smooth_loss = -logprobs.mean(dim=-1)
        loss = self.confidence * nll_loss + self.smoothing * smooth_loss
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        return loss


class PGD:
    """Standard PGD adversarial training (Madry et al.)."""

    def __init__(self, num_samples=50000, num_classes=10, momentum=0.9, es=90,
                 step_size=0.003, epsilon=0.031, perturb_steps=10, norm='linf'):
        self.momentum = momentum
        self.es = es
        self.step_size = step_size
        self.epsilon = epsilon
        self.perturb_steps = perturb_steps
        self.norm = norm

    def __call__(self, x_natural, y, index, epoch, model, optimizer, weight):
        model.eval()

        def attack_loss(logits_adv):
            return F.cross_entropy(logits_adv, y)

        x_adv = pgd_attack(model, x_natural, attack_loss,
                           self.epsilon, self.step_size, self.perturb_steps, self.norm)

        model.train()
        optimizer.zero_grad()
        loss = F.cross_entropy(model(x_adv), y)
        return loss


class PGD_TE:
    """PGD with self-adaptive training (TE) via temporal ensembling of predictions."""

    def __init__(self, num_samples=50000, num_classes=10, momentum=0.9, es=90,
                 step_size=0.003, epsilon=0.031, perturb_steps=10, norm='linf'):
        print('number samples: ', num_samples, 'num_classes: ', num_classes)
        self.soft_labels = torch.zeros(num_samples, num_classes, dtype=torch.float).cuda(non_blocking=True)
        self.momentum = momentum
        self.es = es
        self.step_size = step_size
        self.epsilon = epsilon
        self.perturb_steps = perturb_steps
        self.norm = norm

    def __call__(self, x_natural, y, index, epoch, model, optimizer, weight):
        model.eval()
        logits = model(x_natural)

        if epoch >= self.es:
            prob = F.softmax(logits.detach(), dim=1)
            self.soft_labels[index] = self.momentum * self.soft_labels[index] + (1 - self.momentum) * prob
            soft_labels_batch = self.soft_labels[index] / self.soft_labels[index].sum(1, keepdim=True)

            def attack_loss(logits_adv):
                return F.cross_entropy(logits_adv, y) + weight * (
                    (F.softmax(logits_adv, dim=1) - soft_labels_batch) ** 2).mean()
        else:
            def attack_loss(logits_adv):
                return F.cross_entropy(logits_adv, y)

        x_adv = pgd_attack(model, x_natural, attack_loss,
                           self.epsilon, self.step_size, self.perturb_steps, self.norm)

        model.train()
        optimizer.zero_grad()

        logits_adv = model(x_adv)
        if epoch >= self.es:
            loss = F.cross_entropy(logits_adv, y) + weight * (
                (F.softmax(logits_adv, dim=1) - soft_labels_batch) ** 2).mean()
        else:
            loss = F.cross_entropy(logits_adv, y)
        return loss

    def save_label(self):
        return self.soft_labels

    def load_label(self, label):
        self.soft_labels = label


class TRADES:
    """TRADES adversarial training (Zhang et al.)."""

    def __init__(self, num_samples=50000, num_classes=10, momentum=0.9, es=90,
                 step_size=0.003, epsilon=0.031, perturb_steps=10, norm='linf', beta=6.0):
        print('number samples: ', num_samples, 'num_classes: ', num_classes)
        self.momentum = momentum
        self.es = es
        self.step_size = step_size
        self.epsilon = epsilon
        self.perturb_steps = perturb_steps
        self.norm = norm
        self.beta = beta

    def __call__(self, x_natural, y, index, epoch, model, optimizer, weight):
        criterion_kl = nn.KLDivLoss(reduction='batchmean')
        model.eval()
        logits = model(x_natural).detach()

        def attack_loss(logits_adv):
            return criterion_kl(F.log_softmax(logits_adv, dim=1),
                                F.softmax(logits, dim=1) + 1e-6)

        x_adv = pgd_attack(model, x_natural, attack_loss,
                           self.epsilon, self.step_size, self.perturb_steps, self.norm)

        model.train()
        optimizer.zero_grad()

        logits = model(x_natural)
        logits_adv = model(x_adv)
        loss_natural = F.cross_entropy(logits, y)
        loss_robust = criterion_kl(F.log_softmax(logits_adv, dim=1),
                                   F.softmax(logits, dim=1) + 1e-6)
        loss = loss_natural + self.beta * loss_robust
        return loss


class MART:
    """MART adversarial training (Wang et al.)."""

    def __init__(self, num_samples=50000, num_classes=10, momentum=0.9, es=90,
                 step_size=0.003, epsilon=0.031, perturb_steps=10, norm='linf', beta=6.0):
        self.momentum = momentum
        self.es = es
        self.step_size = step_size
        self.epsilon = epsilon
        self.perturb_steps = perturb_steps
        self.norm = norm
        self.beta = beta

    def __call__(self, x_natural, y, index, epoch, model, optimizer, weight):
        model.eval()
        batch_size = len(x_natural)
        kl = nn.KLDivLoss(reduction='none')

        def attack_loss(logits_adv):
            return F.cross_entropy(logits_adv, y)

        x_adv = pgd_attack(model, x_natural, attack_loss,
                           self.epsilon, self.step_size, self.perturb_steps, self.norm)

        model.train()
        optimizer.zero_grad()

        logits_adv = model(x_adv)
        logits = model(x_natural)

        adv_probs = F.softmax(logits_adv, dim=1)
        tmp1 = torch.argsort(adv_probs, dim=1)[:, -2:]
        new_y = torch.where(tmp1[:, -1] == y, tmp1[:, -2], tmp1[:, -1])
        loss_adv = F.cross_entropy(logits_adv, y) + F.nll_loss(
            torch.log(1.0001 - adv_probs + 1e-12), new_y)

        nat_probs = F.softmax(logits, dim=1)
        true_probs = torch.gather(nat_probs, 1, (y.unsqueeze(1)).long()).squeeze()
        loss_robust = (1.0 / batch_size) * torch.sum(
            torch.sum(kl(torch.log(adv_probs + 1e-12), nat_probs + 1e-12), dim=1) * (1.0000001 - true_probs))
        loss = loss_adv + float(self.beta) * loss_robust
        return loss


class PGD_Relearning:
    """PGD with Relearning relearning (our method)."""

    def __init__(self, num_samples=50000, targets=None, num_classes=10, gamma=0.5,
                 momentum=0.9, es=90, step_size=0.003, epsilon=0.031,
                 perturb_steps=10, norm='linf'):
        print('number samples: ', num_samples, 'num_classes: ', num_classes)
        print(len(targets))
        self.soft_labels_end = torch.nn.functional.one_hot(
            torch.tensor(targets), num_classes=num_classes).to(torch.float).cuda(non_blocking=True)
        self.momentum = momentum
        self.es = es
        self.step_size = step_size
        self.epsilon = epsilon
        self.perturb_steps = perturb_steps
        self.norm = norm
        self.ce = SmoothCrossEntropyLoss(reduction='mean', smoothing=0.1)
        self.gamma = gamma
        print("parameters:")
        print(self.gamma, self.momentum, self.epsilon)

    def __call__(self, x_natural, y, index, epoch, model, optimizer, weight):
        model.eval()
        with torch.no_grad():
            logits = model(x_natural)

        if epoch >= self.es:
            soft_labels_batch = self.soft_labels_end[index] / self.soft_labels_end[index].sum(1, keepdim=True)

            def attack_loss(logits_adv):
                return self.ce(logits_adv, y) + weight * (
                    (F.softmax(logits_adv, dim=1) - soft_labels_batch) ** 2).mean()
        else:
            def attack_loss(logits_adv):
                return self.ce(logits_adv, y)

        x_adv = pgd_attack(model, x_natural, attack_loss,
                           self.epsilon, self.step_size, self.perturb_steps, self.norm)

        model.train()
        optimizer.zero_grad()

        logits_adv = model(x_adv)
        if epoch >= self.es:
            loss = self.ce(logits_adv, y) + weight * (
                (F.softmax(logits_adv, dim=1) - soft_labels_batch) ** 2).mean()
        else:
            loss = self.ce(logits_adv, y)

        if epoch >= self.es:
            prob = F.softmax(logits.detach(), dim=1)
            prob_adv = F.softmax(logits_adv.detach(), dim=1)
            prob_merge = prob * self.gamma + prob_adv * (1 - self.gamma)
            self.soft_labels_end[index] = (self.momentum * self.soft_labels_end[index] +
                                           (1 - self.momentum) * prob_merge)

        return loss

    def save_label(self):
        return self.soft_labels_end

    def load_label(self, label):
        self.soft_labels_end = label


class TRADES_Relearning:
    """TRADES with Relearning relearning (our method)."""

    def __init__(self, num_samples=50000, targets=None, num_classes=10, gamma=0.5,
                 momentum=0.9, es=90, step_size=0.003, epsilon=0.031,
                 perturb_steps=10, norm='linf', beta=6.0):
        print('number samples: ', num_samples, 'num_classes: ', num_classes)
        self.soft_labels_end = torch.nn.functional.one_hot(
            torch.tensor(targets), num_classes=num_classes).to(torch.float).cuda(non_blocking=True)
        self.momentum = momentum
        self.es = es
        self.step_size = step_size
        self.epsilon = epsilon
        self.perturb_steps = perturb_steps
        self.norm = norm
        self.beta = beta
        self.gamma = gamma
        self.ce = SmoothCrossEntropyLoss(reduction='mean', smoothing=0.1)

    def __call__(self, x_natural, y, index, epoch, model, optimizer, weight):
        criterion_kl = nn.KLDivLoss(reduction='batchmean')
        model.eval()
        with torch.no_grad():
            logits = model(x_natural)

        if epoch >= self.es:
            soft_labels_batch = self.soft_labels_end[index] / self.soft_labels_end[index].sum(1, keepdim=True)

            def attack_loss(logits_adv):
                loss_kl = criterion_kl(F.log_softmax(logits_adv, dim=1),
                                       F.softmax(logits, dim=1) + 1e-6)
                return self.beta * loss_kl + weight * (
                    (F.softmax(logits_adv, dim=1) - soft_labels_batch) ** 2).mean()
        else:
            def attack_loss(logits_adv):
                return criterion_kl(F.log_softmax(logits_adv, dim=1),
                                    F.softmax(logits, dim=1) + 1e-6)

        x_adv = pgd_attack(model, x_natural, attack_loss,
                           self.epsilon, self.step_size, self.perturb_steps, self.norm)

        model.train()
        optimizer.zero_grad()

        logits = model(x_natural)
        logits_adv = model(x_adv)
        loss_natural = self.ce(logits, y)
        loss_robust = criterion_kl(F.log_softmax(logits_adv, dim=1),
                                   F.softmax(logits, dim=1) + 1e-6)
        if epoch >= self.es:
            loss = loss_natural + self.beta * loss_robust + weight * (
                (F.softmax(logits_adv, dim=1) - soft_labels_batch) ** 2).mean()
        else:
            loss = loss_natural + self.beta * loss_robust

        if epoch >= self.es:
            prob = F.softmax(logits.detach(), dim=1)
            prob_adv = F.softmax(logits_adv.detach(), dim=1)
            prob_merge = prob * self.gamma + prob_adv * (1 - self.gamma)
            self.soft_labels_end[index] = (self.momentum * self.soft_labels_end[index] +
                                           (1 - self.momentum) * prob_merge)

        return loss
    
    def save_label(self):
        return self.soft_labels_end

    def load_label(self, label):
        self.soft_labels_end = label

class MART_Relearning:
    """MART with Relearning relearning (our method)."""

    def __init__(self, num_samples=50000, targets=None, num_classes=10, gamma=0.5,
                 momentum=0.9, es=90, step_size=0.003, epsilon=0.031,
                 perturb_steps=10, norm='linf', beta=6.0):
        self.soft_labels_end = torch.nn.functional.one_hot(
            torch.tensor(targets), num_classes=num_classes).to(torch.float).cuda(non_blocking=True)
        self.momentum = momentum
        self.es = es
        self.step_size = step_size
        self.epsilon = epsilon
        self.perturb_steps = perturb_steps
        self.norm = norm
        self.beta = beta
        self.ce = SmoothCrossEntropyLoss(reduction='mean', smoothing=0.1)
        self.gamma = gamma

    def __call__(self, x_natural, y, index, epoch, model, optimizer, weight):
        model.eval()
        batch_size = len(x_natural)
        kl = nn.KLDivLoss(reduction='none')

        if epoch >= self.es:
            soft_labels_batch = self.soft_labels_end[index] / self.soft_labels_end[index].sum(1, keepdim=True)

            def attack_loss(logits_adv):
                return self.ce(logits_adv, y) + weight * (
                    (F.softmax(logits_adv, dim=1) - soft_labels_batch) ** 2).mean()
        else:
            def attack_loss(logits_adv):
                return self.ce(logits_adv, y)

        x_adv = pgd_attack(model, x_natural, attack_loss,
                           self.epsilon, self.step_size, self.perturb_steps, self.norm)

        model.train()
        optimizer.zero_grad()

        logits_adv = model(x_adv)
        logits = model(x_natural)

        adv_probs = F.softmax(logits_adv, dim=1)
        tmp1 = torch.argsort(adv_probs, dim=1)[:, -2:]
        new_y = torch.where(tmp1[:, -1] == y, tmp1[:, -2], tmp1[:, -1])
        loss_adv = self.ce(logits_adv, y) + F.nll_loss(
            torch.log(1.0001 - adv_probs + 1e-12), new_y)

        nat_probs = F.softmax(logits, dim=1)
        true_probs = torch.gather(nat_probs, 1, (y.unsqueeze(1)).long()).squeeze()
        loss_robust = (1.0 / batch_size) * torch.sum(
            torch.sum(kl(torch.log(adv_probs + 1e-12), nat_probs + 1e-12), dim=1) * (1.0000001 - true_probs))

        if epoch >= self.es:
            loss = loss_adv + float(self.beta) * loss_robust + weight * (
                (F.softmax(logits_adv, dim=1) - soft_labels_batch) ** 2).mean()
        else:
            loss = loss_adv + float(self.beta) * loss_robust

        if epoch >= self.es:
            prob = F.softmax(logits.detach(), dim=1)
            prob_adv = F.softmax(logits_adv.detach(), dim=1)
            prob_merge = prob * self.gamma + prob_adv * (1 - self.gamma)
            self.soft_labels_end[index] = (self.momentum * self.soft_labels_end[index] +
                                           (1 - self.momentum) * prob_merge)

        return loss

    def save_label(self):
        return self.soft_labels_end

    def load_label(self, label):
        self.soft_labels_end = label
