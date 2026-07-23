import os
import math
import argparse
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim import lr_scheduler
import torchvision.transforms as transforms

from models import wideresnetwithswish, ResNet18
from loss import PGD, PGD_Relearning, PGD_TE, TRADES, TRADES_Relearning, MART, MART_Relearning
from dataset import CIFAR10, CIFAR100, SVHN

os.environ['CUDA_VISIBLE_DEVICES'] = '0'


# ---------------------------------------------------------------------------
#  Utility helpers
# ---------------------------------------------------------------------------

def sigmoid_rampup(current, start_es, end_es):
    """Exponential rampup from https://arxiv.org/abs/1610.02242"""
    if current < start_es:
        return 0.0
    if current > end_es:
        return 1.0
    phase = 1.0 - (current - start_es) / (end_es - start_es)
    return math.exp(-5.0 * phase * phase)


def ema_update(wa_model, model, global_step, decay_rate=0.995, warmup_steps=0, dynamic_decay=True):
    """Exponential model weight averaging update."""
    factor = int(global_step >= warmup_steps)
    if dynamic_decay:
        delta = global_step - warmup_steps
        decay = min(decay_rate, (1. + delta) / (10. + delta)) if 10. + delta != 0 else decay_rate
    else:
        decay = decay_rate
    decay *= factor

    for p_swa, p_model in zip(wa_model.parameters(), model.parameters()):
        p_swa.data *= decay
        p_swa.data += p_model.data * (1 - decay)


@torch.no_grad()
def update_bn(avg_model, model):
    """Update batch normalization layers of avg_model from model."""
    avg_model.eval()
    model.eval()
    for module1, module2 in zip(avg_model.modules(), model.modules()):
        if isinstance(module1, torch.nn.modules.batchnorm._BatchNorm):
            module1.running_mean = module2.running_mean
            module1.running_var = module2.running_var
            module1.num_batches_tracked = module2.num_batches_tracked


def save_checkpoint(model, wa_model, model_dir, suffix, args):
    """Save model (and optionally WA model) checkpoint."""
    tag = f'{args.loss_type}-{args.model}-{args.dataset}'
    if args.wa and wa_model is not None:
        torch.save(wa_model.state_dict(),
                   os.path.join(model_dir, f'{tag}-wa_{suffix}.pt'))
    torch.save(model.state_dict(),
               os.path.join(model_dir, f'{tag}-{suffix}.pt'))


# ---------------------------------------------------------------------------
#  Dataset loading
# ---------------------------------------------------------------------------

def _make_dataloaders(dataset_cls, root, num_class, args,
                      train_transform, test_transform,
                      svhn_split=None):
    """Shared dataset + dataloader factory to reduce duplication."""
    if svhn_split is not None:
        train_dataset = dataset_cls(root=root, split='train', download=True,
                                    transform=train_transform)
        test_dataset = dataset_cls(root=root, split='test', download=True,
                                   transform=test_transform)
    else:
        train_dataset = dataset_cls(root=root, train=True, download=True,
                                    transform=train_transform)
        test_dataset = dataset_cls(root=root, train=False, download=True,
                                   transform=test_transform)

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4)
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4)
    return train_dataset, test_dataset, train_loader, test_loader


def get_dataset(args):
    """Return datasets and dataloaders for the chosen dataset."""
    # CIFAR: crop + horizontal flip is standard
    cifar_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(0.5),
        transforms.ToTensor(),
    ])
    # SVHN: no horizontal flip — digits are not flip-invariant
    svhn_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
    ])
    test_transform = transforms.Compose([transforms.ToTensor()])

    if args.dataset == 'cifar10':
        train_ds, test_ds, train_dl, test_dl = _make_dataloaders(
            CIFAR10, './data/cifar10', 10, args,
            cifar_transform, test_transform)
        num_class = 10
    elif args.dataset == 'cifar100':
        train_ds, test_ds, train_dl, test_dl = _make_dataloaders(
            CIFAR100, './data/cifar100', 100, args,
            cifar_transform, test_transform)
        num_class = 100
    elif args.dataset == 'svhn':
        train_ds, test_ds, train_dl, test_dl = _make_dataloaders(
            SVHN, './data/svhn', 10, args,
            svhn_transform, test_transform, svhn_split=True)
        num_class = 10
    else:
        raise ValueError(f'Unknown dataset: {args.dataset}')

    return train_ds, test_ds, train_dl, test_dl, num_class


# ---------------------------------------------------------------------------
#  Training
# ---------------------------------------------------------------------------

def train(args, model, device, train_loader, criterion, optimizer, epoch, weight):
    model.train()
    print('Train Epoch: {}\treg_weight: {:.4f}'.format(epoch, weight))
    for batch_idx, (data, target, index) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        loss = criterion(data, target, index, epoch, model, optimizer, weight)
        loss.backward()
        optimizer.step()
        if batch_idx % args.log_interval == 0:
            print('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
                epoch, batch_idx * len(data), len(train_loader.dataset),
                100. * batch_idx / len(train_loader), loss.item()))


def train_wa(args, wa_model, model, device, train_loader, criterion, optimizer, epoch, weight):
    model.train()
    update_steps = int(np.floor(50000 / args.batch_size) + 1)
    warmup_steps = 0.025 * 200 * update_steps
    update_iter = 0
    print('Train Epoch: {}\treg_weight: {:.4f}'.format(epoch, weight))
    for batch_idx, (data, target, index) in enumerate(train_loader):
        update_iter += 1
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        loss = criterion(data, target, index, epoch, model, optimizer, weight)
        loss.backward()
        optimizer.step()
        global_step = (epoch - 1) * update_steps + update_iter
        ema_update(wa_model, model, global_step, decay_rate=0.995,
                   warmup_steps=warmup_steps, dynamic_decay=True)
        if batch_idx % args.log_interval == 0:
            print('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
                epoch, batch_idx * len(data), len(train_loader.dataset),
                100. * batch_idx / len(train_loader), loss.item()))
    update_bn(wa_model, model)


# ---------------------------------------------------------------------------
#  Evaluation
# ---------------------------------------------------------------------------

def eval_test(model, device, test_loader):
    model.eval()
    test_loss = 0
    correct = 0
    with torch.no_grad():
        for data, target, _ in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            test_loss += F.cross_entropy(output, target, reduction='sum').item()
            pred = output.max(1, keepdim=True)[1]
            correct += pred.eq(target.view_as(pred)).sum().item()
    test_loss /= len(test_loader.dataset)
    print('Test: Average loss: {:.4f}, Accuracy: {}/{} ({:.0f}%)'.format(
        test_loss, correct, len(test_loader.dataset),
        100. * correct / len(test_loader.dataset)))
    return test_loss, correct / len(test_loader.dataset)


def eval_test_pgd(model, device, test_loader, args):
    model.eval()
    test_loss = 0
    correct = 0
    for data, target, _ in test_loader:
        data, target = data.to(device), target.to(device)
        if args.norm == 'linf':
            x_adv = data.detach() + torch.FloatTensor(*data.shape).uniform_(
                -args.epsilon, args.epsilon).cuda()
        elif args.norm == 'l2':
            x_adv = data.detach() + 0.001 * torch.randn(data.shape).cuda().detach()
        for _ in range(args.num_steps * 2):
            x_adv.requires_grad_()
            with torch.enable_grad():
                loss = F.cross_entropy(model(x_adv), target)
            grad = torch.autograd.grad(loss, [x_adv])[0]
            if args.norm == 'linf':
                x_adv = x_adv.detach() + args.step_size * torch.sign(grad.detach())
                x_adv = torch.min(torch.max(x_adv, data - args.epsilon),
                                  data + args.epsilon)
            elif args.norm == 'l2':
                g_norm = torch.norm(grad.view(grad.shape[0], -1), dim=1).view(-1, 1, 1, 1)
                scaled_grad = grad.detach() / (g_norm.detach() + 1e-10)
                x_adv = data + (x_adv.detach() + args.step_size * scaled_grad - data).view(
                    data.size(0), -1).renorm(p=2, dim=0, maxnorm=args.epsilon).view_as(data)
            x_adv = torch.clamp(x_adv, 0.0, 1.0)
        with torch.no_grad():
            output = model(x_adv)
            test_loss += F.cross_entropy(output, target, reduction='sum').item()
            pred = output.max(1, keepdim=True)[1]
            correct += pred.eq(target.view_as(pred)).sum().item()
    test_loss /= len(test_loader.dataset)
    print('Test PGD: Average loss: {:.4f}, Accuracy: {}/{} ({:.0f}%)'.format(
        test_loss, correct, len(test_loader.dataset),
        100. * correct / len(test_loader.dataset)))
    return test_loss, correct / len(test_loader.dataset)


# ---------------------------------------------------------------------------
#  Criterion factory
# ---------------------------------------------------------------------------

_CRITERION_COMMON = ['step_size', 'epsilon', 'perturb_steps', 'norm']

def _criterion_kwargs(args, **extra):
    """Build the kwargs dict shared by all criterion constructors."""
    kw = {k: getattr(args, k) for k in _CRITERION_COMMON}
    kw.update(num_samples=len(args._train_dataset),
              num_classes=args._num_class,
              momentum=args.te_alpha,
              es=args.start_es)
    kw.update(extra)
    return kw


def build_criterion(args):
    """Instantiate the loss criterion from command-line args."""
    ds = args._train_dataset
    nc = args._num_class

    if args.loss_type == 'at':
        return PGD(num_samples=len(ds), num_classes=nc,
                   momentum=args.te_alpha, step_size=args.step_size,
                   epsilon=args.epsilon, perturb_steps=args.num_steps,
                   norm=args.norm, es=args.start_es)

    elif args.loss_type == 'at_te':
        return PGD_TE(num_samples=len(ds), num_classes=nc,
                      momentum=args.te_alpha, step_size=args.step_size,
                      epsilon=args.epsilon, perturb_steps=args.num_steps,
                      norm=args.norm, es=args.start_es)

    elif args.loss_type == 'at_relearning':
        return PGD_Relearning(num_samples=len(ds), targets=ds.targets,
                       num_classes=nc, gamma=args.gamma,
                       momentum=args.te_alpha, step_size=args.step_size,
                       epsilon=args.epsilon, perturb_steps=args.num_steps,
                       norm=args.norm, es=args.start_es)

    elif args.loss_type == 'trades':
        return TRADES(num_samples=len(ds), num_classes=nc,
                      momentum=args.te_alpha, step_size=args.step_size,
                      epsilon=args.epsilon, perturb_steps=args.num_steps,
                      norm=args.norm, es=args.start_es, beta=args.beta)

    elif args.loss_type == 'trades_relearning':
        return TRADES_Relearning(num_samples=len(ds), targets=ds.targets,
                          num_classes=nc, gamma=args.gamma,
                          momentum=args.te_alpha, step_size=args.step_size,
                          epsilon=args.epsilon, perturb_steps=args.num_steps,
                          norm=args.norm, es=args.start_es, beta=args.beta)

    elif args.loss_type == 'mart':
        return MART(num_samples=len(ds), num_classes=nc,
                    momentum=args.te_alpha, step_size=args.step_size,
                    epsilon=args.epsilon, perturb_steps=args.num_steps,
                    norm=args.norm, es=args.start_es, beta=args.beta)

    elif args.loss_type == 'mart_relearning':
        return MART_Relearning(num_samples=len(ds), targets=ds.targets,
                        num_classes=nc, gamma=args.gamma,
                        momentum=args.te_alpha, step_size=args.step_size,
                        epsilon=args.epsilon, perturb_steps=args.num_steps,
                        norm=args.norm, es=args.start_es, beta=args.beta)

    else:
        raise ValueError(f'Unknown loss type: {args.loss_type}')


# ---------------------------------------------------------------------------
#  Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Adversarial Training with Relearning')

    # Loss / training strategy
    parser.add_argument('--loss-type', type=str, default='at_relearning',
                        choices=['at', 'trades', 'at_relearning', 'at_te',
                                 'mart', 'mart_relearning'],
                        help='loss type for training')

    # Model & dataset
    parser.add_argument('--model', type=str, default='ResNet18')
    parser.add_argument('--dataset', type=str, default='cifar10',
                        choices=['cifar10', 'cifar100', 'svhn'])

    # Training hyper-params
    parser.add_argument('--batch-size', type=int, default=128,
                        help='input batch size for training')
    parser.add_argument('--epochs', type=int, default=200,
                        help='number of epochs to train')
    parser.add_argument('--weight-decay', '--wd', default=5e-4, type=float)
    parser.add_argument('--lr', type=float, default=0.1, help='learning rate')
    parser.add_argument('--lr-policy', type=str, default='step',
                        choices=['cosinew', 'step'])
    parser.add_argument('--lr-milestones', default=[100, 150],
                        help='milestones for lr decay')
    parser.add_argument('--momentum', type=float, default=0.9, help='SGD momentum')
    parser.add_argument('--no-cuda', action='store_true', default=False,
                        help='disables CUDA training')
    parser.add_argument('--optimizer', type=str, default='sgd')
    parser.add_argument('--seed', type=int, default=1, help='random seed')

    # Attack hyper-params
    parser.add_argument('--epsilon', default=8.0 / 255.0, help='perturbation bound')
    parser.add_argument('--num-steps', type=int, default=10,
                        help='number of PGD steps')
    parser.add_argument('--step-size', type=float, default=2.0 / 255.0,
                        help='PGD step size')
    parser.add_argument('--norm', type=str, default='linf', help='norm')
    parser.add_argument('--beta', type=float, default=6.0,
                        help='regularization (1/lambda in TRADES)')

    # Weight averaging
    parser.add_argument('--wa', type=int, default=0, help='enable weight averaging')

    # Relearning method config
    parser.add_argument('--te-alpha', default=0.9, type=float,
                        help='momentum term for self-adaptive training')
    parser.add_argument('--gamma', default=0.5, type=float,
                        help='gamma for Relearning merging')
    parser.add_argument('--start-es', default=90, type=int,
                        help='start epoch of relearning')
    parser.add_argument('--end-es', default=150, type=int,
                        help='end epoch of relearning')
    parser.add_argument('--reg-weight', default=30, type=float)

    # Logging & saving
    parser.add_argument('--save-all', type=int, default=0,
                        help='save all checkpoints')
    parser.add_argument('--log-interval', type=int, default=100,
                        help='batches between training log lines')
    parser.add_argument('--model-dir',
                        default='./model-cifar-resnet18_at_relearning_wa_b128_lr01_e300_additional',
                        help='directory for saving checkpoints')
    parser.add_argument('--save-freq', '-s', default=1, type=int,
                        help='checkpoint save frequency')

    args = parser.parse_args()
    print(args)

    use_cuda = not args.no_cuda and torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    print("Using device:", device)

    model_dir = args.model_dir
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)

    # ---- Data ----
    train_dataset, test_dataset, train_loader, test_loader, num_class = get_dataset(args)

    # Stash for criterion factory
    args._train_dataset = train_dataset
    args._num_class = num_class

    # ---- Model ----
    if args.model == 'wrn-28-10-swish':
        model = wideresnetwithswish(args.model, dataset=args.dataset,
                                    num_classes=num_class, device=device).to(device)
    elif args.model == 'ResNet18':
        model = ResNet18(num_classes=num_class).to(device)
    else:
        raise ValueError(f'Unknown model: {args.model}')

    wa_model = copy.deepcopy(model) if args.wa else None

    # ---- Criterion ----
    criterion = build_criterion(args)

    # ---- Optimizer ----
    if args.optimizer == 'sgd':
        def group_weight(model):
            group_decay = []
            group_no_decay = []
            for n, p in model.named_parameters():
                if 'batchnorm' in n:
                    group_no_decay.append(p)
                else:
                    group_decay.append(p)
            assert len(list(model.parameters())) == len(group_decay) + len(group_no_decay)
            return [dict(params=group_decay),
                    dict(params=group_no_decay, weight_decay=.0)]

        optimizer = optim.SGD(group_weight(model), lr=args.lr,
                              momentum=args.momentum,
                              weight_decay=args.weight_decay, nesterov=True)
    else:
        raise NotImplementedError(f'Optimizer {args.optimizer} not supported.')

    # ---- LR Scheduler ----
    if args.lr_policy == 'step':
        scheduler = lr_scheduler.MultiStepLR(optimizer, milestones=args.lr_milestones,
                                             gamma=0.1)
    elif args.lr_policy == 'cosinew':
        scheduler = lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr, pct_start=0.025,
                                            total_steps=int(args.epochs))
    else:
        raise NotImplementedError(f'LR policy {args.lr_policy} not supported.')

    # ---- Training loop ----
    best_acc = 0
    best_robust_acc = 0

    for epoch in range(1, args.epochs + 1):
        rampup_rate = sigmoid_rampup(epoch, args.start_es, args.end_es)
        weight = rampup_rate * args.reg_weight * num_class

        if args.wa:
            train_wa(args, wa_model, model, device, train_loader,
                     criterion, optimizer, epoch, weight)
        else:
            train(args, model, device, train_loader,
                  criterion, optimizer, epoch, weight)

        scheduler.step()

        # Evaluate
        print('=' * 64)
        eval_model = wa_model if args.wa else model
        _, acc = eval_test(eval_model, device, test_loader)
        _, robust_acc = eval_test_pgd(eval_model, device, test_loader, args)
        print('=' * 64)

        # Track best
        save_best = False
        if robust_acc > best_robust_acc:
            best_acc = acc
            best_robust_acc = robust_acc
            save_best = True
        elif robust_acc == best_robust_acc and acc > best_acc:
            best_acc = acc
            save_best = True

        if save_best:
            save_checkpoint(model, wa_model, model_dir,
                            f'best{epoch}', args)

        # Periodic checkpoint
        if epoch % args.save_freq == 0 or args.save_all:
            save_checkpoint(model, wa_model, model_dir,
                            f'epoch{epoch}', args)

    print('Best natural accuracy:', best_acc)
    print('Best robust accuracy:', best_robust_acc)
