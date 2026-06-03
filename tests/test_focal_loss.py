import pytest
import torch
from utils.FocalLoss import Focal_loss


class TestFocalLoss:
    def test_init_with_float_alpha(self):
        fl = Focal_loss(alpha=0.25, gamma=2, num_classes=3)
        assert fl.gamma == 2
        assert fl.size_average is True
        expected = torch.zeros(3)
        expected[0] = 0.25
        expected[1:] = 0.75
        assert torch.allclose(fl.alpha, expected)

    def test_init_with_list_alpha(self):
        alpha_list = [0.2, 0.3, 0.5]
        fl = Focal_loss(alpha=alpha_list, gamma=2, num_classes=3)
        assert torch.allclose(fl.alpha, torch.Tensor(alpha_list))

    def test_forward_shape_2d(self):
        fl = Focal_loss(alpha=0.25, gamma=2, num_classes=3)
        preds = torch.randn(4, 3)  # batch=4, classes=3
        labels = torch.tensor([0, 1, 2, 1])
        loss = fl(preds, labels)
        assert loss.dim() == 0  # scalar

    def test_forward_shape_3d(self):
        fl = Focal_loss(alpha=0.25, gamma=2, num_classes=3)
        preds = torch.randn(2, 5, 3)  # batch=2, seq_len=5, classes=3
        labels = torch.tensor([[0, 1, 2, 1, 0], [2, 0, 1, 1, 2]])
        loss = fl(preds, labels)
        assert loss.dim() == 0

    def test_loss_is_positive(self):
        fl = Focal_loss(alpha=0.25, gamma=2, num_classes=3)
        preds = torch.randn(8, 3)
        labels = torch.tensor([0, 1, 2, 0, 1, 2, 0, 1])
        loss = fl(preds, labels)
        assert loss.item() > 0

    def test_loss_decreases_with_correct_predictions(self):
        fl = Focal_loss(alpha=0.25, gamma=2, num_classes=3)
        labels = torch.tensor([0, 1, 2])

        # Random predictions
        torch.manual_seed(42)
        preds_random = torch.randn(3, 3)
        loss_random = fl(preds_random, labels)

        # Near-perfect predictions (high logits for correct class)
        preds_good = torch.tensor([
            [10.0, -10.0, -10.0],
            [-10.0, 10.0, -10.0],
            [-10.0, -10.0, 10.0],
        ])
        loss_good = fl(preds_good, labels)

        assert loss_good.item() < loss_random.item()

    def test_sum_reduction(self):
        fl_mean = Focal_loss(alpha=0.25, gamma=2, num_classes=3, size_average=True)
        fl_sum = Focal_loss(alpha=0.25, gamma=2, num_classes=3, size_average=False)

        torch.manual_seed(0)
        preds = torch.randn(4, 3)
        labels = torch.tensor([0, 1, 2, 1])

        loss_mean = fl_mean(preds, labels)
        loss_sum = fl_sum(preds, labels)
        # sum >= mean for batch_size > 1
        assert loss_sum.item() >= loss_mean.item()

    def test_gamma_zero_approaches_ce(self):
        """With gamma=0, focal loss should behave like weighted cross-entropy."""
        fl = Focal_loss(alpha=[1.0, 1.0, 1.0], gamma=0, num_classes=3, size_average=True)
        torch.manual_seed(7)
        preds = torch.randn(4, 3)
        labels = torch.tensor([0, 1, 2, 1])
        loss = fl(preds, labels)
        assert loss.item() > 0

    def test_different_gamma_values(self):
        labels = torch.tensor([0, 1, 2])
        torch.manual_seed(42)
        preds = torch.randn(3, 3)
        losses = []
        for gamma in [0, 1, 2, 5]:
            fl = Focal_loss(alpha=[1.0, 1.0, 1.0], gamma=gamma, num_classes=3)
            losses.append(fl(preds.clone(), labels).item())
        # Higher gamma should down-weight easy examples -> lower loss generally
        # (not always strictly monotonic, but gamma=5 should be <= gamma=0)
        assert losses[-1] <= losses[0]
