import unittest

import torch

from trainers.drla import local_region_losses, target_in_topk
from utils.drla_config import make_parser, setup_cfg


class DrLaLossTests(unittest.TestCase):
    def test_training_defaults(self):
        cfg = setup_cfg(make_parser().parse_args([]))
        self.assertEqual(cfg.TRAINER.NAME, "DrLa")
        method = cfg.TRAINER.DRLA
        self.assertEqual(
            (method.OOD_BOTTOM_K, method.ID_TOP_K, method.LOCAL_OOD_LOSS_WEIGHT,
             method.GEB_AUX_LOSS_WEIGHT, method.EFFICACY_MARGIN),
            (800, 200, 0.1, 10.0, 0.6),
        )

    def test_near_ood_region_selection(self):
        scores = torch.tensor([[0.6, 0.3, 0.1], [0.2, 0.3, 0.5], [0.3, 0.1, 0.6]])
        labels = torch.tensor([0, 0, 1])
        self.assertEqual(target_in_topk(-scores, labels, 1).tolist(), [False, True, True])

    def test_local_losses_and_gradients(self):
        for dtype in (torch.float16, torch.float32):
            with self.subTest(dtype=dtype):
                tuned = torch.tensor(
                    [[0.8, 0.15, 0.05], [0.1, 0.1, 0.8], [0.3, 0.6, 0.1]],
                    dtype=dtype, requires_grad=True,
                )
                reference = torch.tensor(
                    [[0.1, 0.2, 0.7], [0.7, 0.2, 0.1], [0.1, 0.1, 0.8]], dtype=dtype,
                )
                uniform = torch.ones(tuned.shape) / tuned.size(1)
                du = (uniform - tuned).abs().sum(1)
                dr = (reference - tuned).abs().sum(1)
                u = torch.cat((du[:, None], dr[:, None]), dim=1).softmax(1)[:, :1]
                targets = (1 - u) * uniform + u * reference
                expected_ood = -(targets * (tuned + 1e-6).log()).sum(1).mean()

                weights = u.squeeze(1) - u.mean()
                n = tuned.size(0)
                expected_aux = (
                    (weights * (dr - dr.mean())).sum() / (n - 1)
                    - (weights * (du - du.mean())).sum() / (n - 1)
                    + dr.mean() - 0.6
                ).relu()
                self.assertGreater(expected_aux.item(), 0)
                actual = local_region_losses(tuned, reference, 0.6)
                for loss, expected in zip(actual, (expected_ood, expected_aux)):
                    torch.testing.assert_close(loss, expected)
                    torch.testing.assert_close(
                        torch.autograd.grad(loss, tuned, retain_graph=True)[0],
                        torch.autograd.grad(expected, tuned, retain_graph=True)[0],
                    )


if __name__ == "__main__":
    unittest.main()
