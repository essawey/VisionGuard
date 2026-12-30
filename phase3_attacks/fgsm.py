"""Fast Gradient Sign Method (Task 04-C).

    x_adv = clip(x + epsilon * sign(gradient of the loss), 0, 1)

The gradient goes through the full model: normalisation and network.
"""
import torch


def wrong_direction(model, x, y):
    """One number per image. It goes up when the answer becomes more wrong.

    A defect (y = 1) should get a lower logit, a good board (y = 0) a higher one.
    With one output, this has the same gradient sign as the cross-entropy loss. But the
    cross-entropy gradient can become 0 when the model is very sure, and this one cannot.
    """
    return (1 - 2 * y) * model.logits(x)


def image_gradient(model, x, y):
    """Gradient of wrong_direction for each image, and its value."""
    x = x.detach().requires_grad_(True)
    value = wrong_direction(model, x, y)
    gradient = torch.autograd.grad(value.sum(), x)[0]
    return gradient, value.detach()


def fgsm(model, x, y, eps):
    """One step of size eps for every pixel. eps is in [0, 1] pixels, such as 4 / 255."""
    gradient, _ = image_gradient(model, x, y)
    return (x + eps * gradient.sign()).clamp(0, 1).detach()
