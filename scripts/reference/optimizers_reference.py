"""Reference values for the RMSProp, AdaGrad, AdaDelta and Adamax optimizers.

Prints the parameter after each of three steps for one scalar weight 10.0 with the gradients
2.0, -1.0 and 0.5. `MoreOptimizersTest` holds the Kotlin optimizers to these numbers.

    python3 scripts/reference/optimizers_reference.py

The numbers are computed from the update rules as documented for `torch.optim.RMSprop`,
`Adagrad`, `Adadelta` and `Adamax` (https://pytorch.org/docs/stable/optim.html). When PyTorch
is installed, the script also runs the real optimizers and asserts that they agree; without
it, it says so and prints the rule-based values only.
"""
import math

W0 = 10.0
GRADS = [2.0, -1.0, 0.5]


def rmsprop(lr=0.1, alpha=0.9, eps=1e-8, momentum=0.0, weight_decay=0.0):
    w, v, buf, out = W0, 0.0, 0.0, []
    for g in GRADS:
        g = g + weight_decay * w
        v = alpha * v + (1 - alpha) * g * g
        d = g / (math.sqrt(v) + eps)
        if momentum > 0:
            buf = momentum * buf + d
            w -= lr * buf
        else:
            w -= lr * d
        out.append(w)
    return out


def adagrad(lr=0.1, lr_decay=0.0, eps=1e-10, initial_accumulator_value=0.0, weight_decay=0.0):
    w, s, out = W0, initial_accumulator_value, []
    for t, g in enumerate(GRADS, 1):
        g = g + weight_decay * w
        s += g * g
        w -= lr / (1 + (t - 1) * lr_decay) * g / (math.sqrt(s) + eps)
        out.append(w)
    return out


def adadelta(lr=1.0, rho=0.9, eps=1e-6, weight_decay=0.0):
    w, v, u, out = W0, 0.0, 0.0, []
    for g in GRADS:
        g = g + weight_decay * w
        v = rho * v + (1 - rho) * g * g
        d = math.sqrt(u + eps) / math.sqrt(v + eps) * g
        u = rho * u + (1 - rho) * d * d
        w -= lr * d
        out.append(w)
    return out


def adamax(lr=0.1, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
    w, m, u, out = W0, 0.0, 0.0, []
    for t, g in enumerate(GRADS, 1):
        g = g + weight_decay * w
        m = betas[0] * m + (1 - betas[0]) * g
        u = max(betas[1] * u, abs(g) + eps)
        w -= lr / (1 - betas[0] ** t) * m / u
        out.append(w)
    return out


CASES = [
    ("rmsprop", rmsprop, "RMSprop", dict(lr=0.1, alpha=0.9)),
    ("rmsprop momentum", rmsprop, "RMSprop", dict(lr=0.1, alpha=0.9, momentum=0.9)),
    ("rmsprop weight decay", rmsprop, "RMSprop", dict(lr=0.1, alpha=0.9, weight_decay=0.1)),
    ("adagrad", adagrad, "Adagrad", dict(lr=0.1)),
    ("adagrad lr decay", adagrad, "Adagrad", dict(lr=0.1, lr_decay=0.5)),
    ("adagrad initial accumulator", adagrad, "Adagrad", dict(lr=0.1, initial_accumulator_value=1.0)),
    ("adadelta", adadelta, "Adadelta", dict(lr=1.0, rho=0.9, eps=1e-6)),
    ("adamax", adamax, "Adamax", dict(lr=0.1)),
    ("adamax weight decay", adamax, "Adamax", dict(lr=0.1, weight_decay=0.1)),
]


def with_torch(name, kwargs):
    import torch

    w = torch.tensor([W0], dtype=torch.float64, requires_grad=True)
    opt = getattr(torch.optim, name)([w], **kwargs)
    out = []
    for g in GRADS:
        opt.zero_grad()
        w.grad = torch.tensor([g], dtype=torch.float64)
        opt.step()
        out.append(w.item())
    return out


if __name__ == "__main__":
    try:
        import torch  # noqa: F401

        have_torch = True
    except ImportError:
        have_torch = False
        print("# PyTorch is not installed: values below come from the update rules only")
    for label, rule, torch_name, kwargs in CASES:
        values = rule(**kwargs)
        if have_torch:
            reference = with_torch(torch_name, kwargs)
            assert all(abs(a - b) < 1e-9 for a, b in zip(values, reference)), (label, values, reference)
        print(f"{label}: " + ", ".join(repr(v) for v in values))
