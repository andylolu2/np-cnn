from math import ceil, floor
from typing import Iterator

import numpy as np
from torchvision.datasets import MNIST


def same_pad(x: np.ndarray, window_size: tuple[int, int]):
    kH, kW = window_size
    left_pad, right_pad = floor((kW - 1) / 2), ceil((kW - 1) / 2)
    up_pad, down_pad = floor((kH - 1) / 2), ceil((kH - 1) / 2)
    x = np.pad(
        x,
        [(0, 0), (up_pad, down_pad), (left_pad, right_pad), (0, 0)],
        constant_values=0,
    )
    return x


def conv(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Convolution forward

    x: [B H W Cin]
    w: [kH kW Cin Cout]

    returns [B H-kH+1 W-kW+1 Cout]

    Impl: [B H W kHxkWxCin] @ [kHxkWxCin, Cout] => [B H W Cout]
                x_                  w_                  y
    """
    kH, kW, Cin, Cout = w.shape
    # [B H W Cin kH kW]
    x_ = np.lib.stride_tricks.sliding_window_view(x, (kH, kW), (1, 2))
    B, H, W, Cin, _, _ = x_.shape
    x_ = np.transpose(x_, axes=(0, 1, 2, 4, 5, 3)).reshape((B * H * W, kH * kW * Cin))
    w_ = w.reshape(kH * kW * Cin, Cout)
    return (x_ @ w_).reshape(B, H, W, Cout)


def conv_fwd(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    kH, kW, Cin, Cout = w.shape
    x = same_pad(x, (kH, kW))
    return conv(x, w)


def conv_bwd(
    x: np.ndarray, w: np.ndarray, dLdy: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Returns dLdx and dLdw

    x: [B H W Cin]
    w: [kH kW Cin Cout]
    dLdy: [B H W Cout]

    Returns:
        dLdx [B H W Cin] = conv([B H W Cout], [kH kW Cout Cin])
        dLdw [kH kW Cin Cout] = transpose(conv([Cout H+kH-1 W+kW-1 B], [H W B Cin]))
                              = transpose(conv([Cin H+kH-1 W+kW-1 B], [H W B Cout]))
    """
    kH, kW, _, _ = w.shape

    dLdy_ = same_pad(dLdy, (kH, kW))
    dLdx = conv(dLdy_, w[::-1, ::-1].transpose(0, 1, 3, 2))

    x_ = same_pad(x, (kH, kW))
    dLdw = conv(x_.transpose(3, 1, 2, 0), dLdy.transpose(1, 2, 0, 3)).transpose(
        1, 2, 0, 3
    )
    return dLdx, dLdw


def relu_fwd(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0)


def relu_bwd(x: np.ndarray, dLdy: np.ndarray) -> np.ndarray:
    return dLdy * (x > 0)


def linear_fwd(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    # [B Din] @ [Din Dout]
    return x @ w


def linear_bwd(
    x: np.ndarray, w: np.ndarray, dLdy: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    dLdx = dLdy @ w.T
    dLdw = x.T @ dLdy
    return dLdx, dLdw


def ce_fwd(y_pred: np.ndarray, y_target: np.ndarray) -> tuple[float, float]:
    """
    P = softmax(logits)
    L = -log(P[target_idx])
    """
    B = y_target.shape[0]
    y_pred_exp = np.exp(y_pred)
    y_pred = y_pred_exp / y_pred_exp.sum(-1, keepdims=True)
    ce_loss = -np.sum(np.log(y_pred[np.arange(B), y_target])).item()
    acc = np.mean(np.argmax(y_pred, axis=-1) == y_target).item()
    return ce_loss, acc


def ce_bwd(y_pred: np.ndarray, y_target: np.ndarray):
    B = y_target.shape[0]
    y_pred_exp = np.exp(y_pred)
    y_pred = y_pred_exp / y_pred_exp.sum(-1, keepdims=True)
    p = np.zeros_like(y_pred)
    p[np.arange(B), y_target] = 1
    return p - y_pred


def load_data_iterator(
    batch_size: int, num_datapoints: int | None
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    dataset = MNIST(root="./data", download=True)
    images = np.array([np.array(img)[:, :, None] for img, _ in dataset])
    labels = np.array([label for _, label in dataset])
    images = (images - 127.5) / 127.5

    order = np.random.permutation(len(images))
    images, labels = images[order[:num_datapoints]], labels[order[:num_datapoints]]

    while True:
        order = np.random.permutation(len(images))
        images, labels = images[order], labels[order]
        idx = 0
        while idx + batch_size < len(images):
            yield images[idx : idx + batch_size], labels[idx : idx + batch_size]
            idx += batch_size


def fwd_bwd(
    x: np.ndarray, y: np.ndarray, params: tuple[np.ndarray, ...]
) -> tuple[float, float, tuple[np.ndarray, ...]]:
    w_conv, w_lin = params
    # fwd
    x_conv = conv_fwd(x, w_conv)
    B, H, W, C = x_conv.shape
    x_conv = x_conv.reshape(B, H * W * C)
    x_relu = relu_fwd(x_conv)
    x_lin = linear_fwd(x_relu, w_lin)
    ce_loss, acc = ce_fwd(x_lin, y)

    # bwd
    dLdx_lin = ce_bwd(x_lin, y)
    dLdx_relu, dLdw_lin = linear_bwd(x_relu, w_lin, dLdx_lin)
    dLdx_conv = relu_bwd(x_conv, dLdx_relu)
    dLdx_conv = dLdx_conv.reshape(B, H, W, C)
    dLdx, dLdw_conv = conv_bwd(x, w_conv, dLdx_conv)
    return ce_loss, acc, (dLdw_conv, dLdw_lin)


def sgd(
    params: tuple[np.ndarray, ...], dparams: tuple[np.ndarray, ...], lr: float
) -> tuple[np.ndarray, ...]:
    for p, dp in zip(params, dparams, strict=True):
        p += lr * dp
    return params


def init_parms() -> tuple[np.ndarray, ...]:
    w_conv = np.random.randn(3, 3, 1, 1) / 3**0.5
    w_lin = np.random.randn(28 * 28, 10) / (10) ** 0.5
    return (w_conv, w_lin)


if __name__ == "__main__":
    data_iterator = load_data_iterator(batch_size=16, num_datapoints=None)
    params = init_parms()

    buffer_size = 100
    ce_losses: list[float | None] = [None for _ in range(buffer_size)]
    accs: list[float | None] = [None for _ in range(buffer_size)]
    for i in range(1, 10001):
        x, y = next(data_iterator)
        ce_loss, acc, dparams = fwd_bwd(x, y, params)
        params = sgd(params, dparams, lr=1e-3)
        ce_losses[i % buffer_size] = ce_loss
        accs[i % buffer_size] = acc
        if i % 1000 == 0:
            avg_loss = np.mean([item for item in ce_losses if item is not None]).item()
            avg_acc = np.mean([item for item in accs if item is not None]).item()
            print(f"Step {i}: {avg_loss=} {avg_acc=:%}")
