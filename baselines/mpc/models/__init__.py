"""Activations used in the original window and single-field fits."""

from torch import nn


def activation(name):
    return {"relu": nn.ReLU, "tanh": nn.Tanh}[name]()
