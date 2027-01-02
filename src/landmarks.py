import numpy as np

MAX_RATIO = 4.0

def center(hands):
    return hands - hands[:, 0:1, :]

def palm_size(hands):
    return np.linalg.norm(hands[:, 9] - hands[:, 0], axis=1)

def is_valid(hands):
    spread = np.linalg.norm(center(hands), axis=2).max(axis=1)
    return spread / palm_size(hands) <= MAX_RATIO

def normalize(hands):
    return center(hands) / palm_size(hands)[:, None, None]

def normalize_pairs(pairs):
    origin = (pairs[:, 0, 0] + pairs[:, 1, 0]) / 2
    scale = (palm_size(pairs[:, 0]) + palm_size(pairs[:, 1])) / 2
    return (pairs - origin[:, None, None, :]) / scale[:, None, None, None]
