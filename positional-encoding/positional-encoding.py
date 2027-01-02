import math
import numpy as np

def positional_encoding(seq_len, d_model, base=10000.0):
    """
    Return PE of shape (seq_len, d_model) using sin/cos formulation.
    Odd d_model -> last column is sin.
    """
    table = []
    for pos in range(seq_len):
        row = []
        for column in range(d_model):
            pair = column // 2
            angle = pos / base ** (2 * pair / d_model)
            if column % 2 == 0:
                row.append(math.sin(angle))
            else:
                row.append(math.cos(angle))
        table.append(row)
    return np.array(table)
