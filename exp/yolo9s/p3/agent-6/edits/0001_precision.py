"""Adjust P5 class biases by split-consistent matched-score precision gaps against P4, capped at 0.01."""
def edit(model,ctx):
    for index, delta in {56: 0.01} .items():
        model.head.class_convs[2][2].bias[index] += delta
