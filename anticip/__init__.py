"""Anticipation network (design section 5, Prompt 6): labeller, model, training.

    anticip/common.py      zones, keypoints, aux columns, paths
    anticip/interfaces.py  what Prompt 3c (pose.npz) and Prompt 4 (hud.npz) hand over, + adapters
    anticip/labeller.py    contacts, zones, time to contact, miss, dash masking (t9c logic)
    anticip/dataset.py     labelled sessions + attack clips -> frame arrays for training
    anticip/model.py       the Anticipator (5.1) with four encoder choices
    anticip/train.py       training (5.3), the encoder comparison, metrics vs 5.5
    anticip/synth.py       synthetic sessions shaped like recorder v2 (pipeline proof only)

Runs on Python 3.13 and 3.15; training is meant for .venv-lab.
"""
