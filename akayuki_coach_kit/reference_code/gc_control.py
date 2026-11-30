# REFERENCE CODE from docs/akayuki_design.md. Status: reference snippet from the design doc
import gc
gc.collect(); gc.freeze()        # once, after models and buffers are loaded

def on_round_start(): gc.disable()
def on_round_end():              # "VICTORY", or lock-on searching again
    gc.enable(); gc.collect(); gc.disable()
