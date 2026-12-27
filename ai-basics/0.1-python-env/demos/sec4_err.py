def load(cfg):
    return cfg["lr"]
def run():
    cfg = {"learning_rate": 0.01}
    return load(cfg)
run()
