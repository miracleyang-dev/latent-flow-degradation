import torch


def pytest_configure(config):
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    config.add_cleanup(lambda: torch.set_num_threads(previous))
