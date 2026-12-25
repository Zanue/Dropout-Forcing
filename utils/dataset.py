from itertools import islice

from torch.utils.data import Dataset


class TextDataset(Dataset):
    def __init__(self, prompt_path, extended_prompt_path=None):
        with open(prompt_path, encoding="utf-8") as f:
            self.prompt_list = [line.rstrip() for line in f]

        if extended_prompt_path is not None:
            with open(extended_prompt_path, encoding="utf-8") as f:
                self.extended_prompt_list = [line.rstrip() for line in f]
            assert len(self.extended_prompt_list) == len(self.prompt_list)
        else:
            self.extended_prompt_list = None

    def __len__(self):
        return len(self.prompt_list)

    def __getitem__(self, idx):
        batch = {
            "prompts": self.prompt_list[idx],
            "idx": idx,
        }
        if self.extended_prompt_list is not None:
            batch["extended_prompts"] = self.extended_prompt_list[idx]
        return batch


def cycle(dl, *, accumulation_steps=1):
    """Repeat a loader, optionally dropping incomplete distributed updates per epoch."""

    # DistributedSampler drops uneven rank splits, DataLoader drops partial
    # microbatches, and this final truncation aligns the optimizer boundary.
    usable = len(dl) - len(dl) % accumulation_steps
    if not usable:
        raise ValueError("Training data must contain at least one full global batch")
    epoch = 0
    while True:
        dl.sampler.set_epoch(epoch)
        yield from islice(dl, usable)
        epoch += 1
