"""Serial loading with persistent-iterator sampler semantics for Windows recovery.

The retained training loop resets loader.generator to seed+epoch. Reusing the
serial iterator matches the initial base-seed draw and subsequent sampler resets
of PyTorch's persistent multiprocessing loader without spawning Torch workers.
The dataset is deterministic (no per-worker augmentation). Pinned PyTorch 2.6
iterator internals are verified by the accompanying sampler-order check.
"""
import torch
from torch.utils.data import DataLoader

class SerialPersistentDataLoader(DataLoader):
    def __iter__(self):
        if self._iterator is None:
            self._iterator=self._get_iterator()
        else:
            self._iterator._reset(self)
        return self._iterator

def build_serial_loader(dataset,batch_size,training,config,seed):
    generator=torch.Generator().manual_seed(seed)
    return SerialPersistentDataLoader(dataset,batch_size=batch_size,shuffle=training,
                                      num_workers=0,pin_memory=bool(config['compute']['pin_memory']),
                                      persistent_workers=False,generator=generator,drop_last=False)
