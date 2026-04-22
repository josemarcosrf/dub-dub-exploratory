# Compat: restore isin_mps_friendly removed in transformers 5.2 (used by coqui-tts)
# Must be imported before any other module that uses transformers.

import transformers.pytorch_utils as _ptu

if not hasattr(_ptu, "isin_mps_friendly"):
    import torch

    def isin_mps_friendly(elements, test_elements):
        if (
            elements.device.type == "mps"
            and not _ptu.is_torch_greater_or_equal_than_2_4
        ):
            test_elements = torch.tensor(test_elements, device=elements.device)
            if test_elements.ndim == 0:
                test_elements = test_elements.unsqueeze(0)
            return (
                elements.tile(test_elements.shape[0], 1)
                .eq(test_elements.unsqueeze(1))
                .sum(dim=0)
                .bool()
                .squeeze()
            )
        return torch.isin(elements, test_elements)

    _ptu.isin_mps_friendly = isin_mps_friendly
