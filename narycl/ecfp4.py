import numpy as np
import torch
import typing as tp

from narycl.autoenc import Autoenc
from torch import Tensor
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator, DataStructs


# NOTE: Can only encode to latent, decoding should raise, so it is not implemented
# NOTE: Not torchscriptable
# NOTE: Padding may be wrong here
class Ecfp4Encoder(Autoenc):

    _dummy: Tensor

    def __init__(
        self,
        vocab: tp.Sequence[str],
        normalize: bool = True,
        fp_size: int = 2048,
        normalize_eps: float = 1.0e-12,
    ) -> None:
        super().__init__(vocab)
        self._tokenizer = self.get_tokenizer()
        self.register_buffer("_dummy", torch.tensor(1.0))
        self._normalize = normalize
        self._normalize_eps = normalize_eps
        self._fp_size = fp_size
        self._ecfp4_gen = rdFingerprintGenerator.GetMorganGenerator(
            radius=2, fpSize=fp_size
        )

    @property
    def latent_dim(self) -> int:
        return self._fp_size

    @property
    def device(self) -> str:
        return self._dummy.device.type

    def embed_tokens(self, tkns: Tensor) -> Tensor:
        return tkns.unsqueeze(-1).to(self._dummy.dtype)

    def encode_embeddings_to_memory(
        self, x: Tensor, pad_mask: tp.Optional[Tensor] = None
    ) -> Tensor:
        return x

    def bottleneck(
        self, memory: Tensor, pad_mask: tp.Optional[Tensor] = None
    ) -> Tensor:
        smiles = self._tokenizer.detokenize(
            [mem for mem in memory.squeeze(-1).long().cpu()]
        )
        fps = memory.new_empty((memory.size(0), self._fp_size))
        for i, smi in enumerate(smiles):
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                raise ValueError(f"Could not decode smiles {smi}")
            fp = self._ecfp4_gen.GetFingerprint(mol)
            fp_arr = np.empty((self._fp_size,), dtype=self._dummy.cpu().numpy().dtype)
            DataStructs.ConvertToNumpyArray(fp, fp_arr)
            fps[i, :] = torch.from_numpy(fp_arr).to(self.device)

        if self._normalize:
            return torch.nn.functional.normalize(
                fps, p=2.0, dim=-1, eps=self._normalize_eps
            )
        return fps
