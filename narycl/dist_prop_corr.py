import itertools
from numpy.typing import NDArray
import numpy as np
import typing as tp
import torch
from tqdm import tqdm
from scipy.stats import spearmanr

from narycl.data import SmilesDataset
from narycl.data.descriptors import DEFAULT_DELTAPROP, make_descriptor_array
from narycl.autoenc import Autoenc


# TODO: Allow different ds-id
# TODO: Naming inconsistent with calc_ged_...
def calc_dist_prop_corr(
    model: Autoenc,
    smiles_num: int = 5000,
    repeats: int = 10,
    prop_names: tp.Optional[tp.Sequence[str]] = None,
    low_memory: bool = False,
) -> tp.Dict[str, NDArray[np.float64]]:
    if prop_names is None:
        prop_names = sorted(DEFAULT_DELTAPROP)
    _saved_training = model.training
    model.eval()
    prop_num = len(prop_names)
    tokenizer = model.get_tokenizer()
    device = model.device
    src_ds = SmilesDataset.from_hf("chembl-salsa", "less110", "unlabeled")
    corrs: tp.Dict[str, tp.List[float]] = {k: [] for i, k in enumerate(prop_names)}
    ds = src_ds.sample_num(num=smiles_num * repeats)
    dfs = np.array_split(ds.dataframe, indices_or_sections=repeats)
    with torch.inference_mode():
        for j, df in enumerate(dfs):
            props = torch.zeros((smiles_num, prop_num), device=device)
            latents = torch.zeros((smiles_num, model.latent_dim), device=device)
            for i, smi in tqdm(
                enumerate(df["smiles"]),
                total=len(df),
                desc=f"Calculating Dist-Prop corr. sample {j+1}/{repeats}",
                leave=False,
                position=0,
            ):
                tkns = tokenizer.tokenize_one(smi).to(device)
                latents[i, :] = model.encode(tkns)
                props[i, :] = torch.from_numpy(make_descriptor_array(smi, prop_names))
            pairs = torch.triu_indices(smiles_num, smiles_num, offset=1, device=device)
            if low_memory:
                comb_num = latents.size(0) * (latents.size(0) - 1) // 2
                eu_dists = latents.new_empty(comb_num)
                for i, (lat0, lat1) in tqdm(
                    enumerate(itertools.combinations(latents.unbind(0), 2)),
                    total=comb_num,
                    leave=False,
                    position=0,
                    desc="Calculating pairwise distances",
                ):
                    eu_dists[i] = torch.linalg.norm(lat0 - lat1, ord=2, dim=-1)
            else:
                eu_dists = torch.linalg.norm(
                    latents[pairs[0]] - latents[pairs[1]], ord=2, dim=-1
                )
            eu_dists_arr = eu_dists.cpu().numpy()
            deltaprops_arr = (props[pairs[0]] - props[pairs[1]]).abs().cpu().numpy()
            for i, k in enumerate(prop_names):
                corrs[k].append(spearmanr(eu_dists_arr, deltaprops_arr[:, i]).statistic)
    model.train(_saved_training)
    return {k: np.array(v, dtype=np.float64) for k, v in corrs.items()}
