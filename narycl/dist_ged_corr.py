import matplotlib.pyplot as plt
import typing as tp
import dataclasses

import torch
from tqdm import tqdm
from scipy.stats import spearmanr, kendalltau
import numpy as np
from numpy.typing import NDArray

from narycl.data import SmilesDataset
from narycl.data.mutations import SmilesMutator, MutError
from narycl.autoenc import Autoenc
from narycl.console import console


@dataclasses.dataclass
class DistGedCorr:
    rho_mean: float
    rho_std: float
    tau_mean: float
    tau_std: float
    dists: NDArray[np.float32]


# TODO: Allow different ds-id
def calc_dist_ged_corr(
    model: Autoenc,
    ged_num: int = 5,
    dist_kind: str = "euclidean",
    test_samples_num: int = 5000,
    max_retries: int = 100,
    permissive: bool = True,
    verbose: bool = True,
) -> DistGedCorr:
    device = model.device
    ds = SmilesDataset.from_hf("chembl-salsa", "test5k", "unlabeled").sample_num(
        test_samples_num
    )
    mutator = SmilesMutator(max_retries=max_retries)
    dists = torch.zeros((len(ds), ged_num), device=device)
    tokenizer = model.get_tokenizer()
    rhos = []
    taus = []
    # TODO: Probably unk tkn (or better tknization strat) is required, cause mutations
    # sometimes generate strange tokens
    skipped = []
    with torch.inference_mode():
        for i, smi in tqdm(enumerate(ds.smiles), total=len(ds)):
            tkns = tokenizer.tokenize_one(smi).to(device)
            latent = model.encode(tkns)
            try:
                supermuts = mutator.generate_supermutant_history(
                    smi, muts_num=ged_num, allow_bailout=False
                )
            except MutError:
                if not permissive:
                    raise
                skipped.append(i)
                continue
            for j, supermut in enumerate(supermuts):
                tkns = tokenizer.tokenize_one(supermut).to(device)
                if dist_kind == "euclidean":
                    dists[i, j] = torch.linalg.norm(latent - model.encode(tkns))
                else:
                    raise ValueError(f"Unknown distance kind {dist_kind}")
            geds = np.arange(1, ged_num + 1)
            # TODO: Do we want statistic or pval here?
            rho = spearmanr(geds, dists[i, :].cpu().detach().numpy()).statistic
            tau = kendalltau(geds, dists[i, :].cpu().detach().numpy()).statistic
            rhos.append(rho)
            taus.append(tau)

    dists_arr = dists.cpu().numpy()
    if skipped:
        dists_arr = np.delete(dists_arr, np.array(skipped), axis=0)
        if verbose:
            console.print(f"Skipped {len(skipped)} smiles due to mutation errors")
    # Calculate average correlations over all smiles
    # Corr of things that are "all equal" is nan, so use nanmean and nanstd to avoid
    # running into trouble in those edge cases
    rho_mean = np.nanmean(rhos)
    rho_std = np.nanstd(rhos)
    tau_mean = np.nanmean(taus)
    tau_std = np.nanstd(taus)
    return DistGedCorr(rho_mean, rho_std, tau_mean, tau_std, dists_arr)


def make_dist_hists(
    dists: NDArray[np.float32], dist_kind: str = "euclidean"
) -> tp.Tuple[plt.Figure, tp.List[plt.Axes]]:
    cmap = plt.cm.get_cmap("viridis")
    fig, axs = plt.subplots(2, 3, sharex=True, sharey=True)
    axs = axs.ravel()
    for j in range(dists.shape[1]):
        axs[j].hist(
            dists[:, j],
            bins=200,
            alpha=0.8,
            histtype="stepfilled",
            density=True,
            color=cmap(j / dists.shape[1]),
        )
        axs[j].set_title(f"{j+1}-GED")
        axs[j].set_ylabel("Density")
        axs[j].set_xlabel(f"{dist_kind.capitalize()} dist.")
    return fig, axs.tolist()
