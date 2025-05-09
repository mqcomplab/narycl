# TODO: Example training script, should be improved
import typing as tp
from enum import Enum
import pickle
import math
from pathlib import Path
from nary_contrast.lstm_autoenc import SimpleLstmAutoenc
from nary_contrast.dataset import SmilesDataset, collate
from nary_contrast.tokenizer import CHEMBL_33_VOCAB, PAD
from nary_contrast.loss import SupConLoss, NaryMsdLoss

import torch
from torch.utils.data import DataLoader
from torch.nn import CrossEntropyLoss
from tqdm import tqdm


class ContrastKind(Enum):
    NARYMSD = "narymsd"
    SUPCON = "supcon"


class ReconKind(Enum):
    CROSS_ENTROPY = "xent"


device = "cuda"
# TODO: nary-msd loss (and maybe supcon?) seem to be buggy
# losses are very slow (!) and loss is inf in the parallel implementation
contrast_kind: tp.Optional[ContrastKind] = ContrastKind.NARYMSD
nary_contrast_strategy = "normalized-parallel"
# contrast_kind: tp.Optional[ContrastKind] = None
recon_kind: tp.Optional[ReconKind] = ReconKind.CROSS_ENTROPY
MAX_EPOCHS = 100
BATCH_SIZE = 64
LAMBDA: tp.Optional[float] = None

if recon_kind is None:
    print("Training with *contrastive* loss only")
    assert LAMBDA is None, "Lambda can't be specified if only contrastive or recon"
    LAMBDA = 0.0
elif contrast_kind is None:
    print("Training with *reconstruction* loss only")
    assert LAMBDA is None, "Lambda can't be specified if only contrastive or recon"
    LAMBDA = 1.0
elif LAMBDA is None:
    LAMBDA = 0.5  # Default value of lambda for both reconstrction and contrast


model = SimpleLstmAutoenc(vocab_len=len(CHEMBL_33_VOCAB)).to(device)
ds = SmilesDataset.from_smiles_csv(
    Path(Path(__file__).parent, "resources", "chembl-33-smiles.csv")
)

dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate)
opt = torch.optim.AdamW(model.parameters(), lr=1e-5)

recon_loss_fn = CrossEntropyLoss(ignore_index=PAD)

# TODO: Make this a proper class
contrast_loss_fn: torch.nn.Module
if contrast_kind is ContrastKind.SUPCON:
    contrast_loss_fn = SupConLoss()
elif contrast_kind is ContrastKind.NARYMSD:
    contrast_loss_fn = NaryMsdLoss(strat=nary_contrast_strategy)


print("Starting training ...")
_total_loss = math.inf
_recon_loss = math.inf
_contrast_loss = math.inf
losses = []
for e in range(MAX_EPOCHS):
    pbar = tqdm(total=len(dl), leave=False, position=0)
    for batch in dl:
        pbar.update()
        if recon_kind is None or contrast_kind is None:
            pbar.set_description(f"Epoch {e + 1}/{MAX_EPOCHS}, loss: {_total_loss:.5f}")
        else:
            parts = [f"Epoch {e + 1}/{MAX_EPOCHS}"]
            parts.append(f"total-loss: {_total_loss:.5f}")
            parts.append(f"recon-loss: {_recon_loss:.5f}")
            parts.append(f"contrast-loss: {_contrast_loss:.5f}")
            pbar.set_description(", ".join(parts))
        tokens, labels = batch
        labels = labels.to(device)
        tokens = tokens.to(device)
        # This predicts logits, which then go through a softmax
        logits, latent = model(tokens)
        opt.zero_grad()
        # Reconstruction loss
        recon_loss = torch.tensor(0.0, device=device)
        if recon_kind is not None:
            recon_loss = recon_loss_fn(logits.flatten(0, 1), target=tokens.view(-1))

        contrast_loss = torch.tensor(0.0, device=device)
        if contrast_kind is not None:
            contrast_loss = contrast_loss_fn(latent, labels)

        loss = LAMBDA * recon_loss + (1 - LAMBDA) * contrast_loss
        loss.backward()

        _total_loss = loss.item()
        _recon_loss = recon_loss.item()
        _contrast_loss = contrast_loss.item()
        losses.append(_total_loss)
        opt.step()
print("Done!")

with open(Path("./losses.pkl"), mode="wb") as f:
    pickle.dump(losses, f)
torch.save(model.state_dict(), "./last.pt")
