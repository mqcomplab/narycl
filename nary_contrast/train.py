# TODO: Example training script, should be improved
import typing as tp
from enum import Enum
import pickle
import math
from pathlib import Path
from nary_contrast.rnn_autoenc import SimpleRnnAutoenc, AutoregRnnAutoenc
from nary_contrast.dataset import SmilesDataset, collate
from nary_contrast.tokenizer import CHEMBL_33_VOCAB, ZINC_250K_VOCAB
from nary_contrast.loss import SupConLoss, NaryMsdLoss

import torch
from torch.utils.data import DataLoader
from torch.nn import CrossEntropyLoss
from torch.optim.lr_scheduler import StepLR
from tqdm import tqdm


class ContrastKind(Enum):
    NARYMSD = "narymsd"
    SUPCON = "supcon"


class ReconKind(Enum):
    CROSS_ENTROPY = "xent"


# Training parameters
DEVICE = "cuda"
CONTRAST_KIND: tp.Optional[ContrastKind] = ContrastKind.SUPCON
NARY_CONTRAST_STRATEGY = "normalized-parallel-mask"  # Only if using NARYMSD loss
RECON_KIND: tp.Optional[ReconKind] = ReconKind.CROSS_ENTROPY
MAX_EPOCHS = 400
BATCH_SIZE = 64
LAMBDA: tp.Optional[float] = None
# Probability of applying teacher forcing (only for autoregressive autoencoders)
FORCING_PERCENT: float = 0.5

# Dataset
# VOCAB = ZINC_250K_VOCAB
# DS_NAME = "zinc15-250k-kaggle-SAS-labels.csv"
VOCAB = CHEMBL_33_VOCAB
DS_NAME = "chembl-33-smiles.csv"

ds_path = Path(Path(__file__).parent, "resources", DS_NAME)
if RECON_KIND is None:
    print("Training with *contrastive* loss only")
    assert LAMBDA is None, "Lambda can't be specified if only contrastive or recon"
    LAMBDA = 0.0
elif CONTRAST_KIND is None:
    print("Training with *reconstruction* loss only")
    assert LAMBDA is None, "Lambda can't be specified if only contrastive or recon"
    LAMBDA = 1.0
elif LAMBDA is None:
    LAMBDA = 0.5  # Default value of lambda for both reconstrction and contrast

ds = SmilesDataset.from_smiles_csv(ds_path, vocab=VOCAB)


# model = SimpleRnnAutoenc(
model = AutoregRnnAutoenc(
    vocab_len=ds.vocab_len,
    layer_num=3,
    embed_dim=256,
    hidden_dim=256,
    kind="gru",
).to(DEVICE)

dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
sched = StepLR(opt, step_size=100, gamma=0.5)

recon_loss_fn = CrossEntropyLoss(ignore_index=0)

# TODO: Make this a proper class
contrast_loss_fn: torch.nn.Module
if CONTRAST_KIND is ContrastKind.SUPCON:
    contrast_loss_fn = SupConLoss()
elif CONTRAST_KIND is ContrastKind.NARYMSD:
    contrast_loss_fn = NaryMsdLoss(strat=NARY_CONTRAST_STRATEGY)


print("Starting training ...")
_total_loss = math.inf
_recon_loss = math.inf
_contrast_loss = math.inf
losses = []
for e in range(MAX_EPOCHS):
    pbar = tqdm(total=len(dl), leave=False, position=0)
    for batch in dl:
        pbar.update()
        if RECON_KIND is None or CONTRAST_KIND is None:
            pbar.set_description(f"Epoch {e + 1}/{MAX_EPOCHS}, loss: {_total_loss:.5f}")
        else:
            parts = [f"Epoch {e + 1}/{MAX_EPOCHS}"]
            parts.append(f"total-loss: {_total_loss:.5f}")
            parts.append(f"recon-loss: {_recon_loss:.5f}")
            parts.append(f"contrast-loss: {_contrast_loss:.5f}")
            pbar.set_description(", ".join(parts))
        tokens, labels = batch
        labels = labels.to(DEVICE)
        tokens = tokens.to(DEVICE)

        use_forcing = torch.bernoulli(torch.tensor(FORCING_PERCENT)).item() == 1

        # This predicts logits, which then go through a softmax
        if use_forcing:
            logits, latent = model(tokens, teacher_forcing=True)
        else:
            logits, latent = model(tokens)

        opt.zero_grad()
        # Reconstruction loss
        recon_loss = torch.tensor(0.0, device=DEVICE)
        if RECON_KIND is not None:
            recon_loss = recon_loss_fn(logits.flatten(0, 1), target=tokens.view(-1))

        contrast_loss = torch.tensor(0.0, device=DEVICE)
        if CONTRAST_KIND is not None:
            contrast_loss = contrast_loss_fn(latent, labels)

        loss = LAMBDA * recon_loss + (1 - LAMBDA) * contrast_loss
        loss.backward()

        _total_loss = loss.item()
        _recon_loss = recon_loss.item()
        _contrast_loss = contrast_loss.item()
        losses.append(_total_loss)
        opt.step()
    sched.step()
print("Done!")

with open(Path("./losses.pkl"), mode="wb") as f:
    pickle.dump(losses, f)
torch.save(model.state_dict(), "./last.pt")
