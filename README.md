# NaryCL

:warning: IMPORTANT: This is work in progress, don't rely on stability, etc.

## Installation

To install:

```bash
conda env create --file ./environment.yaml
conda activate narycl
pip install -e .
```

A simple `narycl` CLI interface is provided with the library. Check that the
installation is working:

```bash
pytest .
narycl --help
```

To train an autoregressive autoencoder:

```bash
pytest .
narycl train --data ./path/to/smiles.csv --vocab ./path/to/vocab.json
```

You can specify whether to use the cross-entropy (`xent`) reconstruction loss, the
`SupCon` contrastive loss, the `NaryMsd` contrastive loss, etc. By default the
cross-entropy loss is always used, you can omit it with `--no-xent`. By default the
contrastive loss is not included. To determine the relative weights of the losses use
the `--lambda` flag (as in the SALSA article).

```bash
narycl train --data ./smiles.csv --vocab ./vocab.json --contrast supcon --lambda 0.5
```

To use the nary-contrast loss:

```bash
narycl train --data ./smiles.csv --vocab ./vocab.json --contrast narymsd --lambda 0.5
```

To omit the cross-entropy reconstruction loss

```bash
narycl train --data ./smiles.csv --vocab ./vocab.json --contrast narymsd  --no-xent
```

## Running in UF Hipergator

### Adding ssh key to github account

First you will need to add your hypergator *public* ssh key to your github
account. To do this first ssh into hipergator, and then find the file
in the `~/.ssh/id_rsa.pub` directory. In your github account, under
`Account->Settings` there is a section with *SSH and GPG keys*. You should copy
the contents of the `id_rsa.pub` file here. Make sure to not include any extra spaces or
line breaks, just copy the files as they are.

### Cloning and setting up the repo

Run the following commands to clone and set up the repository

```bash
git clone git@github.com:mqcomplab/narycl.git
cd narycl
module load conda
conda env create -v ./environment.yaml
conda activate narycl
pip install -e .
```

### Logging in to huggingface and wandb

In order to download the datasets you will have to login to huggingface,
and in order to visualize the logs, you will have to login to wandb

```bash
# For huggingface, "read" permissions is all that is needed to fetch the datasets
huggingface-cli login  # After this you will be prompted to paste your huggingface access token
wandb login  # After this you will be prompted to paste your wandb access token
```

### Training on ChEMBL-SALSA

To train a single (transformer) model use:

```bash
# The --hpg flag is required for the training to go to the slurm queue
narycl train --hpg --name my-model --ds-id chembl-salsa
# You can add any other parameters you want, for example, to train with a larger model
# and add narymsd loss:
narycl train --name quicktest  --ds-id chembl-salsa --hpg --model-dim 512 --contrast narymsd
```

You can investigate more cli options using `narycl --help`, or `narycl train --help `
for training specific options.

The models will train on a node, using the `slurm` scheduler. If you want to see the
state of your training runs you can run `squeue -u $USER` (or monitor in wandb).

By default scripts and raw outputs captured by slurm are saved to
`~/.local/share/narycl/sched-scripts/`. Models and logs are saved to
`~/.local/share/narycl/train-outputs/`. You may want to symlink this for convenience,
for example:

```bash
ln -s ~/.local/share/narycl/sched-scripts/ ~/SlurmOut
ln -s ~/.local/share/narycl/train-outputs/ ~/Runs
```

Or whatever you prefer

### Using Jupyter with Hipergator

You can check out an example of notebook usage in `./notebooks/autoencode-exmaple.ipynb`

You may want to load a model using jupyter to experiment, run tests, etc.
If you want to use Jupyter notebooks for this (they are equivalent to Google Collab)
you can consult [the relevant hpg documentation](https://docs.rc.ufl.edu/interfaces/jupyter/).

First you will need to ssh into hipergator manually and do the following steps
(**required!!**):

```bash
module load conda
conda activate narycl
conda install ipykernel
python -m ipykernel install --user --name narycl --display-name "Python (narycl)"
```

This will *register* the `narycl` conda environment as a kernel, so that you can
directly init a Jupyter notebook that uses that env. Afterwards you will need to
decide how to start your Jupyter notebook.

There are three ways to start a job and connect to a jupyter server exposed by hpg:
`OpenOnDemand` (OOD), `JupyterHub` and "manually". The difference is in the level of
control over the job, and the "ease of use". I recommend using OOD since JupyterHub is
simpler but doesn't have very much control over the job configuration options. If your
primary account is *not* `mirandaquintana` then you *must* use `OOD`, since `JupyterHub`
can't be used for secondary account resources. The links to access the relevant apps
are:

- [JupyterHub](https://jupyterhub.rc.ufl.edu/) Less options, less control, simpler
- [OpenOnDemand](https://ood.rc.ufl.edu/) More options, more control, a bit harder, must
  use if `mirandaquintana` is not primary account
- [Manual](https://docs.rc.ufl.edu/interfaces/jupyter_standalone/) I didn't investigate
  this much.

I don't think any of these are the best idea for training a model for a very long time,
if you are interested in doing that you'll have to investigate a bit on your own. It may
be best to do that with the `Manual` approach, since `JupyterHub` and `OpenOnDemand`
seem to be limited to 12hs (I'm not 100% sure about OOD).

In the case of `JupyterHub`, after logging in to the page with your UF account there are
pre-determined allocations that you can use, you probably want "**GPU Interactive, 1
GPU, 4 CPU core, 24GB RAM, 8h**" if you are doing anything substantial, so that you have
enough RAM to load the datasets, etc. When choosing a kernel, look for `Python
(narycl)`. **IMPORTANT**: To end a job you will have to go to `File->Hub Control
Panel->Shut Down My Server`. If you just log out or close your tab *the job will still
be running*. Alternatively you can cancel it from the slurm cli.

In the case of `OpenOnDemand`, again after logging in you can select the "Jupyter
Notebook" app. After this you will get a page where you can specify which cli args to
send to Jupyter, which environment modules to use, how many cores, which gpu, etc. You
have full control over everything. For GPU I recommend `a100:1` if you can get one,
these are significantly faster. For ram, you probably want at least 16GB to be safe. The
default time is 1h so you probably want to change that to at least 4 or 6, depending on
how long you are planning to work. **IMPORTANT:** You must specify `rmirandaquintana` in
both `Slurm Account` and `QOS`. **IMPORTANT**: To end a Job you will have to go to
`File->Shut Down`. If you just log out or close your tab *the job will still be
running*. Alternatively you can go to the OOD website and `Delete` the job, or cancel it
from the slurm cli.

In the case of `Manual`, I'm not sure. It seems to be very flexible but I haven't
investigated.

To cancel a job from the slurm cli:
```bash
ssh hipergator
squeue -u $USER  # Check the job id of the job you want to cancel
# You can only cancel jobs you have launched yourself
# If you type someone elses <job-id> this command will do nothing
scancel <job-id>
```
