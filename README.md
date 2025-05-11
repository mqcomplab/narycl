# nary-contrast

## Overview

## Important

This is work in progress, all API and flags are subject to change at any moment,

## Installation

To install:

```bash
conda env create --file ./environment.yaml
conda activate nary-contrast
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
narycl --data ./path/to/smiles.csv --vocab ./path/to/vocab.json
```

You can specify whether to use the cross-entropy (`xent`) reconstruction loss, the
`SupCon` contrastive loss, the `NaryMsd` contrastive loss, etc. By default the
cross-entropy loss is always used, you can omit it with `--no-xent`. By default the
contrastive loss is not included. To determine the relative weights of the losses use
the `--lambda` flag.

```bash
narycl --data ./path/to/smiles.csv --vocab ./path/to/vocab.json --contrast supcon --lambda 0.5
```

To use the nary-contrast:

```bash
narycl --data ./path/to/smiles.csv --vocab ./path/to/vocab.json --contrast narymsd --lambda 0.5
```

To omit the cross-entropy reconstruction loss

```bash
narycl --data ./path/to/smiles.csv --vocab ./path/to/vocab.json --contrast narymsd --lambda 0.5 --no-xent
```
