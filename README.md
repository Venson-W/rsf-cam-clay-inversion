# RSF to Cam–Clay inversion

Infer rate-sensitive Cam–Clay parameters from rate-and-state friction histories with a physics-informed diffusion Transformer. Run from this directory:

```sh
python -m pip install -r requirements.txt
python train.py dry
python infer.py dry.pt aging dry_aging_parameters.csv
```

Choose `dry` or `wet` for quartz (2,000 updates) or `kaolinite` (6,000). Each uses seed 741 and batches of 64. Inference accepts `aging` or `slip` and applies the constitutive correction by default. Add `--raw-only` to return the 64 network proposals.

Each case has 3,072 training and 512 independent validation rows. Each row pairs three dimensionless material parameters with one simulated friction history. The numbered friction columns follow the rows marked `encoder_point=1` in the protocol CSV. The protocol also contains the full loading and the two simulated RSF targets. The covariance and settings CSVs give the temporal noise model, reference state, prior bounds and solver settings.

Loading protocols derive from [Kim et al., quartz (CC BY 4.0)](https://doi.org/10.5281/zenodo.21401458) and [Bedford, kaolinite (Open Government Licence)](https://webapps.bgs.ac.uk/services/ngdc/accessions/index.html?simpleText=164865). Contains data supplied by UKRI. Contains NERC materials © NERC 2021. Network credits are in [THIRD_PARTY.txt](THIRD_PARTY.txt).
