# Code and results provenance

This package isolates the PanNuke shared model, NCSR instance readout, mask selection and SCR experiments from the NucTaper research project.

## Sources

- The fixed-resolution PyTorch network was reimplemented to match the project checkpoint layout. The architecture follows [CellViT](https://doi.org/10.1016/j.media.2024.103143) by Hörst and colleagues and its [shared decoder implementation](https://github.com/TIO-IKIM/CellViT).
- The encoder follows ViT-S/16 with [DINO](https://github.com/facebookresearch/dino) pretraining. See [HIPT](https://github.com/mahmoodlab/HIPT) for the 256 pixel histology encoder.
- Nuclear distance targets and watershed decoding follow the [HoVer-Net](https://github.com/vqdang/hover_net) approach. The geometry, fitting and readout functions have been extracted and adapted from the NucTaper experiment scripts.
- [PanNuke](https://warwick.ac.uk/fac/cross_fac/tia/data/pannuke/) is distributed by its providers. Configurations contain fold positions only. Obtain data and weights separately under their respective terms.
