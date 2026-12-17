# Checkpoints

Use trusted files from the same training fold. No weights are bundled.

| File | Contents |
| --- | --- |
| vit256_small_dino.pth | ViT-S/16 teacher state under teacher with a 1 × 197 × 384 positional embedding. |
| shared_ssl.pth | Encoder and shared decoder state under model. |
| heads.pth | Type and quality heads, radial regressor state under scr, area reference limit and count prior ratio. |

The loader strips module. and backbone. prefixes from the teacher keys and checks all encoder tensors except the classification head. It loads tensors with weights_only=True. The geometry checkpoint retains an inactive composition head and buffer for compatibility.

Training with this package writes heads.pth directly during the fit stage. For archived experiments with separate readout and SCR files, combine the two files first.

~~~bash
python scripts/pack_heads.py --fit weights/fit.pth --scr weights/regular.pth --out weights/heads.pth
~~~

The two files must come from the same fold and annotation budget. Tensor shapes alone cannot establish that correspondence. The area reference controls the outward offset. The separate upper area limit for editing is 1,800 pixels.
