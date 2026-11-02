# GAN–FFD inference checkpoint

`v9b_apc_checkpoint.pth` is the corrected-coordinate V9B APC checkpoint,
trained to step 50000. It is committed directly so cloning LFProp is sufficient.

Original source:
`PropGen/Models/PropellerCamberThicknessGANV9B_APC_only/checkpoint_50000.pth`.

SHA-256: `0285f7c0020576dc551593f48df8ac3dc9dd931f82f57b8b25e3c813f922f298`.

The loader uses the bundled compatibility implementation under
`src/LFProp/_vendor/propgen/`. No sibling checkout is required.
