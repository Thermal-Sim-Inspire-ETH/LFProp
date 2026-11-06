# GAN–FFD inference checkpoint

`v9d_apc_checkpoint.pth` is the corrected-coordinate V9D APC-only checkpoint,
trained to step 100000 on 428 APC blades. It is bundled directly so cloning
LFProp is sufficient. V9D learns absolute root twist and enforces forward
chords in the right-handed LFProp frame.

Original source:
`PropGen/Models/PropellerCamberThicknessGANV9D_APC_only/checkpoint_100000.pth`.

SHA-256: `5315fcfddfc9f3c611fc2aa0639931424a75f3709b67e39945ed555588130423`.

The loader uses the bundled compatibility implementation under
`src/LFProp/_vendor/propgen/`. No sibling checkout is required.
