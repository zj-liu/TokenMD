# TokenMD

Perturb ESM3 tokens to generate protein conformational ensembles.


### How to run 

Download ESM3-small-open from https://huggingface.co/EvolutionaryScale/esm3-sm-open-v1 and put in the folder `./weights`.

The running command:
```
 python perturb_md.py --input_pdb ./input/6uof_A.pdb --output_path ./output/6uof_A
 ```
The generated pdb files will be in the folder `./output/6uof_A`.

#### Visualization
|<br>Generated|<br>MD|
|:---:|:---:|
|<img src='./assets/6uof_esm.gif' alt="esm" width="300"/> | <img src='./assets/6uof_md.gif' alt="esm" width="300"/> |
