import torch
import os
import pickle
import argparse
import numpy as np

from esm.models.vqvae import StructureTokenDecoder, StructureTokenEncoder
from esm.tokenization import StructureTokenizer
from esm.utils import decoding, encoding
from esm.utils.structure.protein_chain import ProteinChain
from esm.models.esm3 import ESM3


parser = argparse.ArgumentParser()
parser.add_argument('--input_pdb', type=str, required=True)
parser.add_argument('--output_path', type=str, required=True) 
parser.add_argument('--esm3_root', type=str, default="./weights/esm3-sm-open-v1/data/weights")
parser.add_argument('--codebook_path', type=str, default="./codebook.pkl")
parser.add_argument('--device', type=str, default="cuda")
parser.add_argument('--dist_threshold', type=int, default=10.0)
parser.add_argument('--num_perturb', type=float, default=250)

args = parser.parse_args()

ESM3_CKPT_ROOT = args.esm3_root
my_device = args.device
# parameters
num_perturb = args.num_perturb
perturb_threshold = args.dist_threshold


def ESM3_structure_decoder_v0(device: torch.device | str = "cpu"):
    with torch.device(device):
        model = StructureTokenDecoder(d_model=1280, n_heads=20, n_layers=30).eval()
    state_dict = torch.load(
        ESM3_CKPT_ROOT+"/esm3_structure_decoder_v0.pth", map_location=device
    )
    model.load_state_dict(state_dict)
    return model

def ESM3_structure_encoder_v0(device: torch.device | str = "cpu"):
    with torch.device(device):
        model = StructureTokenEncoder(
            d_model=1024, n_heads=1, v_heads=128, n_layers=2, d_out=128, n_codes=4096
        ).eval()
    state_dict = torch.load(
        ESM3_CKPT_ROOT+"/esm3_structure_encoder_v0.pth", map_location=device
    )
    model.load_state_dict(state_dict)
    return model

esm3_structure_decoder = ESM3_structure_decoder_v0(my_device)
esm3_structure_encoder = ESM3_structure_encoder_v0(my_device)
esm3_model = ESM3.from_pretrained("esm3_sm_open_v1").to(my_device)

structure_tokenizer = StructureTokenizer()

with open(args.codebook_path, 'rb') as f:
    codebook = pickle.load(f)
pdist = np.linalg.norm(codebook[:, np.newaxis] - codebook, axis=2)


def perturb_pdb(input_pdb, output_dir):
    target_pdb = input_pdb
    protein_name = input_pdb.split("/")[-1].split(".")[0]

    protein_chain = ProteinChain.from_pdb(target_pdb)
    input_seq = protein_chain.sequence
    _, _, gt_structure_tokens = encoding.tokenize_structure(
            torch.tensor(protein_chain.atom37_positions, dtype=torch.float32),
            esm3_structure_encoder,
            structure_tokenizer=structure_tokenizer,
            reference_sequence=protein_chain.sequence or "",
            add_special_tokens=True,
        )

    # random assign close tokens
    len_seq = len(input_seq)
    struct_token = gt_structure_tokens.repeat(num_perturb, 1)
    for k in range(len_seq):
        # random within the threshold
        tmp = np.random.choice(np.where(pdist[gt_structure_tokens[k+1]] < perturb_threshold)[0],
                               num_perturb)
        struct_token[:, k+1] = torch.tensor(tmp)

    struct_token[0] = gt_structure_tokens

    # decode
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    for i in range(struct_token.shape[0]):
        coordinates, plddt, ptm = decoding.decode_structure(
                structure_tokens=struct_token[i],
                structure_decoder=esm3_structure_decoder,
                structure_tokenizer=structure_tokenizer,
                sequence=input_seq,
            )
        
        chain = ProteinChain.from_atom37(
            coordinates, sequence=input_seq,
            residue_index=protein_chain.residue_index)

        chain.to_pdb(f"{output_dir}/{protein_name}_{i}.pdb")


if __name__ == "__main__":
    perturb_pdb(args.input_pdb, args.output_path)