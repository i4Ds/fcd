"""
Resource for this code is the LPIPS repository:
https://github.com/richzhang/PerceptualSimilarity/blob/master/lpips_2dirs.py
"""

import os
import numpy as np

# Set the environment variable
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import argparse

import lpips

import torch

if torch.cuda.is_available():
    print("PyTorch is using GPU.")
else:
    print("PyTorch is using CPU.")

parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
parser.add_argument("-d0", "--dir0", type=str, default="./imgs/ex_dir0")
parser.add_argument("-d1", "--dir1", type=str, default="./imgs/ex_dir1")
parser.add_argument("-dl", "--data_len", type=int, default=1000)
parser.add_argument("-o", "--out", type=str, default="./imgs/example_dists.txt")
parser.add_argument("-v", "--version", type=str, default="0.1")
parser.add_argument("--use_gpu", action="store_true", help="turn on flag to use GPU")

opt = parser.parse_args()

## Initializing the model
loss_fn = lpips.LPIPS(net="alex", version=opt.version)
if opt.use_gpu:
    loss_fn.cuda()

# crawl directories
f = open(opt.out, "w")
files = os.listdir(opt.dir0)

distances = []
sum_dist = 0

for file in files:
    if os.path.exists(os.path.join(opt.dir1, file)):
        # Load images
        img0 = lpips.im2tensor(
            lpips.load_image(os.path.join(opt.dir0, file))
        )  # RGB image from [-1,1]
        img1 = lpips.im2tensor(lpips.load_image(os.path.join(opt.dir1, file)))

        if opt.use_gpu:
            img0 = img0.cuda()
            img1 = img1.cuda()

        # Compute distance
        dist01 = loss_fn.forward(img0, img1)
        sum_dist += dist01
        distances.append(dist01.cpu().item())  # Move to CPU and convert to float

        print("%s: %.3f" % (file, dist01))
        f.writelines("%s: %.6f\n" % (file, dist01))


distances = np.array(distances)  # Convert list of floats to NumPy array

print("--- * --- * --- * --- * --- * --- * --- * --- * ---")
f.writelines("\n--- * --- * --- * --- * --- * --- * --- * --- * ---\n")

# print(sum_dist.cpu().item()/1000)  # Move sum_dist to CPU and convert to float

print("Avg: %.3f, Std.dev.: %.3f, Min: %.3f, Max: %.3f" % 
                (distances.mean(), np.std(distances), distances.min(), distances.max()))
f.writelines("Avg: %.4f, Std.dev.: %.4f, Min: %.4f, Max: %.4f" % 
                (distances.mean(), np.std(distances), distances.min(), distances.max()))
f.close()
