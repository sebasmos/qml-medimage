# python random_sampling.py --data_path ../../data/embeddings_h5/

import argparse
import deepcore.datasets as datasets
import numpy as np

parser = argparse.ArgumentParser(description='Parameter Processing')
parser.add_argument('--dataset', type=str, default='ELIXIR', help='dataset')
parser.add_argument('--data_path', type=str, default='data', help='dataset path')
parser.add_argument('--label', type=str, default='has_pathology', help='has_pathology | gender | insurance')
args = parser.parse_args()

np.random.seed(42)
channel, im_size, num_classes, class_names, mean, std, dst_train, dst_test = datasets.__dict__[args.dataset](args.data_path, args.label)

for seed in range(20):
    print("Setting seed:", seed)
    np.random.seed(seed)
    candidates = range(len(dst_train)) # 29643
    selection = np.random.choice(candidates, size=1185, replace=False)
    
    selected_files = [dst_train.imgs[i][0][:-3] for i in selection]
    print(selected_files[:3])
    open(f"coreset-{args.label}-random-0-seed:{seed}.txt", "w").write("\n".join(selected_files))


