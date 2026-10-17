import os

train_code = './codes/train_TCSeg.py'
test_code = './codes/test_3d.py'

gpu = 0
seed = 1111 # [1111-5555]

os.system(
    "python {} --gpu {} --dataset_name LA --labelnum 8 --seed {}".format(train_code, gpu, seed)
)
os.system(
    "python {} --gpu {} --dataset_name LA --labelnum 16 --seed {}".format(train_code, gpu, seed)
)
os.system(
    "python {} --gpu {} --dataset_name Pancreas_CT --labelnum 6 --seed {}".format(train_code, gpu, seed)
)
os.system(
    "python {} --gpu {} --dataset_name Pancreas_CT --labelnum 12 --seed {}".format(train_code, gpu, seed)
)
os.system(
    "python {} --gpu {} --dataset_name BraTS2019 --labelnum 25 --seed {}".format(train_code, gpu, seed)
)
os.system(
    "python {} --gpu {} --dataset_name BraTS2019 --labelnum 50 --seed {} ".format(train_code, gpu, seed)
)

os.system(
    "python {} --gpu {}".format(test_code, gpu)
)
