import requests
import json_numpy
json_numpy.patch()
import numpy as np

action = requests.post(
    "http://0.0.0.0:8000/act",
    json={"image": np.zeros((256, 256, 3), dtype=np.uint8), "unnorm_key": "ucsd_pick_and_place_dataset_converted_externally_to_rlds","instruction": "do something"}
).json()