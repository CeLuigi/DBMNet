#!/bin/bash

MODEL=ghost1_0
DATAPATH=<path to the dataset>
python3 train.py -net $MODEL -data_path $DATAPATH -dataset pic-day-cam123
python3 train.py -net $MODEL -data_path $DATAPATH -dataset pic-day-cam124
python3 train.py -net $MODEL -data_path $DATAPATH -dataset pic-day-cam134
python3 train.py -net $MODEL -data_path $DATAPATH -dataset pic-day-cam234

python3 train.py -net $MODEL -data_path $DATAPATH -dataset pic-night-cam123
python3 train.py -net $MODEL -data_path $DATAPATH -dataset pic-night-cam124
python3 train.py -net $MODEL -data_path $DATAPATH -dataset pic-night-cam134
python3 train.py -net $MODEL -data_path $DATAPATH -dataset pic-night-cam234
