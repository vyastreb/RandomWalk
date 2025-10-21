# Random walks with obstacles

## Description

These scripts simulate a random walk on a Cartesian grid with impermeable obstacles which can be defined by the user. The script is accelerated by numba.

![Random walks on different fields](illustration.png)

## Usage

To install necessary packages:
```bash 
pip install -r requirements.txt
```
To run the code for a random walk for a simple obstacle (see function `get_barrier(N, barrier_type)`, where `barrier_type` could be `line`, `box` or `double_slit`), execute
```bash
python optimized_random_walk_obstacles.py
```

To run the code for a random walk simulation on a random infinite field with obstacles constructed by thresholding a random self-affine field, execute:
```bash
python optimized_random_walk_random_obstacles.py
```


## Information

+ **Author:** Vladislav A. Yastrebov (CNRS, Mines Paris - PSL)
+ **License:** BSD-3 clause
+ **Date:** Sept-Oct 2025
+ **AI usage:** Claude 4 & 4.5, chatGPT 5.