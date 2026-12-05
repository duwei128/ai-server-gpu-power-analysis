# AI Server Workload, GPU Power and Temperature Analysis

## Project Overview

This project analyzes how batch size relates to GPU power consumption, utilization, and temperature during Llama 8B training workloads. It also tests whether machine learning can forecast node-level GPU power one second ahead.

## Dataset

The analysis uses three workload logs from the H100 Node Dataset:

- GPU: 8 × NVIDIA H100
- Model: Llama 8B
- Sequence length: 2,048
- Distributed training: DeepSpeed ZeRO-3
- Batch sizes: 2, 16, and 32
- Sampling interval: 20 ms
- Records: 45,000 per batch size

The raw dataset is not included in this repository. See the [dataset repository](https://github.com/Ahmed-Elsayed95/High-resolution-AI-Data-Center-Training-Workloads-Dataset) for the data and documentation.

## Methods

- Summed the power readings from all eight GPUs to calculate node GPU power.
- Calculated mean GPU utilization and the hottest GPU temperature at each timestamp.
- Compared power forecasting models using a chronological 70/30 train-test split for each workload.
- Forecast the node GPU power one second ahead using a persistence baseline and a Random Forest model.

## Key Findings

- Average node GPU power was about **2,137 W** at batch size 2, **4,230 W** at batch size 16, and **4,422 W** at batch size 32.
- Average GPU utilization increased from **74.23%** at batch size 2 to **84.21%** and **85.73%** at batch sizes 16 and 32.
- Across the combined test set, the Random Forest achieved an MAE of **368.58 W**, compared with **570.70 W** for the persistence baseline.
- Results varied by batch size: Random Forest had lower MAE at batch sizes 16 and 32, while the persistence baseline performed better at batch size 2.

## Limitations

- The analysis uses one recorded session for each batch size.
- The test set is the later portion of those sessions; it does not represent a separate machine or workload.
- The results describe these logs and do not establish that batch size caused the observed differences.
- Forecasting performance was not consistently better for every batch size.

## Tools

Python, pandas, Matplotlib, and scikit-learn