# SBGFlow

Official PyTorch implementation of SBGFlow for traffic flow forecasting.

## Datasets

The experiments are conducted on four public traffic datasets: PEMS03, PEMS04, PEMS07, and PEMS08.

Please place the datasets in the corresponding subdirectories under `data/`.

## Usage

Run the following command to train the model on PEMS04:

```bash
python main.py --config config/PEMS04.json
```

For other datasets, replace the configuration file accordingly.

## Notes

Datasets and pretrained model weights are not included in this repository.
