# Driver Behavior Monitoring Network (DBMNet)

This repository contains the official PyTorch implementation of the method proposed in the paper:

**“Cross-Camera Distracted Driver Classification through Feature Disentanglement and Contrastive Learning”** ([PDF](https://doi.org/10.1109/TITS.2026.3675161))

The project focuses on robust distracted driver recognition using a multi-view, multi-task learning framework. The proposed approach jointly learns:
- **Driver action classification** (22 classes)
- **Camera view classification** (3 views)

and leverages **triplet-based metric learning** to improve generalization across drivers, viewpoints, and illumination conditions (day/night).


![image](/assets/training.png)

---

## Requirements

- Python 3.8+
- PyTorch 1.10.1
- torchvision 0.11.2
- numpy, pandas, scikit-learn, matplotlib

```bash
pip install torch==1.10.1 torchvision==0.11.2 numpy pandas scikit-learn matplotlib
```

---

## Dataset: 100-Driver

Please download the dataset from:

👉 **https://100-driver.github.io/**



---

## Training

Edit the `DATAPATH` variable **inside the `run_train.sh` bash script** and set it to the absolute path of the **root directory of the 100-Driver dataset**:

```bash
bash run_train.sh
```

---

## Testing

Pretrained model weights are available at the following [GDrive link](https://drive.google.com/drive/folders/1MTfwGJ2l9SisEeMe2B8wYO9VlMhzj3-5?usp=sharing).

Download the pretrained weights and place them in the following directory:

```bash
ckpts/
```

Each checkpoint file should be named consistently with the dataset split it was trained on (e.g., `pic-day-cam123.pth`).

### Run testing

Edit the `DATAPATH` variable **inside the `run_test.sh` bash script** and set it to the absolute path of the **root directory of the 100-Driver dataset**:

```bash
bash run_test.sh
```

---

## Reference

If you use this repository in your research or build upon it, please consider citing our work:

```bibtex
@article{celona2026cross,
  author    = {Celona, Luigi and Bianco, Simone and Napoletano, Paolo},
  title     = {Cross-Camera Distracted Driver Classification through Feature Disentanglement and Contrastive Learning},
  journal   = {IEEE Transactions on Intelligent Transportation Systems},
  year      = {2026},
  doi       = {10.1109/TITS.2026.3675161}
}
```

---

## Contact

📧 luigi.celona@unimib.it
