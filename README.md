# Real vs Fake Face Detection

A PyTorch-based machine learning project for detecting whether an image of a face is real or AI-generated using transfer learning with ResNet50.

## 🚀 Features

- **Transfer Learning**: Uses pretrained ResNet50 on ImageNet for feature extraction
- **Google Cloud Storage Integration**: Direct data loading from GCS or local sync
- **Comprehensive Training**: Early stopping, learning rate scheduling, and validation monitoring
- **Production Ready**: Model saving to GCS, evaluation metrics, and visualization tools
- **Modular Design**: Clean separation of concerns with dedicated modules

## 📁 Project Structure

```
ml-image-detector/
├── main.py              # Main entry point with CLI interface
├── dataset.py           # Dataset loading and preprocessing
├── model.py             # Model architectures (ResNet50 variants)
├── train.py             # Training loop and trainer class
├── evaluate.py          # Model evaluation and metrics
├── utils.py             # Utility functions and plotting
├── requirements.txt     # Python dependencies
├── README.md           # This file
├── checkpoints/        # Model checkpoints (created during training)
├── logs/               # TensorBoard logs (created during training)
├── evaluation_plots/   # Evaluation visualizations (created during evaluation)
└── data_faces/         # Local dataset (if using local data)
    └── real_vs_fake/
        └── real-vs-fake/
            ├── train/
            │   ├── real/
            │   └── fake/
            ├── valid/
            │   ├── real/
            │   └── fake/
            └── test/
                ├── real/
                └── fake/
```

## 🛠️ Installation

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd ml-image-detector
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Set up Google Cloud Storage** (if using GCS):
   ```bash
   # Install Google Cloud SDK
   gcloud auth login
   gcloud config set project YOUR_PROJECT_ID
   
   # Or set up service account key
   export GOOGLE_APPLICATION_CREDENTIALS="path/to/your/service-account-key.json"
   ```

## 📊 Dataset

The project expects a dataset with the following structure:

```
data_faces/real_vs_fake_subset/
├── train/
│   ├── real/          # ~20,000 real face images
│   └── fake/          # ~20,000 AI-generated face images
├── valid/
│   ├── real/          # ~5,000 real face images
│   └── fake/          # ~5,000 AI-generated face images
└── test/
    ├── real/          # ~5,000 real face images
    └── fake/          # ~5,000 AI-generated face images
```

### Data Sources

- **Local Data**: Place your dataset in the `data_faces/` directory
- **Google Cloud Storage**: Use the `--use_gcs` flag with your GCS bucket path

## 🚀 Quick Start

### 1. Training a Model

**Local Data**:
```bash
python main.py --mode train \
    --data_path data_faces/real_vs_fake/real-vs-fake \
    --batch_size 32 \
    --num_epochs 50 \
    --learning_rate 1e-4
```

**Google Cloud Storage**:
```bash
python main.py --mode train \
    --use_gcs \
    --gcs_bucket ml-image-detector \
    --gcs_data_path data_faces/real_vs_fake_subset \
    --batch_size 32 \
    --num_epochs 50 \
    --save_to_gcs \
    --gcs_model_bucket ml-image-detector \
    --gcs_model_path models
```

### 2. Evaluating a Model

**Local Model**:
```bash
python main.py --mode eval \
    --checkpoint_path checkpoints/final_model.pth \
    --data_path data_faces/real_vs_fake/real-vs-fake
```

**GCS Model**:
```bash
python main.py --mode eval \
    --checkpoint_path gs://ml-image-detector/models/face_detector.pth \
    --use_gcs \
    --gcs_bucket ml-image-detector \
    --gcs_data_path data_faces/real_vs_fake_subset
```

## 📋 Command Line Options

### General Options
- `--mode`: Mode to run (`train`, `eval`, `inference`)
- `--seed`: Random seed for reproducibility (default: 42)
- `--device`: Device to use (`auto`, `cpu`, `cuda`)

### Data Options
- `--data_path`: Local path to data directory
- `--use_gcs`: Use Google Cloud Storage for data
- `--gcs_bucket`: GCS bucket name
- `--gcs_data_path`: GCS data path
- `--batch_size`: Batch size (default: 32)
- `--num_workers`: Number of data loading workers (default: 4)
- `--image_size`: Image size for training (default: 128)

### Model Options
- `--model_type`: Model architecture (`resnet50`, `resnet50_v2`)
- `--pretrained`: Use pretrained ImageNet weights (default: True)
- `--freeze_backbone`: Freeze backbone layers during training
- `--dropout_rate`: Dropout rate for classifier (default: 0.5)

### Training Options
- `--num_epochs`: Number of training epochs (default: 100)
- `--learning_rate`: Learning rate (default: 1e-4)
- `--weight_decay`: Weight decay (default: 1e-4)
- `--early_stopping_patience`: Early stopping patience (default: 10)
- `--scheduler_patience`: LR scheduler patience (default: 5)

### Saving/Loading Options
- `--checkpoint_path`: Path to model checkpoint
- `--save_dir`: Directory for checkpoints (default: `checkpoints`)
- `--log_dir`: Directory for TensorBoard logs (default: `logs`)
- `--save_to_gcs`: Save trained model to GCS
- `--gcs_model_bucket`: GCS bucket for saving model
- `--gcs_model_path`: GCS path for saving model

## 🏗️ Architecture

### Model Architecture

The project uses two ResNet50-based architectures:

1. **FaceDetectorModel**: Standard ResNet50 with custom classifier
2. **FaceDetectorModelV2**: Enhanced version with batch normalization and deeper classifier

### Training Features

- **Data Augmentation**: Random horizontal flip, rotation, color jitter
- **Early Stopping**: Prevents overfitting based on validation loss
- **Learning Rate Scheduling**: Reduces LR when validation loss plateaus
- **Transfer Learning**: Leverages ImageNet pretrained weights
- **Comprehensive Logging**: TensorBoard integration for monitoring

### Evaluation Metrics

- **Accuracy**: Overall classification accuracy
- **Confusion Matrix**: Detailed per-class performance
- **ROC AUC**: Area under the ROC curve
- **Classification Report**: Precision, recall, F1-score per class

## 📈 Monitoring Training

### TensorBoard
```bash
tensorboard --logdir logs
```

### Training Curves
The training process automatically generates and saves:
- Loss curves (training vs validation)
- Accuracy curves
- Learning rate schedule
- Overfitting indicators

## 🔧 Configuration

### Environment Variables
```bash
# Google Cloud Storage authentication
export GOOGLE_APPLICATION_CREDENTIALS="path/to/service-account-key.json"

# CUDA settings (optional)
export CUDA_VISIBLE_DEVICES="0,1"  # Use specific GPUs
```

### Custom Configuration
You can modify the following in the code:
- Image preprocessing parameters in `dataset.py`
- Model architecture in `model.py`
- Training hyperparameters in `train.py`
- Evaluation metrics in `evaluate.py`

## 📊 Expected Performance

With the provided dataset and default settings, you can expect:
- **Training Accuracy**: 95-98%
- **Validation Accuracy**: 85-92%
- **Test Accuracy**: 80-90%
- **Training Time**: 2-4 hours on GPU (depending on hardware)

## 🐛 Troubleshooting

### Common Issues

1. **CUDA Out of Memory**:
   ```bash
   # Reduce batch size
   python main.py --mode train --batch_size 16
   ```

2. **GCS Authentication Error**:
   ```bash
   # Set up authentication
   gcloud auth application-default login
   ```

3. **Data Loading Issues**:
   ```bash
   # Check data path and structure
   ls -la data_faces/real_vs_fake/real-vs-fake/
   ```

4. **Model Loading Error**:
   ```bash
   # Ensure checkpoint path is correct
   ls -la checkpoints/
   ```

### Performance Optimization

1. **Use GPU**: Ensure CUDA is available and properly configured
2. **Increase Workers**: Adjust `--num_workers` based on your CPU cores
3. **Batch Size**: Increase batch size if you have sufficient GPU memory
4. **Mixed Precision**: Consider using PyTorch's automatic mixed precision

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- PyTorch team for the excellent deep learning framework
- torchvision for pretrained models
- Google Cloud Storage for data hosting capabilities
- The research community for the face detection datasets

## 📞 Support

For questions and support:
- Create an issue in the repository
- Check the troubleshooting section
- Review the code documentation

---

**Happy Training! 🎯**
